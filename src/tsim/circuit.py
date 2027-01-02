"""Quantum circuit wrapper around stim.Circuit with non-Clifford gate support."""

from __future__ import annotations

from collections.abc import Mapping
from typing import (
    TYPE_CHECKING,
    Any,
    Iterable,
    Literal,
    cast,
    overload,
)

import numpy as np
import stim
import zxparam as zx
from zxparam import Graph
from zxparam.phase import Bit

if TYPE_CHECKING:
    from tsim.sampler import CompiledDetectorSampler, CompiledMeasurementSampler

from tsim.core.graph import transform_error_basis
from tsim.core.parse import parse_parametric_tag, parse_stim_circuit
from tsim.core.tags import encode_t_tag, format_parametric_tag
from tsim.core.types import Device, SamplingStrategy
from tsim.noise.dem import get_detector_error_model
from tsim.utils.clifford import expand_clifford_rotations, is_clifford
from tsim.utils.diagram import draw_zx, render_svg, render_timeline_text
from tsim.utils.program_text import (
    CONTROLLED_GATE_ARITY,
    canonical_parametric_tag,
    canonicalize_parametric_tags,
    controlled_gate_decomposition_lines,
    enriched_stim_error,
    shorthand_to_stim,
    stim_to_shorthand,
)

_PAULI_TARGET = {"X": stim.target_x, "Y": stim.target_y, "Z": stim.target_z}

_PAULI_PRODUCT_GATES = frozenset(
    {"MPP", "SPP", "SPP_DAG", "OBSERVABLE_INCLUDE", "TPP", "TPP_DAG", "R_PAULI"}
)

_REMOVED_DIAGRAM_TYPES = {
    "pyzx": "zx",
    "pyzx-dets": "zx-dets",
    "pyzx-meas": "zx-meas",
}


def _single_angle(name: str, arg: float | Iterable[float] | None) -> float:
    """Extract the single rotation angle required by a parametric gate."""
    if arg is None:
        raise ValueError(f"For {name} gates, an angle must be provided.")
    args = list(arg) if isinstance(arg, Iterable) else [arg]
    if len(args) != 1:
        raise ValueError(f"For {name} gates, a single angle must be provided.")
    return args[0]


def _two_distinct_qubits(
    name: str,
    targets: int | stim.GateTarget | stim.PauliString | Iterable,
) -> tuple[int, int]:
    """Validate and unpack the two distinct qubit targets of an R_XX/R_YY/R_ZZ gate."""
    qubits = list(targets) if isinstance(targets, Iterable) else [targets]
    if len(qubits) != 2:
        raise ValueError(f"For {name} gates, exactly two qubit targets are required.")
    q0, q1 = qubits
    if not isinstance(q0, int) or not isinstance(q1, int):
        raise ValueError(f"For {name} gates, both targets must be qubit indices.")
    if q0 == q1:
        raise ValueError(
            f"For {name} gates, the two target qubits must be distinct, got {q0} {q1}."
        )
    return q0, q1


def _pauli_product_targets(
    paulis: list[tuple[str, int]],
) -> list[stim.GateTarget]:
    """Build combiner-joined Pauli targets (e.g. ``X0*X1``) for an SPP instruction."""
    out: list[stim.GateTarget] = []
    for pauli, qubit in paulis:
        if out:
            out.append(stim.target_combiner())
        out.append(_PAULI_TARGET[pauli](qubit))
    return out


def _signed_pauli_targets(
    targets: (
        int
        | stim.GateTarget
        | stim.PauliString
        | Iterable[int | stim.GateTarget | stim.PauliString]
    ),
    combined: bool = True,
) -> list[int | stim.GateTarget]:
    """Expand PauliString targets, keeping a ``-1`` sign as an inverted target.

    NOTE: Stim drops the sign of a PauliString when appending it
    (quantumlib/Stim#1134), which would flip a measurement result or the direction
    of a rotation. ``stim.target_combined_paulis`` keeps it, and rejects imaginary
    signs and identity strings. Stim also accepts target strings such as ``"X0"``,
    which are passed through whole. With ``combined=False`` the factors of each
    PauliString are left as separate targets, as ``OBSERVABLE_INCLUDE`` requires.
    """
    if isinstance(targets, str | stim.PauliString) or not isinstance(targets, Iterable):
        items: list[int | stim.GateTarget | stim.PauliString] = [targets]
    else:
        items = list(targets)
    out: list[int | stim.GateTarget] = []
    for item in items:
        if isinstance(item, stim.PauliString):
            # NOTE: Stim's stub types the returned list as a single GateTarget.
            paulis = cast(list[stim.GateTarget], stim.target_combined_paulis(item))
            out.extend(p for p in paulis if combined or not p.is_combiner)
        else:
            out.append(item)
    return out


def _bare_qubit_targets(
    gate_name: str,
    targets: (
        int
        | stim.GateTarget
        | stim.PauliString
        | Iterable[int | stim.GateTarget | stim.PauliString]
    ),
) -> list[int]:
    if isinstance(targets, int | stim.GateTarget | stim.PauliString):
        target_items: list[int | stim.GateTarget | stim.PauliString] = [targets]
    else:
        target_items = list(targets)

    qubits: list[int] = []
    for target in target_items:
        if isinstance(target, int):
            qubits.append(target)
        elif (
            isinstance(target, stim.GateTarget)
            and target.is_qubit_target
            and not target.is_inverted_result_target
        ):
            qubits.append(target.value)
        else:
            raise ValueError(f"{gate_name} only supports bare qubit targets.")
    return qubits


class Circuit:
    """Quantum circuit as a thin wrapper around stim.Circuit.

    Circuits are constructed like Stim circuits:

            >>> circuit = Circuit('''
            ...     H 0
            ...     T 0
            ...     CNOT 0 1
            ...     M 0 1
            ... ''')
    """

    __slots__ = ("_stim_circ",)

    def __init__(self, stim_program_text: str | stim.Circuit | Circuit = ""):
        """Initialize circuit from Stim program text or an existing circuit.

        Args:
            stim_program_text: Stim program text to parse, or a ``stim.Circuit``
                or ``Circuit`` to copy. If empty, creates an empty circuit.
                Parametric tags in the legacy keyword form, such as
                ``I[R_X(theta=0.1*pi)]``, are rewritten to ``I[R_X(0.1)]``.

        """
        if isinstance(stim_program_text, Circuit):
            self._stim_circ = stim_program_text._stim_circ.copy()
            return
        if isinstance(stim_program_text, stim.Circuit):
            self._stim_circ = canonicalize_parametric_tags(stim_program_text)
            return
        if not isinstance(stim_program_text, str):
            raise TypeError(
                "Circuit() expects Stim program text, a stim.Circuit or a "
                f"Circuit, got {type(stim_program_text).__name__}"
            )
        converted = shorthand_to_stim(stim_program_text)
        try:
            self._stim_circ = stim.Circuit(converted)
        except ValueError as exc:
            raise enriched_stim_error(exc, converted) from None

    @classmethod
    def from_stim_program(cls, stim_circuit: stim.Circuit) -> Circuit:
        """Create a Circuit from a stim.Circuit object.

        The circuit is copied, and parametric tags in the legacy keyword form,
        such as ``I[R_X(theta=0.1*pi)]``, are rewritten to ``I[R_X(0.1)]``.

        Args:
            stim_circuit: The Stim circuit to copy.

        Returns:
            A new Circuit instance.

        """
        return cls._wrap(canonicalize_parametric_tags(stim_circuit))

    @classmethod
    def _wrap(cls, stim_circuit: stim.Circuit) -> Circuit:
        """Wrap a Stim circuit built by Tsim itself, without copying or rewriting."""
        c = cls.__new__(cls)
        c._stim_circ = stim_circuit
        return c

    def append_from_stim_program_text(self, stim_program_text: str) -> None:
        """Append operations described by a Stim format program into the circuit.

        Supports the same shorthand syntax as the constructor.
        """
        converted = shorthand_to_stim(stim_program_text)
        try:
            self._stim_circ.append_from_stim_program_text(converted)
        except ValueError as exc:
            raise enriched_stim_error(exc, converted) from None

    @overload
    def append(
        self,
        name: str,
        targets: (
            int
            | stim.GateTarget
            | stim.PauliString
            | Iterable[int | stim.GateTarget | stim.PauliString]
        ) = (),
        arg: float | Iterable[float] | None = None,
        *,
        tag: str = "",
    ) -> None: ...

    @overload
    def append(
        self,
        name: stim.CircuitInstruction | stim.CircuitRepeatBlock | stim.Circuit,
    ) -> None: ...

    def append(
        self,
        name: str | stim.CircuitInstruction | stim.CircuitRepeatBlock | stim.Circuit,
        targets: (
            int
            | stim.GateTarget
            | stim.PauliString
            | Iterable[int | stim.GateTarget | stim.PauliString]
        ) = (),
        arg: float | Iterable[float] | None = None,
        *,
        tag: str = "",
    ) -> None:
        """Append an operation into the circuit.

        Besides Stim's gates, this accepts Tsim's gates:

        - ``T``, ``T_DAG`` on qubits, and ``TPP``, ``TPP_DAG`` on Pauli products.
        - ``R_X``, ``R_Y``, ``R_Z`` and ``U3`` on qubits, ``R_XX``, ``R_YY`` and
          ``R_ZZ`` on two distinct qubits, and ``R_PAULI`` on Pauli products.
          ``U3`` takes three angles ``(theta, phi, lambda)`` as ``arg``, the
          others one. Angles are in units of π.
        - ``CS`` and ``CS_DAG`` on bare qubit targets, in pairs, and ``CCZ`` and
          ``CCX`` on bare qubit targets, in groups of three. They are appended as
          their Clifford+T decomposition.

        The other Tsim gates are stored as tagged Clifford placeholders.

        Gate names are case-insensitive.

        Args:
            name: The name of the operation's gate (e.g. "H" or "M" or "CNOT").

                This argument can also be set to a `stim.CircuitInstruction`,
                `stim.CircuitRepeatBlock` or `stim.Circuit`, which results in the
                instruction, block or circuit being appended to the circuit. The
                other arguments (targets, arg and tag) can't be specified when
                doing so.

            targets: The objects operated on by the gate. This can be either a
                single target or an iterable of multiple targets.

                Each target can be:
                    An int: The index of a targeted qubit.
                    A `stim.GateTarget`: Could be a variety of things. Methods like
                        `stim.target_rec`, `stim.target_sweep_bit`, `stim.target_x`,
                        and `stim.CircuitInstruction.__getitem__` all return this
                        type.
                    A `stim.PauliString`: This will automatically be expanded into
                        a product of pauli targets like `X1*Y2*Z3`.
            arg: The "parens arguments" for the gate, such as the probability for a
                noise operation. A double or list of doubles parameterizing the
                gate. Different gates take different parens arguments. For example,
                X_ERROR takes a probability, OBSERVABLE_INCLUDE takes an observable
                index, PAULI_CHANNEL_1 takes three disjoint probabilities, and R_X
                takes an angle in units of π.

            tag: A customizable string attached to the instruction.

        """
        if isinstance(name, str):
            # NOTE: Stim gate names are case-insensitive, and so are Tsim's.
            name = name.upper()
            if name in CONTROLLED_GATE_ARITY:
                if arg is not None:
                    raise ValueError(f"For {name} gates, no arguments are accepted.")
                arity = CONTROLLED_GATE_ARITY[name]
                qubits = _bare_qubit_targets(name, targets)
                if len(qubits) % arity != 0:
                    raise ValueError(
                        f"{name} expects qubit targets in groups of {arity}."
                    )
                self.append_from_stim_program_text(
                    "\n".join(
                        line
                        for i in range(0, len(qubits), arity)
                        for line in controlled_gate_decomposition_lines(
                            name, *qubits[i : i + arity], tag=tag
                        )
                    )
                )
                return

            if name in _PAULI_PRODUCT_GATES:
                targets = _signed_pauli_targets(
                    targets, combined=name != "OBSERVABLE_INCLUDE"
                )

            if name == "TPP":
                name = "SPP"
                tag = encode_t_tag(tag)
            elif name == "TPP_DAG":
                name = "SPP_DAG"
                tag = encode_t_tag(tag)
            elif name == "T":
                name = "S"
                tag = encode_t_tag(tag)
            elif name == "T_DAG":
                name = "S_DAG"
                tag = encode_t_tag(tag)
            elif name in ("R_X", "R_Y", "R_Z"):
                if arg is None:
                    raise ValueError(f"For {name} gates, an angle must be provided.")
                args = list(arg) if isinstance(arg, Iterable) else [arg]
                if len(args) != 1:
                    raise ValueError(
                        f"For {name} gates, a single angle must be provided."
                    )
                tag = format_parametric_tag(name, args[0])
                name = "I"
                arg = None
            elif name == "U3":
                args = list(arg) if isinstance(arg, Iterable) else []
                if arg is None or len(args) != 3:
                    raise ValueError(
                        "For U3 gates, three rotation angles must be provided."
                    )
                theta, phi, lam = args
                tag = format_parametric_tag("U3", theta, phi, lam)
                name = "I"
                arg = None
            elif name in ("R_XX", "R_YY", "R_ZZ"):
                alpha = _single_angle(name, arg)
                pauli = name[2]
                q0, q1 = _two_distinct_qubits(name, targets)
                targets = _pauli_product_targets([(pauli, q0), (pauli, q1)])
                tag = format_parametric_tag("R_PAULI", alpha)
                name = "SPP"
                arg = None
            elif name == "R_PAULI":
                alpha = _single_angle(name, arg)
                tag = format_parametric_tag("R_PAULI", alpha)
                name = "SPP"
                arg = None
            elif name in ("I", "SPP", "SPP_DAG") and tag:
                tag = canonical_parametric_tag(tag)

            self._stim_circ.append(name=name, targets=targets, arg=arg, tag=tag)  # type: ignore
        else:
            no_targets = isinstance(targets, (tuple, list)) and not targets
            if not no_targets or arg is not None or tag:
                raise ValueError(
                    "Can't specify targets, arg or tag when appending a "
                    f"{type(name).__name__}."
                )
            appended = stim.Circuit()
            appended.append(name)
            self._stim_circ += canonicalize_parametric_tags(appended)

    @classmethod
    def from_file(cls, filename: str) -> Circuit:
        """Create a Circuit from a file.

        Args:
            filename: The filename to read the circuit from.

        Returns:
            A new Circuit instance.

        """
        with open(filename, encoding="utf-8") as f:
            stim_program_text = f.read()
        converted = shorthand_to_stim(stim_program_text)
        try:
            stim_circ = stim.Circuit(converted)
        except ValueError as exc:
            raise enriched_stim_error(exc, converted) from None
        return cls._wrap(stim_circ)

    def __repr__(self) -> str:
        """Return a string representation that can recreate the circuit."""
        return f"tsim.Circuit('''\n{self!s}\n''')"

    def __str__(self) -> str:
        """Return the circuit as program text."""
        return stim_to_shorthand(str(self._stim_circ))

    def __len__(self) -> int:
        """Return the number of instructions in the circuit."""
        return len(self._stim_circ)

    def __eq__(self, other: object) -> bool:
        """Check equality with another circuit."""
        if isinstance(other, Circuit):
            return self._stim_circ == other._stim_circ
        return NotImplemented

    def __iadd__(self, other: Circuit | stim.Circuit) -> Circuit:
        """Append another circuit to this circuit in-place."""
        if isinstance(other, Circuit):
            self._stim_circ += other._stim_circ
        else:
            self._stim_circ += canonicalize_parametric_tags(other)
        return self

    def __add__(self, other: Circuit | stim.Circuit) -> Circuit:
        """Return a new circuit with another circuit appended."""
        result = Circuit._wrap(self._stim_circ.copy())
        result += other
        return result

    def __imul__(self, repetitions: int) -> Circuit:
        """Repeat this circuit in-place."""
        self._stim_circ *= repetitions
        return self

    def __mul__(self, repetitions: int) -> Circuit:
        """Return a new circuit repeated the given number of times."""
        return Circuit._wrap(self._stim_circ * repetitions)

    def __rmul__(self, repetitions: int) -> Circuit:
        """Return a new circuit repeated the given number of times."""
        return self * repetitions

    @overload
    def __getitem__(
        self,
        index_or_slice: int,
    ) -> stim.CircuitInstruction | stim.CircuitRepeatBlock: ...

    @overload
    def __getitem__(
        self,
        index_or_slice: slice,
    ) -> Circuit: ...

    def __getitem__(
        self,
        index_or_slice: object,
    ) -> object:
        """Return copies of instructions from the circuit.

        Args:
            index_or_slice: An integer index picking out an instruction to return, or a
                slice picking out a range of instructions to return as a circuit.

        Returns:
            If the index was an integer, then an instruction from the circuit.
            If the index was a slice, then a circuit made up of the instructions in that
            slice.

        """
        if isinstance(index_or_slice, int):
            return self._stim_circ[index_or_slice]
        elif isinstance(index_or_slice, slice):
            return Circuit._wrap(self._stim_circ[index_or_slice])
        else:
            raise TypeError(f"Invalid index or slice: {index_or_slice}")

    def approx_equals(
        self,
        other: object,
        *,
        atol: float,
    ) -> bool:
        """Check if a circuit is approximately equal to another circuit.

        Two circuits are approximately equal if they are equal up to slight
        perturbations of instruction arguments such as probabilities. For example,
        `X_ERROR(0.100) 0` is approximately equal to `X_ERROR(0.099)` within an absolute
        tolerance of 0.002. All other details of the circuits (such as the ordering of
        instructions and targets) must be exactly the same.

        Args:
            other: The circuit, or other object, to compare to this one.
            atol: The absolute error tolerance. The maximum amount each probability may
                have been perturbed by.

        Returns:
            True if the given object is a circuit approximately equal up to the
            receiving circuit up to the given tolerance, otherwise False.

        """
        if isinstance(other, Circuit):
            return self._stim_circ.approx_equals(other._stim_circ, atol=atol)
        elif isinstance(other, stim.Circuit):
            return self._stim_circ.approx_equals(
                canonicalize_parametric_tags(other), atol=atol
            )
        else:
            return False

    def compile_m2d_converter(
        self,
        *,
        skip_reference_sample: bool = False,
    ) -> stim.CompiledMeasurementsToDetectionEventsConverter:
        """Create a measurement-to-detection-event converter for the given circuit.

        The converter can efficiently compute detection events and observable flips
        from raw measurement data.

        The converter uses a noiseless reference sample, collected from the circuit
        using Stim's Tableau simulator during initialization of the converter, as a
        baseline for determining what the expected value of a detector is.
        Tsim expands Clifford rotations before computing the reference. For
        non-Clifford gates, Stim uses the stand-ins in ``stim_circuit``, so the
        reference may differ from a noiseless Tsim sample.

        Note that the expected behavior of gauge detectors (detectors that are not
        actually deterministic under noiseless execution) can vary depending on the
        reference sample. Stim mitigates this by always generating the same reference
        sample for a given circuit.

        Args:
            skip_reference_sample: Defaults to False. When set to True, the reference
                sample used by the converter is initialized to all-zeroes instead of
                being collected from the circuit. This should only be used if it's known
                that the all-zeroes sample is actually a possible result from the
                circuit (under noiseless execution).

        Returns:
            An initialized stim.CompiledMeasurementsToDetectionEventsConverter.

        """
        return self.stim_circuit.compile_m2d_converter(
            skip_reference_sample=skip_reference_sample
        )

    @property
    def stim_circuit(self) -> stim.Circuit:
        """Return the underlying Stim circuit.

        Parametric rotation instructions whose angles are all half-π multiples
        are expanded into their equivalent Clifford gates. ``REPEAT`` blocks are
        preserved structurally; their bodies are expanded recursively.
        """
        return expand_clifford_rotations(self._stim_circ)

    @property
    def is_clifford(self) -> bool:
        """Check if the circuit is a Clifford circuit.

        A circuit is a Clifford circuit if it only contains Clifford gates (i.e. half-pi
        multiples of the rotation angles).

        Returns:
            True if the circuit is a Clifford circuit, otherwise False.

        """
        return is_clifford(self._stim_circ)

    @property
    def num_measurements(self) -> int:
        """Counts the number of bits produced when sampling the circuit's measurements."""
        return self._stim_circ.num_measurements

    @property
    def num_detectors(self) -> int:
        """Counts the number of bits produced when sampling the circuit's detectors."""
        return self._stim_circ.num_detectors

    @property
    def num_observables(self) -> int:
        """Counts the number of bits produced when sampling the circuit's logical observables.

        This is one more than the largest observable index given to OBSERVABLE_INCLUDE.
        """
        return self._stim_circ.num_observables

    @property
    def num_qubits(self) -> int:
        """Counts the number of qubits used when simulating the circuit.

        This is always one more than the largest qubit index used by the circuit.
        """
        return self._stim_circ.num_qubits

    @property
    def num_ticks(
        self,
    ) -> int:
        """Counts the number of TICK instructions executed when running the circuit.

        TICKs in loops are counted once per iteration.

        Returns:
            The number of ticks executed by the circuit.

        """
        return self._stim_circ.num_ticks

    def pop(
        self,
        index: int = -1,
    ) -> stim.CircuitInstruction | stim.CircuitRepeatBlock:
        """Pops an operation from the end of the circuit, or at the given index.

        Args:
            index: Defaults to -1 (end of circuit). The index to pop from.

        Returns:
            The popped instruction or repeat block.

        Raises:
            IndexError: The given index is outside the bounds of the circuit.

        """
        return self._stim_circ.pop(index)

    def copy(self) -> Circuit:
        """Create a copy of this circuit."""
        return Circuit._wrap(self._stim_circ.copy())

    def flattened(self) -> Circuit:
        """Return a copy of the circuit with all repeat blocks expanded."""
        return Circuit._wrap(self._stim_circ.flattened())

    def without_noise(self) -> Circuit:
        """Return a copy of the circuit with all noise removed."""
        return Circuit._wrap(self._stim_circ.without_noise())

    def without_annotations(self) -> Circuit:
        """Return a copy of the circuit with all detector and observable annotations removed."""

        def strip(circuit: stim.Circuit) -> stim.Circuit:
            result = stim.Circuit()
            for instr in circuit:
                if isinstance(instr, stim.CircuitRepeatBlock):
                    stripped = strip(instr.body_copy())
                    result.append(
                        stim.CircuitRepeatBlock(
                            instr.repeat_count, stripped, tag=instr.tag
                        )
                    )
                    continue
                if instr.name in ["OBSERVABLE_INCLUDE", "DETECTOR"]:
                    continue
                result.append(instr)
            return result

        return Circuit._wrap(strip(self._stim_circ))

    def detector_error_model(
        self,
        *,
        decompose_errors: bool = False,
        flatten_loops: bool = False,
        allow_gauge_detectors: bool = False,
        approximate_disjoint_errors: bool | float = False,
        ignore_decomposition_failures: bool = False,
        block_decomposition_from_introducing_remnant_edges: bool = False,
    ) -> stim.DetectorErrorModel:
        """Return a stim.DetectorErrorModel describing the error processes in the circuit.

        Unlike the stim.Circuit.detector_error_model() method, this method allows for non-deterministic observables
        when `allow_gauge_detectors` is set to true.

        Warning:
            By default (`decompose_errors=False`) the model is not decomposed. Matching decoders such as
            PyMatching build their graph only from error mechanisms that flip at most two detectors, and silently
            ignore the rest, which can raise the logical error rate substantially. Set `decompose_errors=True`
            when the model is meant for a matching decoder.

        Args:
            decompose_errors: Defaults to false. When set to true, the error analysis attempts to decompose the
                components of composite error mechanisms (such as depolarization errors) into simpler errors, and
                suggest this decomposition via `stim.target_separator()` between the components. For example, in an
                XZ surface code, single qubit depolarization has a Y error term which can be decomposed into simpler
                X and Z error terms. Decomposition fails (causing this method to throw) if it's not possible to
                decompose large errors into simple errors that affect at most two detectors.

                Decomposition keeps the logical observables as observables, as Stim does, so it requires them
                to be deterministic: Stim raises a ValueError otherwise.
            flatten_loops: Defaults to false. When set to true, the output will not contain any `repeat` blocks.
                When set to false, the error analysis watches for loops in the circuit reaching a periodic steady
                state with respect to the detectors being introduced, the error mechanisms that affect them, and the
                locations of the logical observables. When it identifies such a steady state, it outputs a repeat
                block. This is massively more efficient than flattening for circuits that contain loops, but creates
                a more complex output.

                Irrelevant unless allow_gauge_detectors=False.
            allow_gauge_detectors: Defaults to false. When set to false, the error analysis verifies that detectors
                in the circuit are actually deterministic under noiseless execution of the circuit.

                Note that, unlike in Stim, logical observables are also allowed to be non-deterministic.
            approximate_disjoint_errors: Defaults to false. When set to false, composite error mechanisms with
                disjoint components (such as `PAULI_CHANNEL_1(0.1, 0.2, 0.0)`) can cause the error analysis to throw
                exceptions (because detector error models can only contain independent error mechanisms). When set
                to true, the probabilities of the disjoint cases are instead assumed to be independent
                probabilities. For example, a ``PAULI_CHANNEL_1(0.1, 0.2, 0.0)` becomes equivalent to an
                `X_ERROR(0.1)` followed by a `Z_ERROR(0.2)`. This assumption is an approximation, but it is a good
                approximation for small probabilities.

                This argument can also be set to a probability between 0 and 1, setting a threshold below which the
                approximation is acceptable. Any error mechanisms that have a component probability above the
                threshold will cause an exception to be thrown.
            ignore_decomposition_failures: Defaults to False.
                When this is set to True, circuit errors that fail to decompose into graphlike
                detector error model errors no longer cause the conversion process to abort.
                Instead, the undecomposed error is inserted into the output. Whatever tool
                the detector error model is then given to is responsible for dealing with the
                undecomposed errors (e.g. a tool may choose to simply ignore them).

                Irrelevant unless decompose_errors=True.
            block_decomposition_from_introducing_remnant_edges: Defaults to False.
                Requires that both A B and C D be present elsewhere in the detector error model
                in order to decompose A B C D into A B ^ C D. Normally, only one of A B or C D
                needs to appear to allow this decomposition.

                Remnant edges can be a useful feature for ensuring decomposition succeeds, but
                they can also reduce the effective code distance by giving the decoder single
                edges that actually represent multiple errors in the circuit (resulting in the
                decoder making misinformed choices when decoding).

                Irrelevant unless decompose_errors=True.

        """
        return get_detector_error_model(
            self._stim_circ,
            allow_non_deterministic_observables=True,
            decompose_errors=decompose_errors,
            flatten_loops=flatten_loops,
            allow_gauge_detectors=allow_gauge_detectors,
            approximate_disjoint_errors=approximate_disjoint_errors,
            ignore_decomposition_failures=ignore_decomposition_failures,
            block_decomposition_from_introducing_remnant_edges=block_decomposition_from_introducing_remnant_edges,
        )

    def diagram(
        self,
        type: Literal[
            "zx",
            "zx-dets",
            "zx-meas",
            "timeline-svg",
            "timeslice-svg",
            "timeline-text",
        ] = "timeline-svg",
        tick: int | range | None = None,
        filter_coords: Iterable[Iterable[float] | stim.DemTarget] = ((),),
        rows: int | None = None,
        height: float | None = None,
        width: float | None = None,
        zoomable: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Return a diagram of the circuit, from a variety of options.

        Args:
            type: The type of diagram. Available types are:
                "zx": A zxparam D3 drawing of the circuit's quantum/classical
                    ZX graph.
                "zx-dets": A zxparam D3 drawing of the reduced ZX graph that is
                    used to compute probabilities of detectors and observables.
                "zx-meas": A zxparam D3 drawing of the reduced ZX graph that is
                    used to compute probabilities of measurements.
                "timeline-svg": An SVG image of the operations applied by
                    the circuit over time. Includes annotations showing the
                    measurement record index that each measurement writes
                    to, and the measurements used by detectors.
                "timeslice-svg": An SVG image of the operations applied
                    between two TICK instructions in the circuit, with the
                    operations laid out in 2d.
                "timeline-text": An ASCII text diagram of the operations
                    applied by the circuit over time, with Tsim's custom
                    gates rendered under their logical names rather than
                    the Clifford placeholders used to store them.
            tick: Required for time slice diagrams. Specifies
                which TICK instruction, or range of TICK instructions, to
                slice at. Note that the first TICK instruction in the
                circuit corresponds tick=1. The value tick=0 refers to the
                very start of the circuit.

                Passing `range(A, B)` for a detector slice will show the
                slices for ticks A through B including A but excluding B.

                Passing `range(A, B)` for a time slice will show the
                operations between tick A and tick B.
            rows: In diagrams that have multiple separate pieces, such as timeslice
                diagrams and detslice diagrams, this controls how many rows of
                pieces there will be. If not specified, a number of rows that creates
                a roughly square layout will be chosen.
            filter_coords: A list of things to include in the diagram. Different
                effects depending on the diagram.

                For detslice diagrams, the filter defaults to showing all detectors
                and no observables. When specified, each list entry can be a collection
                of floats (detectors whose coordinates start with the same numbers will
                be included), a stim.DemTarget (specifying a detector or observable
                to include), a string like "D5" or "L0" specifying a detector or
                observable to include.
            height: Optional height for the rendered diagram in pixels. Only applied
                to timeline-svg and timeslice-svg diagram types. For
                timeline-svg, when both height and width are None, the height is
                automatically determined based on the number of qubits. When only
                one dimension is given, the other is computed from the SVG aspect
                ratio.
            width: Optional width for the rendered diagram in pixels. Only applied
                to timeline-svg and timeslice-svg diagram types.
            zoomable: If True (default), wraps SVG diagrams in an interactive
                container with pan and Ctrl/Cmd+wheel zoom. Only applies to
                timeline-svg and timeslice-svg diagram types.
            **kwargs: Additional keyword arguments passed to the underlying diagram renderer.

        Returns:
            An object whose `__str__` method returns the diagram, so that
            writing the diagram to a file works correctly. The returned
            object may also define methods such as `_repr_html_`, so that
            ipython notebooks recognize it can be shown using a specialized
            viewer instead of as raw text.

        """
        if type in _REMOVED_DIAGRAM_TYPES:
            replacement = _REMOVED_DIAGRAM_TYPES[type]
            raise ValueError(
                f"Diagram type {type!r} was removed in Tsim 1.0; use {replacement!r}."
            )
        if type == "timeline-svg" or type == "timeslice-svg":
            if height is None and width is None and type == "timeline-svg":
                height = min(30 * self.num_qubits + 50, 700)
            return render_svg(
                self._stim_circ,
                type,
                tick=tick,
                filter_coords=filter_coords,
                rows=rows,
                width=width,
                height=height,
                zoomable=zoomable,
            )
        elif type == "zx":
            builder = parse_stim_circuit(self._stim_circ)
            g = builder.build(closed=False, outputs="detectors")
            return draw_zx(g, builder.num_error_bits, kwargs)
        elif type in ("zx-dets", "zx-meas"):
            builder = parse_stim_circuit(self._stim_circ)
            outputs = "detectors" if type == "zx-dets" else "records"
            g = builder.build(closed=True, outputs=outputs)
            zx.full_reduce(g)
            g, _ = transform_error_basis(g, builder.num_error_bits)
            g.to_rg()
            return draw_zx(g, builder.num_error_bits, kwargs, layout="outputs")
        elif type == "timeline-text":
            return render_timeline_text(self._stim_circ)
        else:
            return self._stim_circ.diagram(type=type, **kwargs)  # pragma: no cover

    def to_tensor(self, bindings: Mapping[int, int] | None = None) -> np.ndarray:
        """Return the circuit's doubled tensor (its channel, U ⊗ Ū for unitaries).

        Axes follow zxparam's ``Graph.to_tensor``: outputs then inputs, by qubit,
        each with a copy and a conjugate axis. Only qubits that some instruction
        targets get axes, in increasing index order; qubits that no instruction
        names are left out, so ``H 1`` gives a one-qubit tensor (add ``I q`` to
        keep qubit ``q``). Error bits default to 0 (the noiseless circuit);
        ``bindings`` maps error indices to bits and raises ``ValueError`` for any
        other key. Detector and observable annotations are left out. Needs
        ``zxparam[quimb]``.
        """
        builder = parse_stim_circuit(self._stim_circ)
        values: dict[int, Bit] = {j: 0 for j in range(builder.num_error_bits)}
        for j, bit in (bindings or {}).items():
            if j not in values:
                raise ValueError(
                    f"{j!r} is not an error index of this circuit, which has "
                    f"{builder.num_error_bits} error bit(s)"
                )
            values[j] = 1 if bit else 0
        return builder.build(closed=False, outputs="none").to_tensor(values)

    def tcount(self) -> int:
        """Count the spiders whose angle is not a multiple of π/2."""
        builder = parse_stim_circuit(self._stim_circ)
        return zx.tcount(builder.build(closed=False, outputs="none"))

    def get_graph(self) -> Graph:
        """Construct the circuit's quantum/classical ZX graph, with qubit ports.

        Error parameters have the error index as their ID. Each detector and
        observable is a classical XOR spider with its own classical output
        boundary; their ports follow the qubit outputs (detectors, then
        observables), so the graph's tensor is the circuit's channel together
        with the detector and observable bits. ``Circuit.to_tensor`` returns the
        channel alone.
        """
        builder = parse_stim_circuit(self._stim_circ)
        return builder.build(closed=False, outputs="detectors")

    def get_sampling_graph(self, sample_detectors: bool = False) -> Graph:
        """Get a ZX graph that can be used to compute probabilities.

        The graph is not doubled: qubit wires are quantum and measurement records
        are classical spiders. It is constructed as follows:

        1. Wire starts become ``|0⟩`` and wire ends are discarded.
        2. Add outputs, which are classical boundaries:
        (a) When sampling measurements (i.e. `sample_detectors` is False),
            add an output for each measurement. Detectors and observables are
            removed since they are ignored when sampling measurements.
        (b) When sampling detectors and observables (i.e. `sample_detectors` is True),
            add an output for each detector, then for each observable.

        Error parameters have the error index as their ID, so the graph's
        ``to_tensor`` needs a bit for every error index in its bindings (unbound
        parameters raise); its tensor is then the joint distribution of the
        outputs.

        Args:
            sample_detectors: If True, sample detectors and observables instead of
                measurements.

        Returns:
            A ZX graph for sampling.

        """
        builder = parse_stim_circuit(self._stim_circ)
        return builder.build(
            closed=True, outputs="detectors" if sample_detectors else "records"
        )

    def compile_sampler(
        self,
        *,
        strategy: SamplingStrategy = "active_statevector",
        seed: int | None = None,
        device: Device = "auto",
    ) -> CompiledMeasurementSampler:
        """Compile circuit into a measurement sampler.

        Args:
            strategy: "active_statevector" (the default) to simulate each
                non-direct component on a dense state vector over its active
                qubits, or a stabilizer rank decomposition strategy ("cat5",
                "bss", "cutting"). The stabilizer rank strategies are provisional.
            seed: Random seed for the sampler. If None, a random seed is drawn. A seed
                reproduces its samples only with the same versions of Tsim and its
                dependencies (such as NumPy and JAX) and the same backend (CPU or GPU).
                With "active_statevector", and under any strategy for a circuit without
                non-direct components, the samples of a seed depend on neither the batch
                size nor the thread count. With a stabilizer-rank strategy they also
                need the same explicit ``batch_size``, since the default batch size
                depends on the free memory. On a GPU, they do depend on the batch
                size.
            device: Where "active_statevector" samples. "auto" (the default)
                samples in float32 on an Apple GPU or an NVIDIA GPU when there
                is one that can run the circuit, and otherwise on the CPU,
                without a warning. "cpu" samples on the CPU in float64, on
                ``numba.get_num_threads()`` threads. "metal" samples on an Apple
                GPU and "cuda" on an NVIDIA GPU (with the ``cuda`` extra), or
                raises: without one, for a component of more than 11 active
                qubits, a rotation within about 6e-5 π of a multiple of π/2,
                noise beyond the GPU's tables, or a call that runs out of GPU
                memory. The stabilizer rank strategies take only "auto".

        Returns:
            A CompiledMeasurementSampler that can be used to sample measurements.

        Raises:
            ValueError: If ``device`` is unknown, is not "auto" under a
                stabilizer-rank strategy, or is "metal" or "cuda" for a circuit
                that the GPU executor cannot run.
            RuntimeError: If ``device`` is "metal" or "cuda" and this process
                cannot use such a GPU.

        """
        from tsim.sampler import CompiledMeasurementSampler

        return CompiledMeasurementSampler(
            self, seed=seed, strategy=strategy, device=device
        )

    def compile_detector_sampler(
        self,
        *,
        strategy: SamplingStrategy = "active_statevector",
        seed: int | None = None,
        device: Device = "auto",
    ) -> CompiledDetectorSampler:
        """Compile circuit into a detector sampler.

        Connected components whose single output is deterministically given by
        one f-variable, or is a constant, are handled via a fast direct path (no
        compilation or autoregressive sampling).  Remaining components go
        through the full compilation pipeline.

        Args:
            strategy: "active_statevector" (the default) to simulate each
                non-direct component on a dense state vector over its active
                qubits, or a stabilizer rank decomposition strategy ("cat5",
                "bss", "cutting"). The stabilizer rank strategies are provisional.
            seed: Random seed for the sampler. If None, a random seed is drawn. A seed
                reproduces its samples only with the same versions of Tsim and its
                dependencies (such as NumPy and JAX) and the same backend (CPU or GPU).
                With "active_statevector", and under any strategy for a circuit without
                non-direct components, the samples of a seed depend on neither the batch
                size nor the thread count. With a stabilizer-rank strategy they also
                need the same explicit ``batch_size`` and the same reference sample
                settings, since the default batch size depends on the free memory.
                On a GPU, they do depend on the batch size.
            device: Where "active_statevector" samples. "auto" (the default)
                samples in float32 on an Apple GPU or an NVIDIA GPU when there
                is one that can run the circuit, and otherwise on the CPU,
                without a warning. "cpu" samples on the CPU in float64, on
                ``numba.get_num_threads()`` threads. "metal" samples on an Apple
                GPU and "cuda" on an NVIDIA GPU (with the ``cuda`` extra), or
                raises: without one, for a component of more than 11 active
                qubits, a rotation within about 6e-5 π of a multiple of π/2,
                noise beyond the GPU's tables, or a call that runs out of GPU
                memory. The stabilizer rank strategies take only "auto".

        Returns:
            A CompiledDetectorSampler that can be used to sample detectors and observables.

        Raises:
            ValueError: If ``device`` is unknown, is not "auto" under a
                stabilizer-rank strategy, or is "metal" or "cuda" for a circuit
                that the GPU executor cannot run.
            RuntimeError: If ``device`` is "metal" or "cuda" and this process
                cannot use such a GPU.

        """
        from tsim.sampler import CompiledDetectorSampler

        return CompiledDetectorSampler(
            self, seed=seed, strategy=strategy, device=device
        )

    def inverse(self) -> Circuit:
        """Return the inverse of the circuit."""

        def fix_tags(circuit: stim.Circuit) -> stim.Circuit:
            # Stim only inverts Clifford gates (and S[T] / S_DAG[T]).
            # Non-Clifford rotations stored as I[tag] need their parameters
            # negated (and reordered for U3).
            result = stim.Circuit()
            for instr in circuit:
                if isinstance(instr, stim.CircuitRepeatBlock):
                    fixed = fix_tags(instr.body_copy())
                    result.append(
                        stim.CircuitRepeatBlock(
                            instr.repeat_count, fixed, tag=instr.tag
                        )
                    )
                    continue

                name = instr.name
                tag = instr.tag
                targets = [t.value for t in instr.targets_copy()]
                args = instr.gate_args_copy()

                if name == "I" and tag:
                    parsed = parse_parametric_tag(instr)
                    if parsed is not None:
                        gate_name, params = parsed
                        if gate_name == "U3":
                            # U3(θ, φ, λ)⁻¹ = U3(-θ, -λ, -φ)
                            new_tag = format_parametric_tag(
                                "U3",
                                -params["theta"],
                                -params["lambda"],
                                -params["phi"],
                            )
                        else:
                            new_tag = format_parametric_tag(gate_name, -params["theta"])
                        result.append("I", targets, args, tag=new_tag)
                        continue

                result.append(instr)
            return result

        inv_stim = fix_tags(self._stim_circ.inverse())
        return Circuit._wrap(inv_stim)
