"""Parser for converting Stim circuits to ZX graph representations."""

from collections.abc import Iterator
from fractions import Fraction
from typing import Literal

import stim

from tsim.core.builder import GraphBuilder
from tsim.core.instructions import (
    GATE_TABLE,
    mpad,
    mpp,
    r_pauli,
    r_x,
    r_y,
    r_z,
    spp,
    tpp,
    u3,
)
from tsim.core.tags import is_t_tag, parse_parametric_tag_text

R_PAULI_MAX_QUBITS = 64


def parse_parametric_tag(
    instruction: stim.CircuitInstruction,
) -> tuple[str, dict[str, Fraction]] | None:
    """Parse the parametric tag on an instruction (e.g. ``I[R_Z(0.3)]``).

    Supports gates: R_Z, R_X, R_Y, R_PAULI, U3. Angles are in units of pi and given
    by position (``R_Z(0.3)``); the legacy keyword form (``R_Z(theta=0.3*pi)``) is
    also accepted.

    Args:
        instruction: The Stim instruction whose tag will be parsed.

    Returns:
        Tuple of (gate_name, params_dict) when the instruction's tag is a
        well-formed parametric tag, or ``None`` when the tag is not
        parametric-looking (no ``name(...)`` shape, or empty).

    Raises:
        ValueError: When the tag looks parametric (matches ``name(...)``) but is
            malformed: a parameter value does not parse, the gate name is unknown,
            or the parameters do not match the expected set for the gate.

    """
    try:
        return parse_parametric_tag_text(instruction.tag)
    except ValueError as exc:
        raise ValueError(
            f"Could not parse instruction {str(instruction)!r}. {exc}"
        ) from None


_PAULI_PRODUCT: dict[
    tuple[Literal["X", "Y", "Z"], Literal["X", "Y", "Z"]],
    tuple[Literal["X", "Y", "Z"], int],
] = {
    ("X", "Y"): ("Z", 1),  # XY = iZ
    ("X", "Z"): ("Y", 3),  # XZ = -iY
    ("Y", "X"): ("Z", 3),  # YX = -iZ
    ("Y", "Z"): ("X", 1),  # YZ = iX
    ("Z", "X"): ("Y", 1),  # ZX = iY
    ("Z", "Y"): ("X", 3),  # ZY = -iX
}


def _validate_r_pauli_targets(instruction: stim.CircuitInstruction) -> None:
    """Validate an ``R_PAULI``-tagged SPP instruction's raw targets.

    Rejects duplicate target qubits within a single Pauli product (before any
    algebraic simplification) and enforces the per-product qubit limit, both
    checked on the raw (un-reduced) target list. Stim merges consecutive
    ``SPP`` lines with the same tag into one instruction, so the limit applies
    to each product rather than to the whole instruction.
    """
    targets = instruction.targets_copy()
    seen: set[int] = set()
    for i, target in enumerate(targets):
        if target.is_combiner:
            continue
        if target.value in seen:
            raise ValueError(
                f"R_PAULI target qubits must be distinct within a product, "
                f"got repeated qubit {target.value} in {str(instruction)!r}."
            )
        seen.add(target.value)
        next_idx = i + 1
        if next_idx >= len(targets) or not targets[next_idx].is_combiner:
            if len(seen) > R_PAULI_MAX_QUBITS:
                raise ValueError(
                    f"R_PAULI supports at most {R_PAULI_MAX_QUBITS} qubits per "
                    f"Pauli product, got {len(seen)}."
                )
            seen = set()


def _product_ranges(instruction: stim.CircuitInstruction) -> list[tuple[int, int]]:
    """Return the target range ``(start, end)`` of each Pauli product."""
    targets = instruction.targets_copy()
    ranges = []
    start = 0
    for i in range(len(targets)):
        if targets[i].is_combiner or (
            i + 1 < len(targets) and targets[i + 1].is_combiner
        ):
            continue
        ranges.append((start, i + 1))
        start = i + 1
    return ranges


def _iter_pauli_products(
    instruction: stim.CircuitInstruction,
) -> Iterator[tuple[list[tuple[Literal["X", "Y", "Z"], int]], bool]]:
    """Yield (paulis, invert) for each Pauli product in an instruction.

    Tracks Pauli algebra when the same qubit appears multiple times:
    same Pauli cancels (P·P = I), different Paulis combine with a sign
    (e.g. Z·X = iY).  An accumulated sign of -1 flips the invert flag;
    ±i raises ValueError (anti-Hermitian product), matching Stim.
    """
    qubit_pauli: dict[int, Literal["X", "Y", "Z"]] = {}
    sign = 0  # accumulated power of i (mod 4)
    invert = False
    targets = instruction.targets_copy()

    for i, target in enumerate(targets):
        if target.is_combiner:
            continue

        if target.is_x_target:
            pauli_type: Literal["X", "Y", "Z"] = "X"
        elif target.is_y_target:
            pauli_type = "Y"
        elif target.is_z_target:
            pauli_type = "Z"
        else:
            raise ValueError(
                f"Invalid Pauli target in instruction {instruction.name}: {target}"
            )

        invert ^= target.is_inverted_result_target
        qubit = target.value

        if qubit not in qubit_pauli:
            qubit_pauli[qubit] = pauli_type
        elif qubit_pauli[qubit] == pauli_type:
            # P·P = I — cancel with no sign change
            del qubit_pauli[qubit]
        else:
            # Different Paulis on same qubit — combine with sign
            result, delta = _PAULI_PRODUCT[qubit_pauli[qubit], pauli_type]
            qubit_pauli[qubit] = result
            sign = (sign + delta) % 4

        next_idx = i + 1
        if next_idx >= len(targets) or not targets[next_idx].is_combiner:
            if sign % 2 == 1:
                raise ValueError(f"{instruction} acted on an anti-Hermitian operator")
            paulis: list[tuple[Literal["X", "Y", "Z"], int]] = [
                (p, q) for q, p in sorted(qubit_pauli.items())
            ]
            yield paulis, invert ^ (sign == 2)
            qubit_pauli = {}
            sign = 0
            invert = False


def parse_stim_circuit(stim_circuit: stim.Circuit) -> GraphBuilder:
    """Parse a Stim circuit into a GraphBuilder.

    Args:
        stim_circuit: The Stim circuit to convert.

    Returns:
        A GraphBuilder containing the ZX graph and all auxiliary data.

    Raises:
        ValueError: When an instruction is malformed or refers to a measurement
            record before the first measurement.

    """
    builder = GraphBuilder()

    flattened = stim_circuit.flattened()
    for index in range(len(flattened)):
        instruction = flattened[index]
        assert not isinstance(instruction, stim.CircuitRepeatBlock)
        # NOTE: the builder records this position with each noise channel that
        # the instruction adds; the loops below narrow it to the targets.
        builder.position = (index, 0, len(instruction.targets_copy()))

        name = instruction.name
        if name == "SHIFT_COORDS":

            # TODO: handle visualization annotations in ZX diagrams
            continue

        if any(t.is_sweep_bit_target for t in instruction.targets_copy()):
            raise NotImplementedError(
                f"Sweep bit targets (e.g. sweep[N]) are not supported "
                f"in instruction {str(instruction)!r}"
            )

        for t in instruction.targets_copy():
            if t.is_measurement_record_target and -t.value > builder.num_records:
                raise ValueError(
                    f"rec[{t.value}] refers to a measurement record before the "
                    f"first measurement ({builder.num_records} recorded so far) "
                    f"in instruction {str(instruction)!r}"
                )

        if name == "S" and is_t_tag(instruction.tag):
            name = "T"
        elif name == "S_DAG" and is_t_tag(instruction.tag):
            name = "T_DAG"

        # Handle parametric gates via tags (e.g., I with tag "R_Z(0.3)")
        if name == "I" and instruction.tag:
            result = parse_parametric_tag(instruction)
            if result is not None:
                gate_name, params = result
                targets = [t.value for t in instruction.targets_copy()]
                for qubit in targets:
                    if gate_name == "R_Z":
                        r_z(builder, qubit, params["theta"])
                    elif gate_name == "R_X":
                        r_x(builder, qubit, params["theta"])
                    elif gate_name == "R_Y":
                        r_y(builder, qubit, params["theta"])
                    elif gate_name == "U3":
                        u3(
                            builder,
                            qubit,
                            params["theta"],
                            params["phi"],
                            params["lambda"],
                        )
                    else:
                        raise ValueError(f"Unknown parametric gate: {gate_name}")
                continue

        if name == "TICK":
            builder.tick()
            continue
        if name == "MPP":
            args = instruction.gate_args_copy()
            p = args[0] if args else 0
            products = _iter_pauli_products(instruction)
            ranges = _product_ranges(instruction)
            for (paulis, invert), (start, end) in zip(products, ranges, strict=True):
                builder.position = (index, start, end)
                mpp(builder, paulis, invert, p=p)
            continue
        if name in ("SPP", "SPP_DAG") and is_t_tag(instruction.tag):
            is_dag = name == "SPP_DAG"
            for paulis, invert in _iter_pauli_products(instruction):
                tpp(builder, paulis, dagger=is_dag ^ invert)
            continue
        if name in ("SPP", "SPP_DAG") and instruction.tag:
            parsed = parse_parametric_tag(instruction)
            if parsed is not None:
                gate_name, params = parsed
                if gate_name != "R_PAULI":
                    raise ValueError(
                        f"Parametric gate {gate_name} is not supported on "
                        f"{name} in {str(instruction)!r}. Use I[{instruction.tag}]."
                    )
                _validate_r_pauli_targets(instruction)
                is_dag = name == "SPP_DAG"
                for paulis, invert in _iter_pauli_products(instruction):
                    r_pauli(builder, paulis, params["theta"], dagger=is_dag ^ invert)
                continue
        if name in ("SPP", "SPP_DAG"):
            is_dag = name == "SPP_DAG"
            for paulis, invert in _iter_pauli_products(instruction):
                spp(builder, paulis, dagger=is_dag ^ invert)
            continue
        if name == "MPAD":
            args = instruction.gate_args_copy()
            p = args[0] if args else 0
            for i_target, target in enumerate(instruction.targets_copy()):
                builder.position = (index, i_target, i_target + 1)
                mpad(builder, target.value, p=p)
            continue
        if name == "E" or name == "ELSE_CORRELATED_ERROR":
            if name == "E":
                builder.finalize_correlated_error()
            targets = [t.value for t in instruction.targets_copy()]
            types: list[Literal["X", "Y", "Z"]] = []
            for t in instruction.targets_copy():
                if t.is_x_target:
                    types.append("X")
                elif t.is_y_target:
                    types.append("Y")
                elif t.is_z_target:
                    types.append("Z")
                else:
                    raise ValueError(f"Invalid target: {t}")
            builder.correlated_error(targets, types, instruction.gate_args_copy()[0])
            continue
        if name == "DETECTOR":
            targets = [t.value for t in instruction.targets_copy()]
            builder.add_detector(targets)
            continue
        if name == "OBSERVABLE_INCLUDE":
            targets_copy = instruction.targets_copy()
            for t in targets_copy:
                if not t.is_measurement_record_target:
                    raise ValueError(
                        f"OBSERVABLE_INCLUDE with Pauli targets is not "
                        f"supported in Tsim (only measurement record targets "
                        f"like rec[-1] are supported). Got instruction "
                        f"{str(instruction)!r}"
                    )
            targets = [t.value for t in targets_copy]
            args = instruction.gate_args_copy()
            builder.include_observable(targets, int(args[0]))
            continue

        # instruction dispatch
        if name not in GATE_TABLE:
            raise ValueError(f"Unknown gate: {name}")

        gate_func, num_qubits = GATE_TABLE[name]
        targets = [t.value for t in instruction.targets_copy()]
        invert = [t.is_inverted_result_target for t in instruction.targets_copy()]
        is_classically_controlled = [
            t.is_measurement_record_target for t in instruction.targets_copy()
        ]
        args = instruction.gate_args_copy()

        for i_target in range(0, len(targets), num_qubits):
            chunk = targets[i_target : i_target + num_qubits]
            cc_chunk = is_classically_controlled[i_target : i_target + num_qubits]
            builder.position = (index, i_target, i_target + num_qubits)
            chunk_inverted = False
            for j in range(num_qubits):
                chunk_inverted ^= invert[i_target + j]
            assert not (invert[i_target] and is_classically_controlled[i_target])
            if chunk_inverted:
                gate_func(builder, *chunk, *args, invert=True)
            elif any(cc_chunk):
                gate_func(builder, *chunk, *args, classically_controlled=cc_chunk)
            else:
                gate_func(builder, *chunk, *args)

    builder.finalize_correlated_error()

    # NOTE: materialize every observable id from 0..num_observables-1 so missing
    # indices appear as deterministic-zero outputs, matching Stim semantics.
    # Including no records into an existing observable does nothing.
    for i in range(stim_circuit.num_observables):
        builder.include_observable([], i)

    return builder
