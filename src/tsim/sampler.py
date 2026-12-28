"""Compiled samplers for measurements and detectors."""

from __future__ import annotations

import secrets
import warnings
from dataclasses import dataclass, replace
from math import ceil
from typing import TYPE_CHECKING, Literal, overload

import jax
import jax.numpy as jnp
import numba
import numpy as np
import psutil

from tsim.compile.evaluate import evaluate, evaluate_scaled
from tsim.compile.pipeline import compile_program
from tsim.core.graph import prepare_graph
from tsim.core.types import (
    CompiledComponent,
    CompiledProgram,
    Device,
    SamplingStrategy,
)
from tsim.noise.channels import ChannelSampler
from tsim.statevector import metal
from tsim.statevector.program import StatevectorComponent
from tsim.statevector.shots import ShotSampler
from tsim.utils.cuda_helpers import copy_d2h
from tsim.utils.kernels import kernel

if TYPE_CHECKING:
    from jax import Array as PRNGKey

    from tsim.circuit import Circuit
    from tsim.statevector.metal.sampler import MetalShotSampler

# NOTE: postselection with a stabilizer-rank strategy screens shots for direct
# discards in rounds of SCREEN_CHUNKS chunks of at most SCREEN_SHOTS shots.
SCREEN_SHOTS = 2**14
SCREEN_CHUNKS = 2

# NOTE: largest power of two the sampler applies to a relative probability; within
# the float32 range.
_MAX_SHIFT = 96


def _relative(value: jax.Array, value_exp: jax.Array, exponent: jax.Array) -> jax.Array:
    """Return ``|value * 2**value_exp|`` in units of ``2**exponent``.

    The marginal probability of a few hundred output bits is far below the
    smallest float32, so the sampler never forms it. It keeps the power of two
    of the current prefix as an integer and works with values relative to it.
    """
    # NOTE: a value is of order one, or an exact sum of int32 coefficients within
    # about 2**34 of it, and a marginal is at most the one before it. The shift
    # stays inside the clip, which only keeps a zero value, whose exponent means
    # nothing, away from inf.
    shift = jnp.clip(value_exp - exponent, -_MAX_SHIFT, _MAX_SHIFT)
    return jnp.abs(value) * jnp.pow(2.0, shift)


def _sample_component(
    component: CompiledComponent,
    f_params: jax.Array,
    key: PRNGKey,
) -> tuple[jax.Array, PRNGKey, jax.Array]:
    """Sample from component using autoregressive sampling.

    Args:
        component: The compiled component to sample from.
        f_params: Error parameters, shape (batch_size, num_f_params).
        key: JAX random key.

    Returns:
        Tuple of (samples, next_key, max_norm_deviation) where samples has
        shape (batch_size, num_outputs_for_component).

    """
    batch_size = f_params.shape[0]
    num_outputs = len(component.compiled_scalar_graphs) - 1

    f_selected = f_params[:, component.f_selection].astype(jnp.bool_)

    # Pre-allocate output array with final shape to avoid dynamic hstack
    m_accumulated = jnp.zeros((batch_size, num_outputs), dtype=jnp.bool_)

    # First circuit is normalization (only f-params). prev is the probability of
    # the bits sampled so far, in units of 2**prev_exp.
    norm_value, prev_exp = evaluate_scaled(
        component.compiled_scalar_graphs[0], f_selected
    )
    prev = jnp.abs(norm_value)

    ones = jnp.ones((batch_size, 1), dtype=jnp.bool_)
    zero = jnp.zeros((1, 1), dtype=jnp.bool_)

    max_norm_deviation = jnp.array(0.0)

    # Autoregressive sampling for remaining circuits
    for i, circuit in enumerate(component.compiled_scalar_graphs[1:]):
        # Evaluate the real batch with trying_bit=1, plus one extra row for the
        # first sample's prefix with trying_bit=0 used by the norm check.
        params = jnp.hstack([f_selected, m_accumulated[:, :i], ones])
        check_row = jnp.hstack([f_selected[:1], m_accumulated[:1, :i], zero])
        value, value_exp = evaluate_scaled(circuit, jnp.vstack([params, check_row]))
        probs = _relative(value, value_exp, jnp.append(prev_exp, prev_exp[:1]))
        p1 = probs[:batch_size]
        p0_single = probs[-1]

        norm = (p0_single + p1[0]) / prev[0]
        max_norm_deviation = jnp.maximum(max_norm_deviation, jnp.abs(norm - 1.0))

        key, subkey = jax.random.split(key)
        bits = jax.random.bernoulli(subkey, p=p1 / prev)
        m_accumulated = m_accumulated.at[:, i].set(bits)

        # Update prev using chain rule. A 1 takes the new value with its own power
        # of two, so the units follow the prefix down; a 0 stays in the old units.
        prev = jnp.where(bits, jnp.abs(value[:batch_size]), prev - p1)
        prev_exp = jnp.where(bits, value_exp[:batch_size], prev_exp)

    return m_accumulated, key, max_norm_deviation


@jax.jit
def _sample_component_jit(
    component: CompiledComponent,
    f_params: jax.Array,
    key: PRNGKey,
) -> tuple[jax.Array, PRNGKey, jax.Array]:
    """JIT-compiled version of _sample_component."""
    return _sample_component(component, f_params, key)


def sample_component(
    component: CompiledComponent,
    f_params: jax.Array,
    key: PRNGKey,
) -> tuple[jax.Array, PRNGKey, jax.Array]:
    """Sample outputs from a single component.

    Args:
        component: The compiled component to sample from.
        f_params: Error parameters, shape (batch_size, num_f_params).
        key: JAX random key.

    Returns:
        Tuple of (samples, next_key, max_norm_deviation) where samples has shape
        (batch_size, num_outputs_for_component).

    """
    # NOTE: output_indices is a static field and so part of the jit cache key.
    # Sampling does not read it; without it, components of the same shape share one
    # compilation (a Clifford circuit has one such component per measured qubit).
    return _sample_component_jit(replace(component, output_indices=()), f_params, key)


def _check_norm(max_norm_deviation: float | jax.Array, threshold: float) -> None:
    """Raise on a vanishing normalization; warn when it drifts beyond ``threshold``."""
    if np.isclose(max_norm_deviation, 1):
        raise ValueError(
            "A vanishing marginal probability distribution was encountered (normalization 0). "
            "This is likely the result of an underflow error. Please report this "
            "as a bug at https://github.com/QuEraComputing/tsim/issues/new."
        )  # pragma: no cover
    # NOTE: written so that a NaN deviation also warns.
    if not max_norm_deviation <= threshold:
        warnings.warn(
            "A marginal probability was not normalized correctly "
            f"(normalization deviated from 1 by {max_norm_deviation:.1e}). "
            "This is likely a floating point precision issue.",
            stacklevel=3,
        )


def _direct_bits(program: CompiledProgram, f_params: jax.Array) -> jax.Array:
    """Evaluate direct outputs, including constants with f-index -1."""
    indices = program.direct_f_indices
    has_f = indices >= 0
    bits = jnp.broadcast_to(program.direct_flips, (f_params.shape[0], len(indices)))
    return bits.at[:, has_f].set(
        bits[:, has_f] ^ f_params[:, indices[has_f]].astype(jnp.bool_)
    )


def sample_program(
    program: CompiledProgram, f_params: jax.Array, key: PRNGKey
) -> jax.Array:
    """Sample all outputs of a program of stabilizer-rank components with JAX.

    Args:
        program: The compiled program to sample from.
        f_params: Error parameters, shape (batch_size, num_f_params).
        key: JAX random key.

    Returns:
        Samples array of shape (batch_size, num_outputs), reordered to
        match the original output indices.

    """
    if program.num_outputs == 0:
        return jnp.zeros((f_params.shape[0], 0), dtype=jnp.bool_)
    results = []
    if len(program.direct_f_indices) > 0:
        results.append(_direct_bits(program, f_params))
    for component in program.components:
        assert isinstance(component, CompiledComponent)
        samples, key, max_norm_deviation = sample_component(component, f_params, key)
        _check_norm(max_norm_deviation, component.norm_warning_threshold)
        results.append(samples)
    combined = jnp.concatenate(results, axis=1)
    if program.output_reindex is not None:
        combined = combined[:, program.output_reindex]
    return combined


def _survivors(samples: np.ndarray, postselect: np.ndarray) -> np.ndarray:
    """Return the rows of ``samples`` where every ``postselect`` output is 0."""
    return samples[~np.any(samples & postselect, axis=1)]


@kernel
def _write_direct_detectors(f, f_indices, flips, columns, postselect, out):
    """Clear every row of ``out`` and write its direct detector ``j`` at ``columns[j]``.

    Detector ``j`` is ``f[row, f_indices[j]] ^ flips[j]``, or just ``flips[j]``
    when its index is -1. Returns which rows have a postselected detector of 1.
    """
    # NOTE: clearing a row element by element, and testing it for discards
    # without a branch per detector, is several times faster.
    discarded = np.zeros(f.shape[0], dtype=np.bool_)
    for row in numba.prange(f.shape[0]):
        for column in range(out.shape[1]):
            out[row, column] = False
        discard = False
        for j in range(len(f_indices)):
            bit = flips[j]
            if f_indices[j] >= 0:
                bit ^= f[row, f_indices[j]] != 0
            out[row, columns[j]] = bit
            discard |= postselect[j] & bit
        discarded[row] = discard
    return discarded


def _nbytes(tree: object) -> int:
    if isinstance(tree, StatevectorComponent):
        return sum(array.nbytes for array in tree.tape)
    return sum(
        v.nbytes for v in jax.tree_util.tree_leaves(tree) if isinstance(v, jax.Array)
    )


class _StabilizerRankBackend:
    """Samples stabilizer-rank programs with JAX, one batch at a time."""

    def __init__(self, program: CompiledProgram, seed: np.random.SeedSequence) -> None:
        self._program = program
        # NOTE: jax.random.key keeps only the low 32 bits of an int unless x64 is
        # enabled, so the key takes 64 bits of the seed as two halves.
        low, high = seed.generate_state(2)
        self._key = jax.random.fold_in(jax.random.key(low), high)

    def next_seed(self) -> PRNGKey:
        self._key, key = jax.random.split(self._key)
        return key

    def memory_available(self) -> int:
        device = jax.devices()[0]
        if device.platform != "gpu":
            return psutil.virtual_memory().available
        stats = device.memory_stats()
        return stats.get("bytes_limit", 8 * 1024**3) - stats.get("bytes_in_use", 0)

    def peak_bytes_per_shot(self) -> int:
        peak = 0
        for component in self._program.components:
            assert isinstance(component, CompiledComponent)
            for circuit in component.compiled_scalar_graphs:
                G = circuit.num_graphs
                max_a = circuit.node_phases.phases.shape[1]
                max_b = circuit.phase_terms.coeffs.shape[1]
                max_c = circuit.pi_products.psi_params.shape[1]
                max_d = circuit.phase_pairs.alpha.shape[1]
                max_e = circuit.float_terms.table.shape[1]
                largest = max(max_a * 16, max_b * 4, max_c * 4, max_d * 16, max_e * 16)
                peak = max(peak, G * largest * 3)
        return peak

    def sample(
        self,
        f_params: np.ndarray,
        seed: PRNGKey,
        *,
        flip: np.ndarray | None = None,
        pad_to: int | None = None,
    ) -> jax.Array:
        """Sample the batch, padded with its first row to ``pad_to`` rows.

        Padding keeps the batch shapes, and so JAX's compilations, few.
        """
        count = len(f_params)
        if pad_to is not None and count < pad_to:
            padding = np.repeat(f_params[:1], pad_to - count, axis=0)
            f_params = np.concatenate([f_params, padding])
        samples = sample_program(self._program, jnp.asarray(f_params), seed)
        if len(f_params) > count:
            samples = samples[:count]
        return samples if flip is None else samples ^ flip

    def concatenate(self, batches: list) -> np.ndarray:
        # NOTE: one device-to-host copy of the concatenation is much faster than
        # one per batch for large outputs.
        combined = batches[0] if len(batches) == 1 else jnp.concatenate(batches)
        jax.block_until_ready(combined)
        return copy_d2h(combined)


def _check_sizes(shots: int, batch_size: int | None) -> None:
    if shots < 0:
        raise ValueError(f"shots must be non-negative, got {shots}")
    if batch_size is not None and batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")


@dataclass(frozen=True)
class SamplerStats:
    """Cost statistics of a compiled sampler, returned by its ``stats`` property.

    The ``stats`` property documents the fields. The fields are public API; the
    class's import path is not.
    """

    active_width: int | None
    num_direct_outputs: int
    num_components: int
    component_widths: tuple[int, ...] | None
    num_actions: int | None
    error_channel_bits: int
    peak_bytes_per_shot: int
    compiled_bytes: int
    device: str = "cpu"


class _CompiledSamplerBase:
    """Base class for compiled samplers with common initialization logic."""

    def __init__(
        self,
        circuit: Circuit,
        *,
        sample_detectors: bool,
        mode: Literal["sequential", "joint"],
        strategy: SamplingStrategy = "active_statevector",
        seed: int | None = None,
        device: Device = "auto",
    ):
        """Initialize the sampler by compiling the circuit.

        Args:
            circuit: The quantum circuit to compile.
            sample_detectors: If True, sample detectors/observables instead of measurements.
            mode: Compilation mode - "sequential" for autoregressive, "joint" for probabilities.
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
                samples in float32 on an Apple GPU when there is one that can
                run the circuit, and otherwise on the CPU, without a warning.
                "cpu" samples on the CPU in float64, on
                ``numba.get_num_threads()`` threads. "metal" samples on an Apple
                GPU or raises: without one, for a component of more than 11
                active qubits, a rotation within about 6e-5 π of a multiple of
                π/2, noise beyond the GPU's tables, or a call that runs out
                of GPU memory. The stabilizer rank strategies take only "auto".

        Raises:
            ValueError: If ``device`` is unknown, is not "auto" under a
                stabilizer-rank strategy, or is "metal" for a circuit that the
                GPU executor cannot run.
            RuntimeError: If ``device`` is "metal" and this process cannot use
                an Apple GPU.

        """
        if device not in ("auto", "cpu", "metal"):
            raise ValueError(f"device must be 'auto', 'cpu' or 'metal', not {device!r}")
        if device != "auto" and strategy != "active_statevector":
            raise ValueError(
                f"device={device!r} needs strategy='active_statevector'; the "
                "stabilizer-rank strategies run wherever JAX does"
            )
        if seed is None:
            seed = secrets.randbits(128)
        # NOTE: the noise, the shot words, the JAX key and the GPU draw from children
        # of the whole seed, so different seeds give independent samples. The first
        # three are those of a spawn(3), so the CPU's samples are unchanged.
        noise_seed, shots_seed, key_seed, gpu_seed = np.random.SeedSequence(seed).spawn(
            4
        )

        prepared = prepare_graph(circuit, sample_detectors=sample_detectors)
        self._program = compile_program(prepared, mode=mode, strategy=strategy)

        self._channel_sampler = ChannelSampler(
            channel_probs=prepared.channel_probs,
            error_transform=prepared.error_transform,
            seed=noise_seed,
        )

        self.circuit = circuit
        self._strategy = strategy
        self._device = device
        self._num_detectors = prepared.num_detectors
        program = self._program
        # NOTE: programs of statevector components, and programs without components
        # under any strategy, are sampled as shot words; the others with JAX.
        self._shots: ShotSampler | MetalShotSampler | None = None
        self._backend: _StabilizerRankBackend | None = None
        if strategy == "active_statevector" or not program.components:
            host = ShotSampler(
                program,
                self._channel_sampler,
                self._num_detectors,
                shots_seed,
            )
            self._shots = host
            # NOTE: as JAX does for the stabilizer-rank strategies, "auto" uses a
            # GPU whenever there is one that can run the program.
            if mode == "sequential" and device != "cpu":
                self._shots = metal.shot_sampler(
                    host,
                    self._channel_sampler,
                    self._num_detectors,
                    gpu_seed,
                    required=device == "metal",
                )
        else:
            self._backend = _StabilizerRankBackend(program, key_seed)

        # NOTE: _write_direct_detectors writes column output_order[k] without
        # bounds checks.
        assert np.array_equal(
            np.sort(program.output_order), np.arange(program.num_outputs)
        )
        columns = program.output_order[: len(program.direct_f_indices)]
        is_detector = columns < self._num_detectors
        self._direct_detectors = (
            program.direct_f_indices[is_detector],
            program.direct_flips[is_detector],
            columns[is_detector],
        )
        self._direct_detector_mask = np.zeros(self._num_detectors, dtype=np.bool_)
        self._direct_detector_mask[columns[is_detector]] = True

    def _sample_outputs(
        self,
        shots: int,
        batch_size: int | None,
        columns: list[np.ndarray],
        *,
        bit_packed: bool,
        mask: np.ndarray | None = None,
        referenced: np.ndarray | None = None,
        expectations: bool = False,
    ) -> list[np.ndarray]:
        """Return the output bits of ``shots`` shots, an array per entry of ``columns``.

        Args:
            shots: Number of shots.
            batch_size: As in ``CompiledDetectorSampler.sample``.
            columns: The output columns of each array.
            bit_packed: Whether the arrays are bit-packed.
            mask: The postselected detectors, as in
                ``CompiledDetectorSampler.sample``, if any.
            referenced: The outputs that a noiseless reference sample is XOR-ed
                into, before the postselection tests, if any.
            expectations: Whether to also compute and append per-shot ``float64``
                observable expectations.

        """
        _check_sizes(shots, batch_size)
        if self._shots is None:
            return self._sample_stabilizer_rank_outputs(
                shots,
                batch_size,
                columns,
                bit_packed=bit_packed,
                mask=mask,
                referenced=referenced,
            )
        flip = (
            None
            if shots == 0 or referenced is None
            else self._reference_sample() & referenced
        )
        # NOTE: only the shot words are filtered by a mask; the noise sampler
        # writes direct outputs straight into boolean rows otherwise.
        if not (
            self._program.components or bit_packed or mask is not None or expectations
        ):
            samples = self._shots.direct_bools(shots, flip, batch_size)
            return [_take_columns(samples, c) for c in columns]
        arrays, deviation = self._shots.sample(
            shots,
            columns,
            bit_packed=bit_packed,
            batch_size=batch_size,
            mask=mask,
            flip=flip,
            expectations=expectations,
        )
        _check_norm(deviation, StatevectorComponent.norm_warning_threshold)
        return arrays

    def _sample_stabilizer_rank_outputs(
        self,
        shots: int,
        batch_size: int | None,
        columns: list[np.ndarray],
        *,
        bit_packed: bool,
        mask: np.ndarray | None,
        referenced: np.ndarray | None,
    ) -> list[np.ndarray]:
        """Return the output bits ``columns`` of ``shots`` shots, sampled with JAX.

        The arguments are those of ``_sample_outputs``. Only the shots that a
        mask keeps are returned. Direct detectors that can fire are tested
        before the components run, and the other masked detectors after.
        """
        postselect = None
        screen = False
        if mask is not None and mask.any():
            postselect = np.zeros(self._program.num_outputs, dtype=np.bool_)
            postselect[: self._num_detectors] = mask
            skips = mask & self._direct_detector_mask
            indices, flips, direct_columns = self._direct_detectors
            constant = indices < 0
            fires = flips[constant]
            if referenced is not None:
                fires = fires & ~referenced[direct_columns[constant]]
            skips[direct_columns[constant]] &= fires
            screen = bool(skips.any())
        if screen:
            assert mask is not None
            samples = self._sample_batches_with_postselection(
                shots, batch_size, postselection_mask=mask, referenced=referenced
            )
        else:
            samples = self._sample_batches(
                shots, batch_size, referenced=referenced, postselect=postselect
            )
        return [
            _maybe_bit_pack(_take_columns(samples, c), bit_packed=bit_packed)
            for c in columns
        ]

    def _reference_sample(self) -> np.ndarray:
        """Return a noiseless sample of every output (all f-params 0).

        Does not advance the channel sampler RNG.
        """
        if self._shots is not None:
            reference, deviation = self._shots.reference()
            _check_norm(deviation, StatevectorComponent.norm_warning_threshold)
            return reference
        assert self._backend is not None
        num_f = self._channel_sampler.signature_matrix.shape[1]
        f_ref = np.zeros((1, num_f), dtype=np.uint8)
        samples = self._backend.sample(f_ref, self._backend.next_seed())
        return np.asarray(samples[0], dtype=np.bool_)

    def _resolve_batch_size(
        self,
        shots: int,
        batch_size: int | None,
        *,
        compute_reference: bool,
    ) -> int:
        """Choose a uniform batch size for ``shots`` samples: as memory allows."""
        if batch_size is None:
            batch_size = self._auto_batch_size(shots)
        if compute_reference and batch_size * ceil(shots / batch_size) == shots:
            batch_size += 1
        return batch_size

    def _auto_batch_size(self, shots: int) -> int:
        """Return the size of equal batches of ``shots`` that fit in memory."""
        num_batches = max(1, ceil(shots / self._estimate_batch_size()))
        return ceil(shots / num_batches)

    def _peak_bytes_per_sample(self) -> int:
        """Estimate peak device memory per sample from compiled program structure."""
        assert self._backend is not None
        return max(self._backend.peak_bytes_per_shot(), 1)

    def _memory_budget(self) -> int:
        """Return the memory one batch may use: half of the free device memory."""
        assert self._backend is not None
        return int(self._backend.memory_available() * 0.5)  # conservative

    def _estimate_batch_size(self) -> int:
        """Estimate the largest batch size that fits in available device memory."""
        return max(1, self._memory_budget() // self._peak_bytes_per_sample())

    def _sample_batches(
        self,
        shots: int,
        batch_size: int | None = None,
        *,
        referenced: np.ndarray | None = None,
        postselect: np.ndarray | None = None,
    ) -> np.ndarray:
        """Sample in batches with JAX and concatenate the results.

        Args:
            shots: Number of samples to draw.
            batch_size: Samples per batch. Auto-determined if None.
            referenced: The outputs that a noiseless reference sample is XOR-ed
                into, if any. The first batch holds one extra sample for it.
            postselect: The outputs that discard a shot when they read 1, after
                the reference sample is XOR-ed in, if any.

        Returns:
            The samples of the shots that are not discarded.

        """
        _check_sizes(shots, batch_size)
        num_outputs = self._program.num_outputs
        if shots == 0:
            return np.empty((0, num_outputs), dtype=np.bool_)

        # NOTE: with a reference sample the batch size grows by one when the
        # batches would hold exactly ``shots``, so that the first batch's
        # reference sample fits without another batch shape for JIT.
        compute_reference = referenced is not None
        batch_size = self._resolve_batch_size(
            shots, batch_size, compute_reference=compute_reference
        )
        num_batches = ceil((shots + compute_reference) / batch_size)
        backend = self._backend
        assert backend is not None
        batches = []
        for index in range(num_batches):
            f_params = self._channel_sampler.sample(batch_size)
            if compute_reference and index == 0:
                f_params[0] = 0
            batches.append(backend.sample(f_params, backend.next_seed()))
        reference: np.ndarray | None = None
        if referenced is not None:
            reference = np.asarray(batches[0][0])
            batches[0] = batches[0][1:]
        result = backend.concatenate(batches)[:shots]
        if referenced is not None:
            assert reference is not None
            result ^= reference & referenced
        return result if postselect is None else _survivors(result, postselect)

    def _sample_batches_with_postselection(
        self,
        shots: int,
        batch_size: int | None,
        *,
        postselection_mask: np.ndarray,
        referenced: np.ndarray | None = None,
    ) -> np.ndarray:
        """Sample with postselection and JAX, skipping the components for direct discards.

        Only the shots where every masked detector reads 0 are returned. A shot
        that a masked direct detector discards skips the components. The other
        shots are sampled in batches of ``batch_size``, and then tested for the
        other masked detectors. Without a ``batch_size``, batches
        are as large as memory allows, and the last survivors are split into
        equal batches.

        Args:
            shots: Number of samples to draw.
            batch_size: Survivors per batch. Auto-determined if None.
            postselection_mask: The postselected detectors.
            referenced: The outputs that a noiseless reference sample is XOR-ed
                into, before the postselection test, if any.

        """
        _check_sizes(shots, batch_size)
        num_outputs = self._program.num_outputs
        if shots == 0:
            return np.empty((0, num_outputs), dtype=np.bool_)

        split_last = batch_size is None
        if batch_size is None:
            batch_size = self._estimate_batch_size()
        flip = None
        if referenced is not None:
            flip = self._reference_sample() & referenced
        f_indices, flips, columns = self._direct_detectors
        if flip is not None:
            flips = flips ^ flip[columns]
        postselect = postselection_mask[columns]
        # NOTE: the screen has tested the direct detectors, so the samples are
        # tested for the others alone.
        postselect_outputs = np.zeros(num_outputs, dtype=np.bool_)
        postselect_outputs[: self._num_detectors] = postselection_mask
        postselect_outputs[columns] = False
        test_samples = bool(postselect_outputs.any())
        backend = self._backend
        assert backend is not None
        chunk = min(batch_size, SCREEN_SHOTS)
        direct = np.empty((chunk, num_outputs), dtype=np.bool_)
        result = np.empty((shots, num_outputs), dtype=np.bool_)
        filled = 0
        num_f = self._channel_sampler.signature_matrix.shape[1]
        pending_f = [np.empty((0, num_f), dtype=np.uint8)]
        pending = 0
        starts = range(0, shots, chunk)
        screened_chunks = 0
        # NOTE: chunks are screened until a full batch of survivors is pending. A
        # batch starts every batch_size survivors, and all seeds are drawn in order.
        while screened_chunks < len(starts) or pending:
            while screened_chunks < len(starts) and pending < batch_size:
                round_starts = starts[screened_chunks : screened_chunks + SCREEN_CHUNKS]
                screened_chunks += len(round_starts)
                for start in round_starts:
                    stop = min(start + chunk, shots)
                    f_params = self._channel_sampler.sample(stop - start)
                    discarded = _write_direct_detectors(
                        (stop - start) * len(columns),
                        f_params,
                        f_indices,
                        flips,
                        columns,
                        postselect,
                        direct[: stop - start],
                    )
                    survivors = np.flatnonzero(~discarded)
                    pending_f.append(f_params[survivors])
                    pending += len(survivors)
            ready = pending
            size, rows = batch_size, batch_size
            if screened_chunks < len(starts):
                ready -= ready % batch_size
            elif split_last and ready:
                # NOTE: JAX pads these batches to a power of two, so that few
                # batch shapes are compiled.
                size = ceil(ready / ceil(ready / batch_size))
                rows = min(batch_size, 1 << (size - 1).bit_length())
            all_f = np.concatenate(pending_f)
            for start in range(0, ready, size):
                samples = backend.sample(
                    all_f[start : start + size],
                    backend.next_seed(),
                    flip=flip,
                    pad_to=rows,
                )
                kept = np.asarray(samples)
                if test_samples:
                    kept = _survivors(kept, postselect_outputs)
                result[filled : filled + len(kept)] = kept
                filled += len(kept)
            pending_f = [all_f[ready:]]
            pending -= ready
        return result[:filled]

    @property
    def active_width(self) -> int | None:
        """The largest number of active qubits that a shot simulates.

        Each shot simulates state vectors of at most ``2**active_width``
        amplitudes, so this is the main cost of sampling. It is 0 if every output
        is sampled directly, as for Clifford circuits, and ``None`` if the
        components are compiled for a stabilizer-rank strategy ("cat5", "bss",
        "cutting"), which has no state vector.
        """
        return self.stats.active_width

    @property
    def stats(self) -> SamplerStats:
        """Cost statistics of the compiled circuit.

        A frozen dataclass with the fields:

        - ``active_width`` (``int | None``): as the ``active_width`` property.
        - ``num_direct_outputs`` (``int``): outputs sampled directly from the
          noise, without simulating a component.
        - ``num_components`` (``int``): components that are simulated.
        - ``component_widths`` (``tuple[int, ...] | None``): the active width of
          each component, or ``None`` under a stabilizer-rank strategy.
        - ``num_actions`` (``int | None``): total state-vector actions over the
          components, or ``None`` under a stabilizer-rank strategy.
        - ``error_channel_bits`` (``int``): outcome bits of the simplified noise
          channels, i.e. the sum of log2 of each channel's number of outcomes.
          This is not the number of random bits drawn per shot.
        - ``peak_bytes_per_shot`` (``int``): estimated peak memory of one shot,
          by which the default batch sizes are chosen.
        - ``compiled_bytes`` (``int``): memory of the compiled components.
        - ``device`` (``str``): where ``"active_statevector"`` samples:
          ``"metal"`` on an Apple GPU, else ``"cpu"`` (a stabilizer-rank
          strategy runs wherever JAX does). With ``device="auto"`` it is where
          the sampler ended up: ``"cpu"`` after its GPU kernel failed to
          compile or in a process forked after its parent used the GPU. A call
          that runs out of GPU memory samples on the CPU without changing it.
        """
        components = self._program.components
        widths: tuple[int, ...] | None = None
        num_actions: int | None = None
        compiled_bytes = 0
        statevectors = [c for c in components if isinstance(c, StatevectorComponent)]
        if len(statevectors) == len(components):
            widths = tuple(c.width for c in statevectors)
            num_actions = sum(c.num_actions for c in statevectors)
        for component in components:
            if isinstance(component, StatevectorComponent):
                compiled_bytes += _nbytes(component)
            else:
                compiled_bytes += sum(map(_nbytes, component.compiled_scalar_graphs))
        if self._shots is not None:
            peak = self._shots.bytes_per_shot()
        else:
            assert self._backend is not None
            peak = self._backend.peak_bytes_per_shot()
        return SamplerStats(
            active_width=None if widths is None else max(widths, default=0),
            num_direct_outputs=len(self._program.direct_f_indices),
            num_components=len(components),
            component_widths=widths,
            num_actions=num_actions,
            error_channel_bits=sum(
                channel.num_bits for channel in self._channel_sampler.channels
            ),
            peak_bytes_per_shot=peak,
            compiled_bytes=compiled_bytes,
            device=self._shots.device if self._shots is not None else "cpu",
        )

    def __repr__(self) -> str:
        """Return a string representation with compilation statistics."""
        stats = self.stats

        c_graphs = []
        c_params = []
        c_a_terms = []
        c_b_terms = []
        c_c_terms = []
        c_d_terms = []
        c_e_terms = []
        num_outputs = []

        for component in self._program.components:
            if isinstance(component, StatevectorComponent):
                num_outputs.append(len(component.output_indices))
                continue
            for circuit in component.compiled_scalar_graphs:
                num_outputs.append(len(component.output_indices))
                c_graphs.append(circuit.num_graphs)
                c_params.append(circuit.n_params)
                c_a_terms.append(circuit.node_phases.phases.size)
                c_b_terms.append(circuit.phase_terms.coeffs.size)
                c_c_terms.append(
                    circuit.pi_products.psi_params.shape[0]
                    * circuit.pi_products.psi_params.shape[1]
                )
                c_d_terms.append(
                    circuit.phase_pairs.alpha.size + circuit.phase_pairs.beta.size
                )
                c_e_terms.append(
                    circuit.float_terms.table.shape[0]
                    * circuit.float_terms.table.shape[1]
                )

        def _format_bytes(n: int) -> str:
            if n < 1024:
                return f"{n} B"
            if n < 1024**2:
                return f"{n / 1024:.1f} kB"
            return f"{n / (1024**2):.1f} MB"

        # NOTE: only the statistics of the backends in use are shown.
        parts = [f"{stats.num_direct_outputs} direct"]
        if stats.component_widths:
            parts.append(
                f"{stats.num_components} statevector components "
                f"(width ≤ {stats.active_width}, "
                f"{stats.num_actions} actions)"
            )
        if self._shots is not None:
            parts.append(f"samples on {stats.device}")
        if c_graphs:
            parts.append(f"{sum(c_graphs)} graphs")
        parts += [
            f"{stats.error_channel_bits} error channel bits",
            f"{max(num_outputs, default=0)} outputs for largest cc",
        ]
        if c_graphs:
            parts += [
                f"≤ {max(c_params)} parameters",
                f"{sum(c_a_terms)} A terms",
                f"{sum(c_b_terms)} B terms",
                f"{sum(c_c_terms)} C terms",
                f"{sum(c_d_terms)} D terms",
                f"{sum(c_e_terms)} E terms",
            ]
        parts.append(_format_bytes(stats.compiled_bytes))
        return f"{type(self).__name__}({', '.join(parts)})"


class CompiledMeasurementSampler(_CompiledSamplerBase):
    """Samples measurement outcomes from a quantum circuit.

    Follows ``stim.CompiledMeasurementSampler``. Each measurement record of the
    circuit is one output column.
    """

    def __init__(
        self,
        circuit: Circuit,
        *,
        strategy: SamplingStrategy = "active_statevector",
        seed: int | None = None,
        device: Device = "auto",
    ):
        """Create a measurement sampler.

        Args:
            circuit: The quantum circuit to compile.
            strategy: "active_statevector" (the default), or a stabilizer rank
                decomposition strategy ("cat5", "bss", "cutting"). The
                stabilizer rank strategies are provisional.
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
                samples in float32 on an Apple GPU when there is one that can
                run the circuit, and otherwise on the CPU, without a warning.
                "cpu" samples on the CPU in float64, on
                ``numba.get_num_threads()`` threads. "metal" samples on an Apple
                GPU or raises: without one, for a component of more than 11
                active qubits, a rotation within about 6e-5 π of a multiple of
                π/2, noise beyond the GPU's tables, or a call that runs out
                of GPU memory. The stabilizer rank strategies take only "auto".

        Raises:
            ValueError: If ``device`` is unknown, is not "auto" under a
                stabilizer-rank strategy, or is "metal" for a circuit that the
                GPU executor cannot run.
            RuntimeError: If ``device`` is "metal" and this process cannot use
                an Apple GPU.

        """
        super().__init__(
            circuit,
            sample_detectors=False,
            mode="sequential",
            seed=seed,
            strategy=strategy,
            device=device,
        )

    def sample(
        self,
        shots: int,
        *,
        batch_size: int | None = None,
        bit_packed: bool = False,
    ) -> np.ndarray:
        """Sample measurement outcomes from the circuit.

        Args:
            shots: The number of times to sample every measurement in the circuit.
            batch_size: The number of samples to process at once. Defaults to None,
                which chooses it from the available memory. With
                ``strategy="active_statevector"`` it bounds the shots a thread
                holds and does not change the samples.
                With a stabilizer-rank strategy on a GPU, setting this explicitly
                can help fully utilize VRAM; it changes the samples of a seed.
            bit_packed: Defaults to false. When set, results are bit-packed. The
                packed rows may be a strided view of a wider array.

        Returns:
            A boolean array of shape ``(shots, num_measurements)``, or with
            ``bit_packed`` a uint8 array of shape
            ``(shots, ceil(num_measurements / 8))`` in little-endian bit order.

        """
        columns = [np.arange(self._program.num_outputs)]
        return self._sample_outputs(shots, batch_size, columns, bit_packed=bit_packed)[
            0
        ]


def _maybe_bit_pack(array: np.ndarray, *, bit_packed: bool) -> np.ndarray:
    """Optionally bit-pack a boolean array."""
    if not bit_packed:
        return array
    return np.packbits(array.astype(np.bool_), axis=1, bitorder="little")


def _take_columns(samples: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """Return ``samples[:, columns]``, as a view when ``columns`` is a range."""
    start = int(columns[0]) if len(columns) else 0
    if np.array_equal(columns, np.arange(start, start + len(columns))):
        return samples[:, start : start + len(columns)]
    return samples[:, columns]


def _output_columns(
    num_detectors: int,
    num_outputs: int,
    *,
    prepend: bool,
    append: bool,
    separate: bool,
) -> list[np.ndarray]:
    """Return the output columns of each array that a detector sample returns."""
    detectors = np.arange(num_detectors)
    observables = np.arange(num_detectors, num_outputs)
    if separate:
        return [detectors, observables]
    return [
        np.concatenate([observables] * prepend + [detectors] + [observables] * append)
    ]


class CompiledDetectorSampler(_CompiledSamplerBase):
    """Samples detector and observable outcomes from a quantum circuit."""

    def __init__(
        self,
        circuit: Circuit,
        *,
        strategy: SamplingStrategy = "active_statevector",
        seed: int | None = None,
        device: Device = "auto",
    ):
        """Create a detector sampler.

        Args:
            circuit: The quantum circuit to compile.
            strategy: "active_statevector" (the default), or a stabilizer rank
                decomposition strategy ("cat5", "bss", "cutting"). The
                stabilizer rank strategies are provisional.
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
                samples in float32 on an Apple GPU when there is one that can
                run the circuit, and otherwise on the CPU, without a warning.
                "cpu" samples on the CPU in float64, on
                ``numba.get_num_threads()`` threads. "metal" samples on an Apple
                GPU or raises: without one, for a component of more than 11
                active qubits, a rotation within about 6e-5 π of a multiple of
                π/2, noise beyond the GPU's tables, or a call that runs out
                of GPU memory. The stabilizer rank strategies take only "auto".

        Raises:
            ValueError: If ``device`` is unknown, is not "auto" under a
                stabilizer-rank strategy, or is "metal" for a circuit that the
                GPU executor cannot run.
            RuntimeError: If ``device`` is "metal" and this process cannot use
                an Apple GPU.

        """
        super().__init__(
            circuit,
            sample_detectors=True,
            mode="sequential",
            seed=seed,
            strategy=strategy,
            device=device,
        )

    @overload
    def sample(
        self,
        shots: int,
        *,
        batch_size: int | None = None,
        prepend_observables: Literal[False] = False,
        append_observables: Literal[False] = False,
        separate_observables: Literal[True],
        bit_packed: Literal[False] = False,
        use_detector_reference_sample: bool = False,
        use_observable_reference_sample: bool = False,
        postselection_mask: np.ndarray | None = None,
        observable_expectations: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]: ...

    @overload
    def sample(
        self,
        shots: int,
        *,
        batch_size: int | None = None,
        prepend_observables: bool = False,
        append_observables: bool = False,
        separate_observables: Literal[True],
        bit_packed: bool = False,
        use_detector_reference_sample: bool = False,
        use_observable_reference_sample: bool = False,
        postselection_mask: np.ndarray | None = None,
        observable_expectations: Literal[False] = False,
    ) -> tuple[np.ndarray, np.ndarray]: ...

    @overload
    def sample(
        self,
        shots: int,
        *,
        batch_size: int | None = None,
        prepend_observables: bool = False,
        append_observables: bool = False,
        separate_observables: Literal[False] = False,
        bit_packed: bool = False,
        use_detector_reference_sample: bool = False,
        use_observable_reference_sample: bool = False,
        postselection_mask: np.ndarray | None = None,
        observable_expectations: Literal[False] = False,
    ) -> np.ndarray: ...

    def sample(
        self,
        shots: int,
        *,
        batch_size: int | None = None,
        prepend_observables: bool = False,
        append_observables: bool = False,
        separate_observables: bool = False,
        bit_packed: bool = False,
        use_detector_reference_sample: bool = False,
        use_observable_reference_sample: bool = False,
        postselection_mask: np.ndarray | None = None,
        observable_expectations: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Return detector samples from the circuit.

        The circuit must define the detectors using DETECTOR instructions. Observables
        defined by OBSERVABLE_INCLUDE instructions can also be included in the results
        as honorary detectors.

        Args:
            shots: The number of times to sample every detector in the circuit.
                An empty call (``shots=0``) draws no random numbers, leaving both
                the sampling stream and the reference-sample stream untouched.
            batch_size: The number of samples to process at once. Defaults to None,
                which chooses it from the available memory. With
                ``strategy="active_statevector"`` it bounds the shots a thread
                holds and does not change the samples.
                With a stabilizer-rank strategy on a GPU, setting this explicitly
                can help fully utilize VRAM; it changes the samples of a seed.
            separate_observables: Defaults to False. When set to True, the return value
                is a (detection_events, observable_flips) tuple instead of a flat
                detection_events array.
            prepend_observables: Defaults to false. When set, observables are included
                with the detectors and are placed at the start of the results.
            append_observables: Defaults to false. When set, observables are included
                with the detectors and are placed at the end of the results.
            bit_packed: Defaults to false. When set, results are bit-packed. The
                packed rows may be a strided view of a wider array.
            use_detector_reference_sample: Defaults to False. When True, a noiseless
                reference sample is computed and XORed with detector outcomes so that
                results represent deviations from the noiseless baseline. This should
                only be used when detectors are deterministic. Otherwise, it can
                unpredictably change the results.
            use_observable_reference_sample: Defaults to False. When True, a noiseless
                reference sample is computed and XORed with observable outcomes so that
                results represent deviations from the noiseless baseline. This should
                only be used when observables are deterministic. Otherwise, it can
                unpredictably change the results.
            postselection_mask: Optional boolean array of length ``num_detectors``.
                When set, only the shots in which every masked detector reads 0
                in the returned sample (after the reference sample is XOR-ed
                in, with ``use_detector_reference_sample``) are returned, so the
                result can have fewer than ``shots`` rows, and
                ``len(result) / shots`` is the acceptance rate. Without a mask,
                exactly ``shots`` rows are returned. A shot that a masked direct
                detector (an error bit or a constant) discards skips the
                components; with ``strategy="active_statevector"`` a masked
                component detector also stops a shot's simulation, while
                stabilizer-rank components are computed in full.
            observable_expectations: Defaults to False. When True (requires
                ``separate_observables=True``, ``bit_packed=False``,
                ``strategy="active_statevector"``, and ``device`` other than
                ``"metal"``; ``device="auto"`` runs the call on the CPU in
                ``float64``), the second element of the returned tuple is a
                ``float64`` array of shape ``(rows, num_observables)`` giving
                each shot's expectation of ``(-1)^obs`` conditioned on that
                shot's sampled trajectory up to the observable's final active
                measurement (its noise, any earlier sampled quantum
                measurements along that trajectory, and the component detectors
                settled before it after eliminating shared pure fair coins).
                Multi-observable noiseless circuits can therefore vary across
                shots when earlier random measurements affect later observables,
                while remaining unbiased. Mixed detector/observable components
                lazily build a detector-first CPU schedule on the first
                ``observable_expectations=True`` call whenever that does not
                increase the component's active width, leaving ordinary
                ``observable_expectations=False`` compilation, sampling plans,
                and GPU support unchanged; when an observable's final non-coin
                measurement cannot run strictly after every coin-free detector
                constraint of its component, its entry falls back to the
                unbiased sampled ``(-1)^obs`` in ``{-1.0, +1.0}``.

        Returns:
            A boolean array of shape ``(rows, num_columns)``, or with
            ``bit_packed`` a uint8 array of shape ``(rows, ceil(num_columns / 8))``
            in little-endian bit order. ``rows`` is ``shots``, or fewer with a
            ``postselection_mask``. The columns are the detectors, with the
            observables prepended and/or appended if requested. With
            ``separate_observables``, a ``(detectors, observables)`` tuple of such
            arrays holding the same shots (with ``observables`` in ``float64``
            when ``observable_expectations=True``).

        Warns:
            UserWarning: If a masked direct detector is a constant 1, without
                ``use_detector_reference_sample``, so that every shot is
                discarded.

        Raises:
            ValueError: If ``separate_observables`` is combined with
                ``prepend_observables`` or ``append_observables``, or if
                ``observable_expectations=True`` is used without
                ``separate_observables=True``, with ``bit_packed=True``, with a
                stabilizer-rank ``strategy``, or with ``device="metal"``.

        """
        if separate_observables and (prepend_observables or append_observables):
            raise ValueError(
                "Can't specify separate_observables=True with "
                "append_observables=True or prepend_observables=True"
            )
        if observable_expectations:
            if not separate_observables:
                raise ValueError(
                    "observable_expectations=True requires separate_observables=True"
                )
            if bit_packed:
                raise ValueError(
                    "Can't specify observable_expectations=True with bit_packed=True"
                )
            if self._strategy != "active_statevector":
                raise ValueError(
                    "observable_expectations=True requires "
                    f"strategy='active_statevector', got {self._strategy!r}"
                )
            if self._device == "metal":
                raise ValueError(
                    "observable_expectations=True is not supported with "
                    "device='metal'; use device='cpu' or device='auto'"
                )

        num_detectors = self._num_detectors
        mask = None
        if postselection_mask is not None:
            mask = np.asarray(postselection_mask, dtype=np.bool_)
            if mask.shape != (num_detectors,):
                raise ValueError(
                    f"postselection_mask must have shape ({num_detectors},), "
                    f"got {mask.shape}"
                )
            if not use_detector_reference_sample:
                indices, flips, direct_columns = self._direct_detectors
                always = direct_columns[(indices < 0) & flips]
                always = always[mask[always]]
                if len(always):
                    warnings.warn(
                        f"The postselected detectors {always.tolist()} always "
                        "read 1, so every shot is discarded. Did you mean "
                        "use_detector_reference_sample=True?",
                        stacklevel=2,
                    )
        num_outputs = self._program.num_outputs
        referenced = None
        if use_detector_reference_sample or use_observable_reference_sample:
            referenced = np.where(
                np.arange(num_outputs) < num_detectors,
                use_detector_reference_sample,
                use_observable_reference_sample,
            )
        columns = (
            [np.arange(num_detectors)]
            if observable_expectations
            else _output_columns(
                num_detectors,
                num_outputs,
                prepend=prepend_observables,
                append=append_observables,
                separate=separate_observables,
            )
        )
        arrays = self._sample_outputs(
            shots,
            batch_size,
            columns,
            bit_packed=bit_packed,
            mask=mask,
            referenced=referenced,
            expectations=observable_expectations,
        )
        return (arrays[0], arrays[1]) if separate_observables else arrays[0]


class CompiledStateProbs(_CompiledSamplerBase):
    """Computes measurement probabilities for a given state.

    Uses joint decomposition [0, n] where:
    - compiled_scalar_graphs[0]: normalization (0 outputs plugged)
    - compiled_scalar_graphs[1]: full joint probability (all outputs plugged)
    """

    def __init__(
        self,
        circuit: Circuit,
        *,
        sample_detectors: bool = False,
        strategy: SamplingStrategy = "cat5",
        seed: int | None = None,
    ):
        """Create a probability estimator.

        Args:
            circuit: The quantum circuit to compile.
            sample_detectors: If True, compute detector/observable probabilities.
            strategy: Stabilizer rank decomposition strategy ("cat5", "bss",
                "cutting"); "active_statevector" cannot compute probabilities.
            seed: Random seed. If None, a random seed is generated. Results are
                only deterministic for a fixed batch size, the same versions of
                Tsim and its dependencies (such as NumPy and JAX) and the same
                backend (CPU or GPU).

        """
        super().__init__(
            circuit,
            sample_detectors=sample_detectors,
            mode="joint",
            seed=seed,
            strategy=strategy,
        )

    def probability_of(self, state: np.ndarray, *, batch_size: int) -> np.ndarray:
        """Compute probabilities for a batch of error samples given a measurement state.

        Args:
            state: The measurement outcome state to compute probability for.
            batch_size: Number of error samples to use for estimation.

        Returns:
            Array of probabilities P(state | error_sample) for each error sample.

        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        expected_outputs = self._program.num_outputs
        if state.shape != (expected_outputs,):
            raise ValueError(
                f"state must have shape ({expected_outputs},), got {state.shape}"
            )
        f_samples = jnp.asarray(self._channel_sampler.sample(batch_size))
        p_norm = jnp.ones(batch_size)
        p_joint = jnp.ones(batch_size)

        if len(self._program.direct_f_indices) > 0:
            direct_bits = _direct_bits(self._program, f_samples)
            n_direct = len(self._program.direct_f_indices)
            targets = state[self._program.output_order[:n_direct]]
            p_joint = p_joint * (direct_bits == targets).all(axis=1)

        for component in self._program.components:
            assert isinstance(component, CompiledComponent)
            assert len(component.compiled_scalar_graphs) == 2

            f_selected = f_samples[:, component.f_selection]

            norm_circuit, joint_circuit = component.compiled_scalar_graphs

            # Normalization: only f-params
            p_norm = p_norm * jnp.abs(evaluate(norm_circuit, f_selected))

            # Joint probability: f-params + state
            component_state = state[list(component.output_indices)]
            tiled_state = jnp.tile(component_state, (batch_size, 1))
            joint_params = jnp.hstack([f_selected, tiled_state])
            p_joint = p_joint * jnp.abs(evaluate(joint_circuit, joint_params))

        return np.asarray(p_joint / p_norm)
