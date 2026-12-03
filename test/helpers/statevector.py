"""Dense reference simulations for testing ``strategy="active_statevector"``.

Bit ``q`` of a basis-state index is qubit ``q`` (a line, or an array axis).
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import replace
from functools import cache
from math import cos, sin

import jax.numpy as jnp
import numba
import numpy as np
from zxparam import Graph

import tsim.statevector.shared as shared
from tsim.circuit import Circuit
from tsim.compile.evaluate import evaluate
from tsim.compile.pipeline import classify_direct
from tsim.core.graph import prepare_graph
from tsim.core.params import ParamLayout
from tsim.core.types import CompiledComponent
from tsim.statevector.pbc import (
    ROTATION,
    ComponentLayout,
    PauliOps,
    read_pauli_ops,
)
from tsim.statevector.plan import MeasureActive, Plan, Rotate
from tsim.statevector.shared import (
    KeyBasis,
    LaneProgram,
    LaneScratch,
    SharingProgram,
    key_basis,
    lane_program,
    lane_scratch,
    scratch_width,
    sharing_program,
)
from tsim.statevector.shots import ShotSampler
from tsim.utils.kernels import PARALLEL_WORK

Distribution = dict[tuple[int, ...], float]

CIRCUITS: dict[str, str] = {
    "t_interference": """
        R 0
        H 0
        T 0
        H 0
        T 0
        H 0
        X_ERROR(0.1) 0
        T 0
        H 0
        M 0
        DETECTOR rec[-1]
    """,
    "t_ghz": """
        R 0 1 2
        H 0
        CNOT 0 1
        CNOT 1 2
        T 0 1 2
        H 0 1 2
        DEPOLARIZE1(0.05) 0 1 2
        T 0 1
        CZ 0 1
        H 0 1
        M 0 1 2
        DETECTOR rec[-3] rec[-2]
        DETECTOR rec[-2] rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-1]
    """,
    "rotations": """
        R 0 1
        U3(0.3, 0.24, 0.49) 0
        CNOT 0 1
        R_Z(0.13) 1
        R_X(0.21) 0
        Z_ERROR(0.2) 0
        R_Y(0.4) 1
        CZ 0 1
        H 1
        M 0 1
        DETECTOR rec[-1]
        DETECTOR rec[-2]
    """,
    "injection_check": """
        R 0 1 2 3
        H 0
        T 0
        CNOT 0 1
        CNOT 0 2
        DEPOLARIZE1(0.02) 0 1 2
        CNOT 0 3
        CNOT 1 3
        M 3
        DETECTOR rec[-1]
        R 3
        CNOT 1 3
        CNOT 2 3
        X_ERROR(0.05) 3
        M 3
        DETECTOR rec[-1]
        CNOT 0 2
        CNOT 0 1
        T_DAG 0
        H 0
        M 0 1 2
        DETECTOR rec[-2]
        DETECTOR rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-3]
    """,
    "midcircuit_feedforward": """
        R 0 1 2
        H 0 1
        T 0 1
        CNOT 0 2
        CNOT 1 2
        X_ERROR(0.1) 2
        M 2
        CX rec[-1] 0
        T 0
        CNOT 0 1
        H 0 1
        Z_ERROR(0.1) 1
        T 1
        H 1
        MR 0
        H 0
        T 0
        H 0
        M 0 1
        DETECTOR rec[-1] rec[-4]
        DETECTOR rec[-2] rec[-3]
        OBSERVABLE_INCLUDE(0) rec[-2]
    """,
    "two_components": """
        R 0 1 2 3 4
        X_ERROR(0.2) 4
        H 0 2
        T 0 2
        H 0 2
        T 0 2
        CNOT 0 1
        CNOT 2 3
        X_ERROR(0.1) 1 3
        T 1 3
        H 0 1 2 3
        M 4 0 1 2 3
        DETECTOR rec[-5]
        DETECTOR rec[-4] rec[-3]
        DETECTOR rec[-2] rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-4]
    """,
    "clifford_component": """
        X_ERROR(0.5) 0
        R 1
        H 1
        M 0 1
        DETECTOR rec[-2]
        DETECTOR rec[-1] rec[-2]
    """,
    "classical_wiring": """
        R 0 1 2
        H 0 1
        T 0 1
        CNOT 0 2
        M 0
        M 0
        X_ERROR(0.2) 0
        M 0
        CZ 1 2
        MPP X1*Z2
        CX rec[-1] 2
        M 1 2
        DETECTOR rec[-6] rec[-5]
        DETECTOR rec[-4]
        OBSERVABLE_INCLUDE(0) rec[-3] rec[-1]
    """,
}


# NOTE: circuits for paths of the trajectory-sharing executor (``shared.run_lanes``)
# that ``CIRCUITS`` misses; too costly for the stabilizer-rank strategies.
SHARING_CIRCUITS: dict[str, str] = {
    # NOTE: the outcome XOR an X error: a lane of outcome 1 dies under
    # postselection, but for its shots with the error, which it rescues.
    "rescue": """
        R 0
        H 0
        T 0
        H 0
        T 0
        H 0
        X_ERROR(0.3) 0
        M 0
        DETECTOR rec[-1]
    """,
    # NOTE: each T after the first reads one more coin, so the coordinates of
    # coins follow one another and join one pass over the shots.
    "merged_coin_passes": """
        R 0
        MX 1 2 3
        H 0
        T 0
        CX rec[-3] 0
        T 0
        CX rec[-2] 0
        T 0
        CX rec[-1] 0
        T 0
        H 0
        M 0
        DETECTOR rec[-1]
    """,
    # NOTE: the second T undoes the first for a coin of 1, so that lane's
    # measurement is certain.
    "certain_outcome": """
        R 0
        MX 1
        H 0
        T 0
        CX rec[-1] 0
        T 0
        H 0
        M 0
        DETECTOR rec[-1]
    """,
    # NOTE: two signs read one coin and different key bits, so the second
    # coordinate is the parity of two key bits (reduced on the coin).
    "multi_bit_coordinate": """
        MRX 0
        H 2
        T_DAG 2
        R_X(-0.3474) 1
        CX rec[-1] 1
        CZ 1 2
        CZ rec[-1] 2
        M 0
        MRX 0
        CX 0 1
        T_DAG 1
        T_DAG 0
        R_Y(-1.1062) 1
        T 0
        ISWAP 2 0
        CZ rec[-3] 0
        DEPOLARIZE2(0.5) 0 2
        H 0
        CY 1 2
        SQRT_X 1
        SWAP 1 2
        CX 2 0
        SQRT_Y 0
        T 0
        MPP Y0*X1
        MR 1
        MRX 0
        MX 0
        CZ rec[-4] 0
        MX 2
        H 0
        M 0 1 2
        DETECTOR rec[-11] rec[-3]
    """,
}


def quantum_components(
    text: str, *, sample_detectors: bool
) -> tuple[list[Graph], ParamLayout]:
    """Return the non-direct components of a circuit's prepared sampling graph."""
    prepared = prepare_graph(Circuit(text), sample_detectors=sample_detectors)
    components = [
        component
        for component in prepared.graph.connected_components()
        if classify_direct(component, prepared.layout) is None
    ]
    return components, prepared.layout


def output_indices(component: Graph) -> list[int]:
    """Return the global output index of each of ``component``'s outputs."""
    return [
        port for v in component.outputs() if (port := component.port(v)) is not None
    ]


@cache
def component_ops() -> tuple[PauliOps, ...]:
    """Return the ops of every non-direct component of the test circuits, both modes."""
    ops = []
    for name in sorted(CIRCUITS):
        for sample_detectors in (True, False):
            components, layout = quantum_components(
                CIRCUITS[name], sample_detectors=sample_detectors
            )
            for component in components:
                indices = output_indices(component)
                component_layout = ComponentLayout.of(component, indices, layout)
                ops.append(read_pauli_ops(component, component_layout))
    return tuple(ops)


def f_patterns(num_f: int, limit: int = 32) -> list[tuple[int, ...]]:
    """Return every f-bit pattern, or all-zero plus ``limit`` random ones."""
    if 2**num_f <= limit:
        return [tuple(p) for p in itertools.product((0, 1), repeat=num_f)]
    rng = np.random.default_rng(0)
    random = [tuple(int(b) for b in rng.integers(0, 2, num_f)) for _ in range(limit)]
    return [(0,) * num_f, *random]


def assert_distributions_close(
    got: Distribution, expected: Distribution, atol: float = 1e-6
) -> None:
    """Assert that two outcome distributions agree entry by entry."""
    for key in set(got) | set(expected):
        a, b = got.get(key, 0.0), expected.get(key, 0.0)
        assert abs(a - b) <= atol, (key, a, b)


def parity(values: np.ndarray | int) -> np.ndarray:
    """Return the parity of the set bits of each non-negative integer."""
    remaining = np.asarray(values, dtype=np.uint64).copy()
    result = np.zeros(remaining.shape, dtype=np.uint64)
    while remaining.any():
        result ^= remaining & np.uint64(1)
        remaining >>= np.uint64(1)
    return result.astype(bool)


def mask_of(bits: Sequence[bool] | np.ndarray) -> int:
    """Return the integer whose bit ``q`` is ``bits[q]``."""
    return sum(1 << q for q, bit in enumerate(bits) if bit)


def apply_pauli(psi: np.ndarray, x: int, z: int) -> np.ndarray:
    """Return P·ψ for P = i^|x∧z| X^x Z^z."""
    index = np.arange(len(psi))
    flipped = index ^ x
    i_power = (1, 1j, -1, -1j)[bin(x & z).count("1") % 4]
    signs = np.where(parity(flipped & z), -1, 1)
    return i_power * signs * psi[flipped]


def ops_distribution(ops: PauliOps, f: Sequence[int]) -> Distribution:
    """Return the exact distribution of the recorded outcomes of ``ops``.

    The state starts in |0…0⟩. A measurement records the eigenvalue bit of its
    signed Pauli; a forgotten one only branches.
    """
    f_vector = np.asarray(f, dtype=np.int64)
    psi = np.zeros(2**ops.num_lines, dtype=complex)
    psi[0] = 1
    branches: list[tuple[np.ndarray, dict[int, int]]] = [(psi, {})]
    for j in range(ops.num_ops):
        sign = (int(ops.sign[j, 0]) + int(ops.sign[j, 1:] @ f_vector)) & 1
        x, z = mask_of(ops.x[j]), mask_of(ops.z[j])
        slot = int(ops.slot[j])
        updated: list[tuple[np.ndarray, dict[int, int]]] = []
        for state, record in branches:
            paulied = (-1) ** sign * apply_pauli(state, x, z)
            if ops.kind[j] == ROTATION:
                rotated = cos(ops.angle[j]) * state - 1j * sin(ops.angle[j]) * paulied
                updated.append((rotated, record))
                continue
            for bit in (0, 1):
                projected = (state + (-1) ** bit * paulied) / 2
                if np.vdot(projected, projected).real < 1e-15:
                    continue
                updated.append(
                    (projected, {**record, slot: bit} if slot >= 0 else record)
                )
        branches = updated
    result: Distribution = {}
    for state, record in branches:
        key = tuple(record[s] for s in range(ops.num_outputs))
        result[key] = result.get(key, 0.0) + float(np.vdot(state, state).real)
    return result


def reference_rotate(
    psi: np.ndarray, x: int, z: int, angle: float, negate: bool
) -> np.ndarray:
    """Return exp(-iθ (±P)) ψ, the ``ROTATE`` and ``ROTATE_DIAG`` kernels."""
    sign = -1 if negate else 1
    return cos(angle) * psi - 1j * sin(angle) * sign * apply_pauli(psi, x, z)


def reference_measure(
    psi: np.ndarray, x: int, z: int, pivot: int, outcome: int
) -> tuple[np.ndarray, float]:
    """Return the ``MEASURE`` / ``MEASURE_DIAG`` kernel's state and outcome probability.

    The kernel projects onto the (-1)^outcome eigenspace of P and resets the
    pivot axis to |0⟩: it keeps the pivot-0 half and renormalizes.
    """
    index = np.arange(len(psi))
    keep = ((index >> pivot) & 1) == 0
    norm = float(np.vdot(psi, psi).real)
    if x:
        paulied = apply_pauli(psi, x, z)
        expectation = float(np.vdot(psi, paulied).real)
        p1 = min(max((norm - expectation) / (2 * norm), 0.0), 1.0)
        p = p1 if outcome else 1 - p1
        projected = (psi + (-1) ** outcome * paulied) / np.sqrt(
            max(2 * norm * p, 1e-300)
        )
        return np.where(keep, projected, 0), p
    odd = parity(index & z)
    p1 = float(np.sum(np.abs(psi[odd]) ** 2)) / norm
    p = p1 if outcome else 1 - p1
    source = index ^ ((odd ^ bool(outcome)).astype(np.int64) << pivot)
    return np.where(keep, psi[source] / np.sqrt(max(norm * p, 1e-300)), 0), p


def plan_distribution(plan: Plan, f: Sequence[int]) -> Distribution:
    """Return the exact output distribution of a plan by enumerating its branches."""
    result: Distribution = {}

    def walk(a: int, psi: np.ndarray, symbols: list[int], weight: float) -> None:
        if weight < 1e-14:
            return
        if a == len(plan.actions):
            key = tuple(output.evaluate(symbols) for output in plan.outputs)
            result[key] = result.get(key, 0.0) + weight
            return
        action = plan.actions[a]
        if isinstance(action, Rotate):
            negate = bool(action.sign.evaluate(symbols))
            rotated = reference_rotate(psi, action.x, action.z, action.angle, negate)
            walk(a + 1, rotated, symbols, weight)
            return
        for outcome in (0, 1):
            if isinstance(action, MeasureActive):
                new, p = reference_measure(
                    psi, action.x, action.z, action.pivot, outcome
                )
            else:
                new, p = psi, 0.5
            branched = list(symbols)
            branched[action.branch] = outcome
            walk(a + 1, new, branched, weight * p)

    psi = np.zeros(2**plan.width, dtype=complex)
    psi[0] = 1
    walk(0, psi, [*f, *[0] * plan.num_branches], 1.0)
    return result


def stabilizer_rank_distribution(
    compiled: CompiledComponent, f: Sequence[int]
) -> Distribution:
    """Return P(outputs | f) of a joint-mode stabilizer-rank component."""
    norm_graphs, joint_graphs = compiled.compiled_scalar_graphs
    outcomes = list(itertools.product((0, 1), repeat=len(compiled.output_indices)))
    params = np.array([[*f, *o] for o in outcomes], dtype=np.uint8)
    params = params.reshape(len(outcomes), len(f) + len(compiled.output_indices))
    joint = np.abs(np.asarray(evaluate(joint_graphs, jnp.asarray(params))))
    f_row = np.array([list(f)], dtype=np.uint8).reshape(1, len(f))
    norm = float(np.abs(np.asarray(evaluate(norm_graphs, jnp.asarray(f_row))))[0])
    return {o: float(p) / norm for o, p in zip(outcomes, joint, strict=True)}


_PAULI_MATRICES = {
    (0, 0): np.eye(2),
    (1, 0): np.array([[0, 1], [1, 0]]),
    (0, 1): np.diag([1, -1]),
    (1, 1): np.array([[0, -1j], [1j, 0]]),
}


def pauli_matrix(x: int, z: int, num_qubits: int) -> np.ndarray:
    """Return the dense matrix of P = i^|x∧z| X^x Z^z (bit q is qubit q)."""
    matrix = np.ones((1, 1), dtype=complex)
    for q in reversed(range(num_qubits)):
        matrix = np.kron(matrix, _PAULI_MATRICES[((x >> q) & 1, (z >> q) & 1)])
    return matrix


def assert_matches_distribution(
    samples: np.ndarray, distribution: Distribution
) -> None:
    """Assert that sampled rows follow ``distribution`` (5σ + 3 per outcome)."""
    shots = samples.shape[0]
    counts: dict[tuple[int, ...], int] = {}
    for row in samples.astype(int):
        key = tuple(row.tolist())
        counts[key] = counts.get(key, 0) + 1
    for key in set(counts) | set(distribution):
        p = distribution.get(key, 0.0)
        expected = shots * p
        sigma = np.sqrt(shots * p * (1 - p))
        assert abs(counts.get(key, 0) - expected) <= 5 * sigma + 3, (
            key,
            counts.get(key, 0),
            expected,
        )


def assert_counts_match(samples: np.ndarray, reference: np.ndarray) -> None:
    """Assert that two sets of sampled rows have the same row distribution."""
    width = samples.shape[1]
    powers = 2 ** np.arange(width)
    bins = 2**width
    a = np.bincount(samples.astype(np.int64) @ powers, minlength=bins)
    b = np.bincount(reference.astype(np.int64) @ powers, minlength=bins)
    scale_a, scale_b = 1 / samples.shape[0], 1 / reference.shape[0]
    pooled = (a + b) / (samples.shape[0] + reference.shape[0])
    sigma = np.sqrt(pooled * (1 - pooled) * (scale_a + scale_b))
    assert np.all(
        np.abs(a * scale_a - b * scale_b) <= 5 * sigma + 3 * (scale_a + scale_b)
    )


def shot_sampler(sampler) -> ShotSampler:
    """Return a sampler's shot-word executor."""
    assert sampler._shots is not None
    return sampler._shots


def set_sharing(sampler, share: bool):
    """Turn a sampler's trajectory sharing on or off, and return the sampler."""
    shot_sampler(sampler)._share = share
    return sampler


def _local(compiled, postselected):
    """Return a component with outputs at bits 0, 1, …, its key and its mask."""
    local = replace(compiled, output_indices=tuple(range(compiled.num_outputs)))
    if postselected is None:
        postselected = np.zeros(compiled.num_outputs, dtype=bool)
    return local, key_basis(local), postselected


def component_program(compiled, postselected=None) -> tuple[KeyBasis, SharingProgram]:
    """Return a component's key basis and ``SharingProgram``, outputs at bits 0, 1, …."""
    local, key, postselected = _local(compiled, postselected)
    output_words = -(-compiled.num_outputs // 64)
    return key, sharing_program(local, key, output_words, postselected)


def component_lane_program(compiled, postselected=None) -> tuple[KeyBasis, LaneProgram]:
    """Return a component's key basis and the ``LaneProgram`` that the GPU tapes run."""
    local, key, postselected = _local(compiled, postselected)
    output_words = -(-compiled.num_outputs // 64)
    return key, lane_program(local, key, output_words, postselected)


def garbage_scratch(shots: int, width: int, seed: int = 0) -> LaneScratch:
    """Return ``run_lanes`` scratch full of random values, as a reused one may be."""
    rng = np.random.default_rng(seed)
    scratch = lane_scratch(shots, width)
    for array in scratch:
        array[...] = rng.integers(
            0, np.iinfo(array.dtype).max, array.shape, array.dtype
        )
    return scratch


def sample_lanes(
    compiled,
    f_params,
    seed,
    share=True,
    postselected=None,
    flipped=None,
    first_shot=0,
    work=None,
    parallel_work=PARALLEL_WORK,
    scratch_seed=None,
    bucket_cost=None,
):
    """Sample one statevector component's outputs from given f-params.

    The shot words hold the component's outputs (their f-parts, constants and
    ``flipped`` bits) and its key, as ``tsim.statevector.shots`` lays them out, and
    ``run_lanes`` adds the branch parts, with scratch full of garbage (drawn by
    ``scratch_seed``, by default ``seed``). Returns
    ``(samples, deviation, stats)``; ``stats["alive"]`` tells which shots no
    pruning discarded, whose samples are the only finished ones. ``work`` (by
    default the shots times the amplitudes) picks the kernel's serial or
    parallel compilation, and ``parallel_work`` its parallel amplitude loops;
    ``bucket_cost`` (by default ``shared._BUCKET_COST``) when shots group by key.
    """
    key, program = component_program(compiled, postselected)
    tape = compiled.tape
    num_f = len(tape.f_selection)
    num_outputs = compiled.num_outputs
    f = np.asarray(f_params)[:, list(tape.f_selection)].astype(np.uint8)
    output_bits = tape.output_row
    f_parts = (f @ output_bits[:, :num_f].T.astype(np.uint8)) % 2 == 1
    constant = np.asarray(tape.output_const, dtype=bool)
    if flipped is not None:
        constant = constant ^ np.asarray(flipped, dtype=bool)
    keys = (f @ key.rows.T.astype(np.uint8)) % 2 == 1
    output_words = -(-num_outputs // 64)
    words = np.ascontiguousarray(
        np.hstack(
            [
                shared.pack_bits(f_parts ^ constant, output_words),
                shared.pack_bits(keys, -(-len(key.rows) // 64)),
            ]
        )
    )
    alive = np.ones(len(words), dtype=np.bool_)
    deviation, groups, peak, size, dead = shared.run_lanes(
        len(words) << compiled.width if work is None else work,
        words,
        alive,
        first_shot,
        np.uint64(seed),
        share,
        program,
        shared.pack_bits(constant, output_words),
        *garbage_scratch(
            len(words),
            scratch_width(program),
            seed if scratch_seed is None else scratch_seed,
        ),
        # NOTE: reused amplitudes hold garbage too.
        np.full((len(words), 1 << compiled.width), np.nan, dtype=np.complex128),
        shared._POISON,
        shared._BUCKET_COST if bucket_cost is None else bucket_cost,
        parallel_work,
        numba.get_num_threads(),
    )
    bits = np.unpackbits(
        words[:, :output_words].view(np.uint8), axis=1, bitorder="little"
    )
    stats = {
        "groups": groups,
        "peak lanes": peak,
        "lanes": size,
        "dead": dead,
        "alive": alive,
    }
    return bits[:, :num_outputs].astype(bool), float(deviation), stats
