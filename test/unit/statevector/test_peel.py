import itertools
from math import pi
from test.helpers.statevector import (
    apply_pauli,
    assert_distributions_close,
    assert_matches_distribution,
    component_ops,
    f_patterns,
    mask_of,
    ops_distribution,
    output_indices,
    plan_distribution,
    quantum_components,
    reference_rotate,
    shot_sampler,
)

import numpy as np
import pytest

import tsim.statevector.program as program
import tsim.statevector.shared as shared
from tsim.circuit import Circuit
from tsim.statevector.pbc import (
    MEASUREMENT,
    ROTATION,
    ComponentLayout,
    PauliOps,
    _with_commutant_measurements,
    anticommute,
    read_pauli_ops,
)
from tsim.statevector.peel import (
    _determined_value,
    _exponential_sum,
    _paulis,
    peel_determined_outputs,
)
from tsim.statevector.schedule import schedule

Distribution = dict[tuple[int, ...], float]


def _phase_identity(
    extra: tuple = (), middle: tuple = (), before_readout: tuple = ()
) -> list[tuple]:
    """Return T on every parity of four |+⟩ qubits, as ``(gate, qubits, p)`` ops.

    For a nonzero basis state, 8 of the 15 parities are odd, so the T gates
    multiply to the identity, and an X measurement of each qubit reads 0. The
    T gates commute, but no Clifford rewrite removes them.
    """
    ops = list(extra)
    for v in range(1, 16):
        bits = [q for q in range(4) if v >> q & 1]
        ladder = [("CX", (q, bits[-1]), 0.0) for q in bits[:-1]]
        ops += [*ladder, ("T", (bits[-1],), 0.0), *ladder[::-1]]
        if v == 8:
            ops += middle
    return ops + list(before_readout)


READOUT = ((-4,), (-3,), (-2,), (-1,))
"""Records of each output: three detectors, then an observable."""


def _stim(ops: list[tuple], records: tuple = READOUT) -> str:
    """Return ``ops`` after RX on four qubits, then an MX of each.

    ``records`` gives each output's records: three detectors, then an observable.
    """
    lines = ["RX 0 1 2 3"]
    for gate, qubits, p in ops:
        targets = " ".join(map(str, qubits))
        lines.append(f"{gate}({p}) {targets}" if p else f"{gate} {targets}")
    *detectors, observable = (" ".join(f"rec[{k}]" for k in r) for r in records)
    lines += ["MX 0 1 2 3", *(f"DETECTOR {d}" for d in detectors)]
    lines += [f"OBSERVABLE_INCLUDE(0) {observable}"]
    return "\n".join(lines)


def _outputs(distribution: Distribution, records: tuple) -> Distribution:
    """Return the distribution of the outputs, parities of the X measurements."""
    result: Distribution = {}
    for key, p in distribution.items():
        outputs = tuple(sum(key[4 + k] for k in r) % 2 for r in records)
        result[outputs] = result.get(outputs, 0.0) + p
    return result


def _dense(ops: list[tuple]) -> Distribution:
    """Return the exact distribution of the X measurements after ``ops`` on |++++⟩.

    A dense state vector per noise branch; bit ``q`` of an index is qubit ``q``.
    """
    n = 4
    index = np.arange(2**n)

    def apply(gate: str, qubits: tuple, psi: np.ndarray) -> np.ndarray:
        if gate == "CX":
            control, target = qubits
            return psi[index ^ (((index >> control) & 1) << target)]
        (q,) = qubits
        if gate == "T":
            return reference_rotate(psi, 0, 1 << q, pi / 8, negate=False)
        return apply_pauli(psi, *{"X": (1 << q, 0), "Z": (0, 1 << q)}[gate])

    branches = [(1.0, np.full(2**n, 2 ** (-n / 2), dtype=complex))]
    for gate, qubits, p in ops:
        if gate == "CX":
            branches = [(w, apply(gate, qubits, psi)) for w, psi in branches]
            continue
        for q in qubits:
            if not gate.endswith("_ERROR"):
                branches = [(w, apply(gate, (q,), psi)) for w, psi in branches]
                continue
            branches = [
                branch
                for w, psi in branches
                for branch in ((w * (1 - p), psi), (w * p, apply(gate[0], (q,), psi)))
            ]
    result: Distribution = {}
    for weight, psi in branches:
        for q in range(n):
            bit = 1 << q
            low, high = psi[index & ~bit], psi[index | bit]
            psi = np.where(index & bit, low - high, low + high) / np.sqrt(2)
        for x in range(2**n):
            key = tuple((x >> q) & 1 for q in range(n))
            result[key] = result.get(key, 0.0) + weight * abs(psi[x]) ** 2
    return result


CIRCUITS = {
    "identity": _phase_identity(),
    "extra_t": _phase_identity(extra=(("T", (0,), 0.0),)),
    "noisy_readout": _phase_identity(before_readout=(("Z_ERROR", (0, 1, 2, 3), 0.1),)),
    "noisy_signs": _phase_identity(middle=(("X_ERROR", (1,), 0.2),)),
    "flipped": _phase_identity(
        before_readout=(("Z", (1,), 0.0), ("Z_ERROR", (0, 2), 0.1))
    ),
}


def _component_ops(name: str) -> PauliOps:
    (component,), layout = quantum_components(
        _stim(CIRCUITS[name]), sample_detectors=True
    )
    indices = output_indices(component)
    return read_pauli_ops(component, ComponentLayout.of(component, indices, layout))


def _peeled_outputs(ops: PauliOps) -> list[int]:
    """Return the slots of the outputs that measure the identity."""
    identity = (ops.slot >= 0) & ~ops.x.any(axis=1) & ~ops.z.any(axis=1)
    return sorted(ops.slot[identity].tolist())


def test_dense_reference_reads_zeros_after_the_phase_identity():
    assert_distributions_close(
        _dense(CIRCUITS["identity"]), {(0, 0, 0, 0): 1.0}, atol=1e-12
    )


@pytest.mark.parametrize("seed", range(20))
def test_exponential_sum_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    d = int(rng.integers(0, 9))
    upper = np.triu(rng.integers(0, 2, (d, d)), 1)
    linear = rng.integers(0, 2, d)
    total = sum(
        (-1) ** int((linear @ g + g @ upper @ g) % 2)
        for g in map(np.array, itertools.product((0, 1), repeat=d))
    )
    sign, r = _exponential_sum(
        mask_of(linear), [mask_of(row) for row in upper | upper.T]
    )
    assert sign * 2**r == total


def _random_ops(rng: np.random.Generator, num_f: int = 2) -> PauliOps:
    """Return random rotations, mostly by ±π/8, then commuting outputs.

    Repeated rotations make products of rotations diagonal, which determines
    outputs; a few rotations turn by another angle or flip with an f-bit, and
    rotations at the end commute with every output but not with every rotation.
    """
    n = int(rng.integers(1, 5))

    def pauli() -> tuple[np.ndarray, np.ndarray]:
        while True:
            x, z = rng.integers(0, 2, (2, n)).astype(bool)
            if x.any() or z.any():
                return x, z

    outputs: list[tuple[np.ndarray, np.ndarray]] = []
    for _ in range(int(rng.integers(1, 4))):
        x, z = pauli()
        if not any(anticommute(x, z, *other) for other in outputs):
            outputs.append((x, z))
    rotations = [pauli() for _ in range(int(rng.integers(1, 5)))]
    rotations += [rotations[k] for k in rng.integers(0, len(rotations), 3)]
    for _ in range(2):
        x, z = pauli()
        if not any(anticommute(x, z, *o) for o in outputs):
            rotations.append((x, z))
    num_rotations, num_outputs = len(rotations), len(outputs)
    angle = rng.choice([pi / 8, -pi / 8], num_rotations)
    angle[rng.random(num_rotations) < 0.05] = 0.3
    sign = rng.integers(0, 2, (num_rotations + num_outputs, 1 + num_f)).astype(bool)
    sign[:num_rotations, 1:] &= rng.random((num_rotations, 1)) < 0.1
    paulis = rotations + outputs
    return _with_commutant_measurements(
        PauliOps(
            kind=np.array([ROTATION] * num_rotations + [MEASUREMENT] * num_outputs),
            x=np.array([x for x, _ in paulis]),
            z=np.array([z for _, z in paulis]),
            angle=np.concatenate([angle, np.zeros(num_outputs)]),
            sign=sign,
            slot=np.array([-1] * num_rotations + list(range(num_outputs))),
        )
    )


def _expectation(ops: PauliOps, output: int) -> complex:
    """Return ⟨0|U† O U|0⟩ by dense simulation of the rotations, without f-bits."""
    psi = np.zeros(2**ops.num_lines, dtype=complex)
    psi[0] = 1
    for j in np.flatnonzero(ops.kind == ROTATION):
        x, z = mask_of(ops.x[j]), mask_of(ops.z[j])
        psi = reference_rotate(psi, x, z, ops.angle[j], bool(ops.sign[j, 0]))
    observable = apply_pauli(psi, mask_of(ops.x[output]), mask_of(ops.z[output]))
    return complex(np.vdot(psi, observable))


@pytest.mark.parametrize("seed", range(5))
def test_determined_values_match_dense_expectations(seed):
    rng = np.random.default_rng(seed)
    determined = 0
    for _ in range(300):
        ops = _random_ops(rng, num_f=0)
        rotations = np.flatnonzero(ops.kind == ROTATION)
        x, z = ops.x[rotations], ops.z[rotations]
        usable = ~np.tril(anticommute(x, z, x, z), -1).any(axis=1)
        usable &= np.abs(ops.angle[rotations]) == pi / 8
        for k in np.flatnonzero(ops.slot >= 0):
            acting = anticommute(ops.x[k], ops.z[k], x, z)
            if not acting.any() or (acting & ~usable).any():
                continue
            f = rotations[acting]
            paulis = _paulis(ops.x, ops.z)
            negative = mask_of(ops.sign[f, 0] != (ops.angle[f] < 0))
            value = _determined_value([paulis[j] for j in f], paulis[k], negative)
            expectation = _expectation(ops, int(k))
            if abs(abs(expectation) - 1) < 1e-9:
                assert value == pytest.approx(expectation.real, abs=1e-9)
                determined += 1
            else:
                assert value is None
    assert determined


@pytest.mark.parametrize("seed", range(40))
def test_peeling_keeps_the_exact_distribution_of_random_ops(seed):
    rng = np.random.default_rng(seed)
    for _ in range(10):
        ops = _random_ops(rng)
        peeled = peel_determined_outputs(ops)
        for f in f_patterns(ops.num_f):
            assert_distributions_close(
                ops_distribution(peeled, f), ops_distribution(ops, f), atol=1e-9
            )


def test_peeling_keeps_the_exact_distribution_of_the_test_circuits():
    for ops in component_ops():
        peeled = peel_determined_outputs(ops)
        for f in f_patterns(ops.num_f, limit=8):
            assert_distributions_close(
                ops_distribution(peeled, f), ops_distribution(ops, f), atol=1e-9
            )


@pytest.mark.parametrize(
    ("name", "peeled"),
    [
        ("identity", [0, 1, 2, 3]),
        ("noisy_readout", [0, 1, 2, 3]),
        ("flipped", [0, 1, 2, 3]),
        # NOTE: X0 reads a T|+⟩ state, so only X1 to X3 are determined.
        ("extra_t", [1, 2, 3]),
        # NOTE: the X error flips T gates on qubit 1; X1 is still determined, but
        # its rotations' signs read the error, so it is not peeled.
        ("noisy_signs", [3]),
    ],
)
def test_determined_outputs_and_only_they_are_measured_as_the_identity(name, peeled):
    ops = _component_ops(name)
    assert _peeled_outputs(ops) == []
    assert _peeled_outputs(peel_determined_outputs(ops)) == peeled


def test_rotations_by_other_angles_are_not_peeled():
    ops = _component_ops("identity")
    rotated = PauliOps(
        ops.kind, ops.x, ops.z, np.where(ops.angle == 0, 0, 0.3), ops.sign, ops.slot
    )
    assert peel_determined_outputs(rotated) is rotated


def _ops(rotations: list[tuple[str, float, int]], outputs: list[tuple[str, int]]):
    """Return ``PauliOps`` of signed rotations, then outputs, from Pauli letters."""
    paulis = [p for p, *_ in rotations] + [p for p, _ in outputs]
    x = np.array([[c in "XY" for c in p] for p in paulis])
    z = np.array([[c in "ZY" for c in p] for p in paulis])
    num_rotations, num_outputs = len(rotations), len(outputs)
    signs = [s for *_, s in rotations] + [s for _, s in outputs]
    return _with_commutant_measurements(
        PauliOps(
            kind=np.array([ROTATION] * num_rotations + [MEASUREMENT] * num_outputs),
            x=x,
            z=z,
            angle=np.array([a for _, a, _ in rotations] + [0.0] * num_outputs),
            sign=np.array(signs, dtype=bool)[:, None],
            slot=np.array([-1] * num_rotations + list(range(num_outputs))),
        )
    )


def test_the_unpeeled_ops_are_kept_when_they_schedule_narrower():
    # NOTE: the IY rotations cancel, so ZZ is determined; measured right after
    # them, it frees their direction for the YY and ZZ rotations, which the
    # (trivial) commutant of the peeled ops does not make up for.
    t = pi / 8
    ops = _ops(
        [
            ("IY", t, 0),
            ("YY", -t, 0),
            ("ZI", -t, 0),
            ("ZI", t, 1),
            ("IY", -t, 0),
            ("YY", -t, 0),
            ("ZZ", -t, 0),
        ],
        [("YX", 0), ("ZZ", 1)],
    )
    peeled = peel_determined_outputs(ops)
    assert _peeled_outputs(peeled) == [1]
    assert schedule(peeled).width > schedule(ops).width == 1
    chosen, scheduled = program._schedule_peeled(ops)
    assert chosen is ops
    assert scheduled.width == 1


def test_the_peeled_ops_are_kept_when_they_schedule_no_wider():
    ops = _component_ops("identity")
    chosen, scheduled = program._schedule_peeled(ops)
    assert _peeled_outputs(chosen) == [0, 1, 2, 3]
    assert scheduled.width == 0


@pytest.mark.parametrize("name", sorted(CIRCUITS))
@pytest.mark.parametrize("sample_detectors", [True, False])
def test_peeled_plans_match_the_ops_they_were_read_from(name, sample_detectors):
    (component,), layout = quantum_components(
        _stim(CIRCUITS[name]), sample_detectors=sample_detectors
    )
    indices = output_indices(component)
    ops = read_pauli_ops(component, ComponentLayout.of(component, indices, layout))
    planned, _ = program.plan_component(component, indices, layout)
    for f in f_patterns(ops.num_f):
        assert_distributions_close(
            plan_distribution(planned, f), ops_distribution(ops, f), atol=1e-9
        )


@pytest.mark.parametrize(
    ("name", "peeled", "unpeeled"),
    [("identity", 0, 4), ("extra_t", 1, 4), ("noisy_signs", 3, 4)],
)
def test_peeling_narrows_the_array(monkeypatch, name, peeled, unpeeled):
    circuit = Circuit(_stim(CIRCUITS[name]))
    assert circuit.compile_detector_sampler().stats.active_width == peeled
    monkeypatch.setattr(program, "peel_determined_outputs", lambda ops: ops)
    assert circuit.compile_detector_sampler().stats.active_width == unpeeled


@pytest.mark.parametrize("name", sorted(CIRCUITS))
def test_samples_match_a_dense_simulation(name):
    sampler = Circuit(_stim(CIRCUITS[name])).compile_detector_sampler(seed=1)
    samples = sampler.sample(40_000, append_observables=True, batch_size=10_000)
    assert_matches_distribution(samples, _dense(CIRCUITS[name]))


@pytest.mark.parametrize("name", ["extra_t", "noisy_readout", "noisy_signs"])
def test_postselected_samples_match_a_dense_simulation(name):
    sampler = Circuit(_stim(CIRCUITS[name])).compile_detector_sampler(seed=2)
    mask = np.array([True, False, True])
    samples = sampler.sample(40_000, append_observables=True, postselection_mask=mask)
    exact = _dense(CIRCUITS[name])
    kept = {k: p for k, p in exact.items() if not (k[0] or k[2])}
    total = sum(kept.values())
    assert len(samples) == pytest.approx(40_000 * total, abs=5 * np.sqrt(40_000))
    assert_matches_distribution(samples, {k: p / total for k, p in kept.items()})


def test_reference_flips_of_peeled_outputs_match_a_dense_simulation():
    sampler = Circuit(_stim(CIRCUITS["flipped"])).compile_detector_sampler(seed=3)
    samples = sampler.sample(
        40_000,
        append_observables=True,
        use_detector_reference_sample=True,
        use_observable_reference_sample=True,
    )
    # NOTE: Z1 makes detector 1 read 1 without noise, which the reference removes.
    exact: Distribution = {}
    for key, p in _dense(CIRCUITS["flipped"]).items():
        flipped = (key[0], key[1] ^ 1, key[2], key[3])
        exact[flipped] = exact.get(flipped, 0.0) + p
    assert_matches_distribution(samples, exact)


@pytest.mark.parametrize("records", [READOUT, ((-4, -3), (-3, -2), (-2, -1), (-4, -1))])
@pytest.mark.parametrize("bit_packed", [False, True])
@pytest.mark.parametrize("postselect", [False, True])
def test_a_component_whose_outputs_read_no_outcome_is_not_run(
    monkeypatch, records, bit_packed, postselect
):
    # NOTE: every output is peeled, so they read the noise alone, like direct
    # outputs; running the component's tape would only cost time. Parities of
    # measurements make outputs of several f-bits.
    def fail(*args):
        raise AssertionError("a component that reads no outcome ran")

    monkeypatch.setattr(shared, "run_lanes", fail)
    text = _stim(CIRCUITS["noisy_readout"], records)
    sampler = Circuit(text).compile_detector_sampler(seed=4)
    layout = shot_sampler(sampler).layout
    assert layout.components == ()
    assert layout.noise_only.all()
    stats = sampler.stats
    assert (stats.active_width, stats.num_components) == (0, 0)
    assert stats.num_direct_outputs == 4
    mask = np.array([True, True, False]) if postselect else None
    samples = sampler.sample(
        40_000, append_observables=True, bit_packed=bit_packed, postselection_mask=mask
    )
    if bit_packed:
        samples = np.unpackbits(samples, axis=1, count=4, bitorder="little")
    exact = _outputs(_dense(CIRCUITS["noisy_readout"]), records)
    if postselect:
        exact = {k: p for k, p in exact.items() if not (k[0] or k[1])}
        exact = {k: p / sum(exact.values()) for k, p in exact.items()}
    assert_matches_distribution(samples, exact)


def test_a_skipped_component_is_screened_beside_one_that_runs():
    # NOTE: qubit 4 reads T|+⟩ in its own component, which runs; the peeled
    # outputs of the other component are screened before it.
    text = _stim(CIRCUITS["noisy_readout"]) + "\nRX 4\nT 4\nMX 4\nDETECTOR rec[-1]"
    sampler = Circuit(text).compile_detector_sampler(seed=5)
    layout = shot_sampler(sampler).layout
    assert len(layout.components) == 1
    assert layout.noise_only.tolist() == [True, True, True, False, True]
    mask = np.array([True, False, False, True])
    samples = sampler.sample(40_000, append_observables=True, postselection_mask=mask)
    one = np.sin(pi / 8) ** 2
    exact = {
        (*key[:3], bit, key[3]): p * (one if bit else 1 - one)
        for key, p in _dense(CIRCUITS["noisy_readout"]).items()
        for bit in (0, 1)
    }
    kept = {k: p for k, p in exact.items() if not (k[0] or k[3])}
    total = sum(kept.values())
    assert len(samples) == pytest.approx(40_000 * total, abs=5 * np.sqrt(40_000))
    assert_matches_distribution(samples, {k: p / total for k, p in kept.items()})
