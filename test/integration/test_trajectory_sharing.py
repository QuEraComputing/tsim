"""Trajectory sharing end to end, against the stabilizer-rank strategy."""

from test.helpers.gen import gen_stim_circuit
from test.helpers.statevector import (
    CIRCUITS,
    SHARING_CIRCUITS,
    assert_counts_match,
    set_sharing,
    shot_sampler,
)

import numba
import numpy as np
import pytest
from numba.core import config as numba_config

import tsim.statevector.shots as shots_module
import tsim.utils.kernels as kernels
from tsim.circuit import Circuit

# NOTE: t_ghz plus a direct detector (detector 2); t_ghz's random detectors give
# reference bits of 1 for some seeds.
GHZ_WITH_DIRECT_DETECTOR = """
R 0 1 2 3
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
X_ERROR(0.2) 3
M 3
DETECTOR rec[-1]
"""


def _sharing_stats(sampler):
    return shot_sampler(sampler).sharing_stats


def _accepted(sampler, shots, mask, *, reference=False):
    detectors, observables = sampler.sample(
        shots,
        batch_size=5_000,
        separate_observables=True,
        postselection_mask=mask,
        use_detector_reference_sample=reference,
    )
    assert not detectors.any()
    return len(detectors) / shots, np.concatenate([detectors, observables], axis=1)


@pytest.mark.parametrize("reference", [False, True])
def test_pruning_through_the_sampler_keeps_the_accepted_distribution(reference):
    circuit = Circuit(GHZ_WITH_DIRECT_DETECTOR)
    mask = np.ones(circuit.num_detectors, dtype=bool)
    shots = 40_000
    seed = 1
    if reference:
        for seed in range(1, 40):
            sampler = circuit.compile_detector_sampler(
                strategy="active_statevector", seed=seed
            )
            if sampler._reference_sample()[:2].any():
                break
    # NOTE: the baseline needs this sampler's reference bits, so it only stops sharing.
    rate, expected = _accepted(
        set_sharing(
            circuit.compile_detector_sampler(strategy="active_statevector", seed=seed),
            False,
        ),
        shots,
        mask,
        reference=reference,
    )
    sampler = circuit.compile_detector_sampler(strategy="active_statevector", seed=seed)
    shared_rate, got = _accepted(sampler, shots, mask, reference=reference)
    assert any(stats["dead"] > 0 for stats in _sharing_stats(sampler))
    sigma = np.sqrt(rate * (1 - rate) * 2 / shots)
    assert abs(shared_rate - rate) <= 5 * sigma + 3 / shots
    assert_counts_match(got, expected)


@pytest.mark.parametrize("name", sorted(CIRCUITS))
def test_shared_detector_sampling_matches_stabilizer_rank(name):
    circuit = Circuit(CIRCUITS[name])
    shots = 20_000
    expected = circuit.compile_detector_sampler(strategy="cat5", seed=1).sample(
        shots, batch_size=5_000, append_observables=True
    )
    sampler = circuit.compile_detector_sampler(strategy="active_statevector", seed=2)
    got = sampler.sample(shots, batch_size=5_000, append_observables=True)
    assert_counts_match(got, expected)


@pytest.mark.parametrize("name", sorted(CIRCUITS))
def test_shared_measurement_sampling_matches_stabilizer_rank(name):
    circuit = Circuit(CIRCUITS[name])
    shots = 20_000
    expected = circuit.compile_sampler(strategy="cat5", seed=1).sample(
        shots, batch_size=5_000
    )
    sampler = circuit.compile_sampler(strategy="active_statevector", seed=2)
    assert_counts_match(sampler.sample(shots, batch_size=5_000), expected)


@pytest.mark.parametrize("name", sorted(CIRCUITS))
def test_pruned_postselection_keeps_the_accepted_distribution(name):
    circuit = Circuit(CIRCUITS[name])
    if circuit.num_detectors == 0:
        pytest.skip("no detectors to postselect")
    shots = 20_000
    mask = np.ones(circuit.num_detectors, dtype=bool)
    rate, expected = _accepted(
        circuit.compile_detector_sampler(strategy="cat5", seed=1), shots, mask
    )
    shared_rate, got = _accepted(
        circuit.compile_detector_sampler(strategy="active_statevector", seed=2),
        shots,
        mask,
    )
    sigma = np.sqrt(rate * (1 - rate) * 2 / shots)
    assert abs(shared_rate - rate) <= 5 * sigma + 3 / shots
    if len(got) and len(expected):
        assert_counts_match(got, expected)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_shared_sampling_of_random_noisy_circuits(seed):
    stim_circuit = gen_stim_circuit(3, 60, p_t=3, p_x_error=0.5, p_r_z=0.5, seed=seed)
    circuit = Circuit.from_stim_program(stim_circuit)
    shots = 4_096
    expected = circuit.compile_sampler(strategy="cat5", seed=seed).sample(
        shots, batch_size=shots
    )
    sampler = circuit.compile_sampler(strategy="active_statevector", seed=seed + 10)
    assert_counts_match(sampler.sample(shots, batch_size=shots), expected)


# NOTE: two identical, disconnected components, each with two measurements.
TWO_COMPONENTS = """
H 0
T 0
H 0
M 0
H 0
T 0
H 0
M 0
H 1
T 1
H 1
M 1
H 1
T 1
H 1
M 1
"""


@pytest.mark.parametrize("sharing", [False, True])
def test_components_draw_independent_random_numbers(sharing):
    batch, batches = 64, 1_500
    sampler = set_sharing(
        Circuit(TWO_COMPONENTS).compile_sampler(strategy="active_statevector", seed=3),
        sharing,
    )
    assert len(sampler._program.components) == 2
    m = sampler.sample(batch * batches, batch_size=batch).astype(int)
    first, second = m[:, :2], m[:, 2:]
    shots = len(m)
    for i in range(2):
        for j in range(2):
            correlation = np.corrcoef(first[:, i], second[:, j])[0, 1]
            assert abs(correlation) < 5 / np.sqrt(shots)
    # NOTE: shots in one chunk must not share draws across components either.
    per_batch = m.reshape(batches, batch, 4).sum(axis=1)
    correlation = np.corrcoef(per_batch[:, :2].sum(1), per_batch[:, 2:].sum(1))[0, 1]
    assert abs(correlation) < 5 / np.sqrt(batches)


def test_trajectory_sharing_is_on_by_default():
    circuit = Circuit(CIRCUITS["t_ghz"])
    assert shot_sampler(circuit.compile_detector_sampler())._share
    assert shot_sampler(circuit.compile_sampler())._share


# NOTE: numba's most threads, which it sets as a config attribute at import.
_LIMIT = numba_config.NUMBA_NUM_THREADS  # pyright: ignore[reportAttributeAccessIssue]


@pytest.fixture
def threads():
    """Set numba's thread count for the test, then restore it.

    A count above numba's limit (``NUMBA_NUM_THREADS``) skips the test.
    """
    original = numba.get_num_threads()

    def set_threads(count: int) -> None:
        if count > _LIMIT:
            pytest.skip(f"needs {count} numba threads")
        numba.set_num_threads(count)

    yield set_threads
    numba.set_num_threads(original)


@pytest.mark.parametrize("postselect", [False, True])
@pytest.mark.parametrize("reference", [False, True])
@pytest.mark.parametrize("text", [GHZ_WITH_DIRECT_DETECTOR, *SHARING_CIRCUITS.values()])
def test_samples_depend_on_neither_threads_nor_batches_nor_sharing(
    text, postselect, reference, threads
):
    circuit = Circuit(text)
    mask = np.ones(circuit.num_detectors, dtype=bool) if postselect else None

    def sample(count, batch_size, sharing):
        threads(count)
        sampler = set_sharing(
            circuit.compile_detector_sampler(strategy="active_statevector", seed=3),
            sharing,
        )
        return [
            sampler.sample(
                10_003,
                batch_size=batch_size,
                append_observables=True,
                postselection_mask=mask,
                use_detector_reference_sample=reference,
            )
            for _ in range(2)
        ]

    expected = sample(1, None, True)
    first, second = expected
    assert not np.array_equal(first, second)
    for count, batch_size, sharing in [
        (2, None, True),
        (4, 300, False),
        (3, 9_000, True),
    ]:
        for got, want in zip(sample(count, batch_size, sharing), expected, strict=True):
            np.testing.assert_array_equal(got, want)


def test_measurement_samples_depend_on_neither_threads_nor_batches(threads):
    circuit = Circuit(CIRCUITS["midcircuit_feedforward"])

    def sample(count, batch_size):
        threads(count)
        sampler = circuit.compile_sampler(strategy="active_statevector", seed=4)
        return sampler.sample(9_001, batch_size=batch_size)

    np.testing.assert_array_equal(sample(4, 250), sample(1, None))


@pytest.mark.parametrize("postselect", [False, True])
@pytest.mark.parametrize("name", ["t_ghz", "midcircuit_feedforward", "rotations"])
def test_parallel_amplitude_loops_give_the_serial_samples(
    name, postselect, threads, monkeypatch
):
    circuit = Circuit(CIRCUITS[name])
    mask = np.ones(circuit.num_detectors, dtype=bool) if postselect else None

    def sample(count):
        threads(count)
        sampler = circuit.compile_detector_sampler(seed=5)
        return sampler.sample(200, append_observables=True, postselection_mask=mask)

    serial = sample(1)
    # NOTE: a call of one chunk on several threads runs alone, on the kernels'
    # parallel compilation, whose amplitude loops run in parallel chunks once
    # their work reaches PARALLEL_WORK.
    monkeypatch.setattr(kernels, "PARALLEL_WORK", 1)
    monkeypatch.setattr(shots_module, "PARALLEL_WORK", 1)
    monkeypatch.setattr(
        shots_module.ShotSampler, "_schedule", lambda self, shots, *_: (shots, 1)
    )
    np.testing.assert_array_equal(sample(4), serial)


@pytest.mark.parametrize(
    ("count", "shots", "batch_size", "expected"),
    [
        # NOTE: chunks of a noise block or more hold whole blocks.
        (4, 40_000, None, [12_288] * 3 + [3_136]),
        (1, 70_000, None, [65_536, 4_464]),
        # NOTE: 1_000 / 4 is below MIN_CHUNK_SHOTS, so chunks round up to 256.
        (4, 1_000, None, [256, 256, 256, 232]),
        (2, 20_000, 9_000, [8_192, 8_192, 3_616]),
        (2, 5_000, 100, [100] * 50),
    ],
)
def test_calls_split_into_a_chunk_per_thread(
    count, shots, batch_size, expected, threads, monkeypatch
):
    threads(count)
    sampler = Circuit(GHZ_WITH_DIRECT_DETECTOR).compile_detector_sampler(seed=7)
    rows = []
    finish = shot_sampler(sampler)._run_chunk

    def spy(chunk, *args):
        rows.append(len(chunk))
        return finish(chunk, *args)

    monkeypatch.setattr(shot_sampler(sampler), "_run_chunk", spy)
    assert sampler.sample(shots, batch_size=batch_size).shape[0] == shots
    assert sorted(rows, reverse=True) == expected


def test_masks_of_component_detectors_alone_prune_lanes():
    sampler = Circuit(GHZ_WITH_DIRECT_DETECTOR).compile_detector_sampler(
        strategy="active_statevector", seed=1
    )
    sampler.sample(20_000, postselection_mask=np.array([True, True, False]))
    assert any(stats["dead"] > 0 for stats in _sharing_stats(sampler))


@pytest.mark.parametrize("sharing", [False, True])
def test_reference_bits_flip_the_observables_of_kept_shots(sharing, monkeypatch):
    circuit = Circuit(GHZ_WITH_DIRECT_DETECTOR)
    mask = np.ones(circuit.num_detectors, dtype=bool)

    def sample(reference):
        sampler = set_sharing(
            circuit.compile_detector_sampler(strategy="active_statevector", seed=4),
            sharing,
        )
        monkeypatch.setattr(sampler, "_reference_sample", lambda: reference)
        return sampler.sample(
            20_000,
            postselection_mask=mask,
            separate_observables=True,
            use_observable_reference_sample=True,
        )

    detectors, raw = sample(np.zeros(4, dtype=bool))
    _, flipped = sample(np.array([False, False, False, True]))
    assert 0 < len(detectors) < 20_000
    assert not detectors.any()
    np.testing.assert_array_equal(flipped, ~raw)
