import itertools
from dataclasses import replace
from test.helpers.statevector import (
    CIRCUITS,
    SHARING_CIRCUITS,
    assert_matches_distribution,
    component_lane_program,
    component_program,
    f_patterns,
    output_indices,
    plan_distribution,
    quantum_components,
    reference_measure,
    reference_rotate,
    sample_lanes,
)

import numba
import numpy as np
import pytest
import stim

import tsim.statevector.shared as shared
from tsim.statevector.plan import Rotate
from tsim.statevector.program import MEASURE, MEASURE_DIAG, lower, plan_component

NAMES = [
    "t_ghz",
    "midcircuit_feedforward",
    "two_components",
    "clifford_component",
    "classical_wiring",
    "rotations",
    "injection_check",
    "t_interference",
    *SHARING_CIRCUITS,
]


def _compiled(name):
    yield from _compiled_text({**CIRCUITS, **SHARING_CIRCUITS}[name])


def _compiled_text(text):
    components, layout = quantum_components(text, sample_detectors=True)
    for component in components:
        indices = output_indices(component)
        planned, component_layout = plan_component(component, indices, layout)
        yield planned, component_layout, lower(planned, component_layout)


def _f_params(component_layout, patterns, shots_each):
    num_columns = max(component_layout.f_selection, default=-1) + 1
    f_params = np.zeros((shots_each * len(patterns), num_columns), dtype=np.uint8)
    for i, f in enumerate(patterns):
        if component_layout.f_selection:
            rows = slice(i * shots_each, (i + 1) * shots_each)
            f_params[rows, list(component_layout.f_selection)] = f
    return f_params


def _postselected_distribution(distribution, postselected, flipped=None):
    """Merge every outcome that fails postselection into one ``discarded`` key."""
    flipped = np.zeros(len(postselected), bool) if flipped is None else flipped
    merged = {}
    for key, p in distribution.items():
        failed = np.asarray(key, dtype=bool) ^ flipped
        if np.any(failed & postselected):
            key = ("discarded",)
        merged[key] = merged.get(key, 0.0) + p
    return merged


def _assert_counts(rows, discarded, expected):
    counts = {}
    for row, dropped in zip(rows.astype(int).tolist(), discarded.tolist(), strict=True):
        key = ("discarded",) if dropped else tuple(row)
        counts[key] = counts.get(key, 0) + 1
    shots = len(rows)
    for key in set(counts) | set(expected):
        p = expected.get(key, 0.0)
        sigma = np.sqrt(shots * p * (1 - p))
        assert abs(counts.get(key, 0) - shots * p) <= 5 * sigma + 3, (
            key,
            counts.get(key, 0),
            shots * p,
        )


@pytest.mark.parametrize("share", [True, False])
@pytest.mark.parametrize("name", NAMES)
def test_sampling_matches_the_plan_distribution(name, share):
    shots = 20_000
    for planned, component_layout, compiled in _compiled(name):
        for f in f_patterns(planned.num_f, limit=2):
            f_params = _f_params(component_layout, [f], shots)
            samples, deviation, _ = sample_lanes(compiled, f_params, 7, share)
            assert deviation < 1e-4
            distribution = plan_distribution(planned, f)
            assert_matches_distribution(samples, distribution)
            # NOTE: an outcome of probability 0 is never drawn, not even rarely.
            seen = {tuple(row) for row in samples.astype(int).tolist()}
            assert all(distribution.get(key, 0.0) > 1e-12 for key in seen)


@pytest.mark.parametrize("name", NAMES)
def test_mixed_noise_patterns_share_one_batch(name):
    shots_each = 8_000
    for planned, component_layout, compiled in _compiled(name):
        patterns = f_patterns(planned.num_f, limit=3)
        f_params = _f_params(component_layout, patterns, shots_each)
        permutation = np.random.default_rng(1).permutation(len(f_params))
        samples, _, _ = sample_lanes(compiled, f_params[permutation], 3)
        samples = samples[np.argsort(permutation)]
        for i, f in enumerate(patterns):
            rows = samples[i * shots_each : (i + 1) * shots_each]
            assert_matches_distribution(rows, plan_distribution(planned, f))


@pytest.mark.parametrize("share", [True, False])
@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("name", NAMES)
def test_pruning_discards_exactly_the_postselected_failures(name, flip, share):
    shots_each = 8_000
    for planned, component_layout, compiled in _compiled(name):
        postselected = np.ones(compiled.num_outputs, dtype=bool)
        postselected[-1] = False
        flipped = np.zeros(compiled.num_outputs, dtype=bool)
        flipped[0] = flip
        patterns = f_patterns(planned.num_f, limit=3)
        f_params = _f_params(component_layout, patterns, shots_each)
        samples, _, stats = sample_lanes(
            compiled, f_params, 5, share, postselected, flipped
        )
        for i, f in enumerate(patterns):
            rows = samples[i * shots_each : (i + 1) * shots_each]
            discarded = ~stats["alive"][i * shots_each : (i + 1) * shots_each]
            expected = _postselected_distribution(
                plan_distribution(planned, f), postselected, flipped
            )
            _assert_counts(rows ^ flipped, discarded, expected)


@pytest.mark.parametrize("share", [True, False])
@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("name", NAMES)
def test_pruning_keeps_exactly_the_shots_an_unpruned_run_accepts(name, flip, share):
    for planned, component_layout, compiled in _compiled(name):
        postselected = np.ones(compiled.num_outputs, dtype=bool)
        postselected[-1] = False
        # NOTE: a coin that only postselected outputs read is drawn as a lone
        # coin under postselection and packed without it, as the GPU tapes draw.
        lone = component_program(compiled, postselected)[1].lone_slot
        if len(lone) != len(component_program(compiled)[1].lone_slot):
            continue
        flipped = np.full(compiled.num_outputs, flip)
        f_params = _f_params(component_layout, f_patterns(planned.num_f, 3), 4_000)
        pruned, _, stats = sample_lanes(
            compiled, f_params, 9, share, postselected, flipped
        )
        unpruned, _, _ = sample_lanes(compiled, f_params, 9, share, None, flipped)
        accepted = ~(unpruned & postselected).any(axis=1)
        np.testing.assert_array_equal(stats["alive"], accepted)
        np.testing.assert_array_equal(pruned[accepted], unpruned[accepted])


@pytest.mark.parametrize("name", ["t_ghz", "midcircuit_feedforward", "injection_check"])
def test_a_seed_gives_its_samples_whatever_shares_its_lanes(name):
    for planned, component_layout, compiled in _compiled(name):
        postselected = np.zeros(compiled.num_outputs, dtype=bool)
        postselected[0] = True
        f_params = _f_params(component_layout, f_patterns(planned.num_f, 3), 3_000)
        first, _, _ = sample_lanes(compiled, f_params, 13, True, postselected)
        unshared, _, _ = sample_lanes(compiled, f_params, 13, False, postselected)
        np.testing.assert_array_equal(first, unshared)
        # NOTE: a shot's draws depend on its index, so it samples alike in any chunk.
        cut = 1_234
        head, _, _ = sample_lanes(compiled, f_params[:cut], 13, True, postselected)
        tail, _, _ = sample_lanes(
            compiled, f_params[cut:], 13, True, postselected, first_shot=cut
        )
        np.testing.assert_array_equal(np.vstack([head, tail]), first)
        other, _, _ = sample_lanes(compiled, f_params, 14, True, postselected)
        assert not np.array_equal(first, other)


def _paths(compiled):
    """Return the paths of ``run_lanes`` that a component takes, all postselected."""
    _, free = component_program(compiled)
    _, masked = component_program(compiled, np.ones(compiled.num_outputs, bool))
    found = set()
    sparse = ~masked.dense
    if masked.dense.any():
        found.add("coordinate of coins")
    if (masked.dense[1:] & masked.dense[:-1]).any():
        found.add("consecutive coordinates of coins")
    if sparse.any():
        found.add("coordinate of key bits")
    if (np.diff(masked.coord_col_start)[sparse] > 1).any():
        found.add("coordinate of several key bits")
    tested = np.diff(masked.tests) > 0
    if (tested & masked.dense_test).any():
        found.add("test of coins")
    if (tested & ~masked.dense_test).any():
        found.add("test of f-parts and outcomes")
    if tested[0]:
        found.add("test before the first action")
    if len(masked.lone_slot) > len(free.lone_slot):
        found.add("coin read by postselected outputs alone")
    if free.packed_words:
        found.add("packed coin")
    if compiled.tape.output_const.any():
        found.add("output constant")
    return found


def test_the_test_circuits_take_every_path_of_the_executor():
    found = set().union(
        *(_paths(compiled) for name in NAMES for _, _, compiled in _compiled(name))
    )
    assert found == {
        "coordinate of coins",
        "consecutive coordinates of coins",
        "coordinate of key bits",
        "coordinate of several key bits",
        "test of coins",
        "test of f-parts and outcomes",
        "test before the first action",
        "coin read by postselected outputs alone",
        "packed coin",
        "output constant",
    }


@pytest.mark.parametrize("share", [True, False])
def test_a_dying_lane_keeps_the_shots_that_their_f_part_saves(share):
    ((planned, component_layout, compiled),) = _compiled("rescue")
    postselected = np.ones(1, dtype=bool)
    assert _paths(compiled) >= {"test of f-parts and outcomes"}
    shots_each = 10_000
    f_params = _f_params(component_layout, [(0,), (1,)], shots_each)
    samples, _, stats = sample_lanes(compiled, f_params, 2, share, postselected)
    for i, f in enumerate([(0,), (1,)]):
        rows = slice(i * shots_each, (i + 1) * shots_each)
        expected = _postselected_distribution(
            plan_distribution(planned, f), postselected
        )
        _assert_counts(samples[rows], ~stats["alive"][rows], expected)
    # NOTE: a shot with the error survives where it drew outcome 1, which its
    # lane's part of the output reads: the lane dies and rescues it.
    assert stats["alive"][shots_each:].any()


@pytest.mark.skipif(numba.get_num_threads() == 1, reason="needs numba threads")
@pytest.mark.parametrize("postselect", [False, True])
def test_the_parallel_compilation_gives_the_serial_samples(postselect):
    for name in NAMES:
        for planned, component_layout, compiled in _compiled(name):
            postselected = np.full(compiled.num_outputs, postselect)
            f_params = _f_params(component_layout, f_patterns(planned.num_f, 3), 500)
            serial, deviation, stats = sample_lanes(
                compiled, f_params, 4, postselected=postselected, work=0
            )
            # NOTE: work from PARALLEL_WORK on picks the parallel compilation,
            # whose amplitude loops then run in parallel chunks.
            parallel, other, more = sample_lanes(
                compiled,
                f_params,
                4,
                postselected=postselected,
                work=1 << 62,
                parallel_work=1,
            )
            np.testing.assert_array_equal(parallel, serial)
            np.testing.assert_array_equal(more["alive"], stats["alive"])
            assert other == deviation


@pytest.mark.parametrize("name", NAMES)
def test_samples_do_not_depend_on_what_the_scratch_held(name):
    for planned, component_layout, compiled in _compiled(name):
        postselected = np.ones(compiled.num_outputs, dtype=bool)
        f_params = _f_params(component_layout, f_patterns(planned.num_f, 3), 500)
        first, _, stats = sample_lanes(
            compiled, f_params, 6, postselected=postselected, scratch_seed=1
        )
        second, _, more = sample_lanes(
            compiled, f_params, 6, postselected=postselected, scratch_seed=2
        )
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(stats["alive"], more["alive"])


def _in_ranges(kernel, amps, units, rng, *args):
    """Call ``kernel(amps, lo, hi, *args)`` on ``0 … units-1`` in a few ranges."""
    cuts = np.sort(rng.integers(0, units + 1, size=int(rng.integers(0, 4))))
    for lo, hi in itertools.pairwise([0, *cuts.tolist(), units]):
        kernel(amps, lo, hi, *args)


@pytest.mark.parametrize("width", [1, 2, 3, 6])
def test_kernels_match_the_reference_rotations_and_measurements(width):
    rng = np.random.default_rng(width)
    span, lanes = 1 << width, 3
    for _ in range(60):
        x, z = int(rng.integers(0, span)), int(rng.integers(0, span))
        x_mask, z_mask = np.int64(x), np.int64(z)
        angle = float(rng.uniform(-np.pi, np.pi))
        # NOTE: the last lane is past the ranges, so the kernels leave it alone.
        shape = (lanes + 1, span)
        amps = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        amps /= np.linalg.norm(amps, axis=1, keepdims=True)
        flip = rng.integers(0, 2, lanes)
        i_power = shared._I_POWERS[(x & z).bit_count() & 3]
        cos, sin = np.cos(angle), np.sin(angle)
        factor = np.array([cos - 1j * sin, cos + 1j * sin])
        rotated = amps.copy()
        units = lanes * (span if x == 0 else span >> 1)
        _in_ranges(
            shared._rotate_range,
            rotated,
            units,
            rng,
            span,
            flip,
            x == 0,
            x_mask,
            z_mask,
            cos,
            factor,
            -1j * sin * i_power,
        )
        for lane in range(lanes):
            expected = reference_rotate(amps[lane], x, z, angle, bool(flip[lane]))
            np.testing.assert_allclose(rotated[lane], expected, atol=1e-12)
        np.testing.assert_array_equal(rotated[lanes], amps[lanes])

        measured = x or z
        if not measured:
            continue
        pivot = int(rng.choice([b for b in range(width) if (measured >> b) & 1]))
        w0, w1 = np.zeros(lanes), np.zeros(lanes)
        _in_ranges(
            shared._weights_range,
            amps,
            lanes,
            rng,
            span,
            x_mask,
            z_mask,
            i_power,
            w0,
            w1,
        )
        outcome = rng.integers(0, 2, lanes).astype(np.bool_)
        projected = amps.copy()
        _in_ranges(
            shared._project_range,
            projected,
            lanes,
            rng,
            span,
            x_mask,
            z_mask,
            pivot,
            i_power,
            outcome,
            np.where(outcome, w1, w0),
        )
        for lane in range(lanes):
            state, p = reference_measure(amps[lane], x, z, pivot, int(outcome[lane]))
            assert abs((w1 if outcome[lane] else w0)[lane] - p) < 1e-12
            if p > 1e-9:
                np.testing.assert_allclose(projected[lane], state, atol=1e-9)
        np.testing.assert_array_equal(projected[lanes], amps[lanes])


@pytest.mark.parametrize(
    "p", [1e-18, 2**-60, 1e-12, 1e-7, 0.25, 0.5, 1 - 1e-9, 1 - 2**-53]
)
def test_thresholds_resolve_probabilities_to_2_to_the_minus_64(p):
    threshold = int(shared._threshold(p))
    assert 0 <= threshold < 2**64
    # NOTE: a uniform 64-bit draw is below the threshold with chance threshold / 2^64.
    assert abs(threshold / 2**64 - p) <= 2**-64 + p * 2**-52
    if p >= 2**-64:
        assert threshold > 0


@pytest.mark.parametrize("rare", [0, 1])
def test_a_rare_outcome_keeps_its_chance_either_way(rare):
    # NOTE: w1 / (w0 + w1) rounds to 1 here, but outcome 0 still has 265 draws.
    small = 1.4381067500455907e-17
    weights = (small, 1.0) if rare == 0 else (1.0, small)
    certain, threshold = shared._cut(*weights)
    assert certain == -1
    rare_draws = int(threshold) if rare else 2**64 - int(threshold)
    assert rare_draws == int(small * 2**64)
    # NOTE: a draw below the threshold is outcome 1; the rare draws sit at one end.
    lowest, highest = np.uint64(0), np.uint64(2**64 - 1)
    rare_draw, common_draw = (lowest, highest) if rare else (highest, lowest)
    assert int(rare_draw < threshold) == rare
    assert int(common_draw < threshold) == 1 - rare
    assert shared._cut(*(w if w == 1.0 else 0.0 for w in weights)) == (1 - rare, 0)
    assert shared._cut(0.0, 0.0) == (0, 0)


def _coherent_surface_code(distance, rounds, angle=0.02):
    """Return a surface-code memory with an R_Z over-rotation after every CX layer."""
    base = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=1e-3,
    )
    lines = []
    for line in str(base.flattened()).splitlines():
        lines.append(line)
        if line.startswith("CX "):
            qubits = sorted({int(t) for t in line.split()[1:]})
            lines.append(f"R_Z({angle}) " + " ".join(map(str, qubits)))
    return "\n".join(lines)


@pytest.fixture(scope="module")
def coherent():
    """A component whose extent drops and later rises again."""
    ((planned, component_layout, compiled),) = _compiled_text(
        _coherent_surface_code(5, 3)
    )
    extent = np.asarray(compiled.tape.extent)
    first_drop = np.flatnonzero(np.diff(extent) < 0)[0]
    assert np.any(np.diff(extent[first_drop:]) > 0)
    return planned, component_layout, compiled


def test_extents_and_reused_slots_do_not_change_the_samples(coherent, monkeypatch):
    planned, component_layout, compiled = coherent
    postselected = np.ones(compiled.num_outputs, dtype=bool)
    extent = compiled.tape.extent

    def with_extent(values):
        return replace(compiled, tape=compiled.tape._replace(extent=values))

    full = with_extent(np.full_like(extent, compiled.width))
    # NOTE: an extent is an upper bound, so raising every fifth one keeps the
    # samples and makes the extent drop and rise around splits and prunes.
    every_fifth = np.arange(len(extent)) % 5 == 0
    raised = with_extent(np.where(every_fifth, compiled.width, extent))
    f_params = _f_params(component_layout, f_patterns(planned.num_f, 7), 300)
    reference, deviation, _ = sample_lanes(
        full, f_params, 17, postselected=postselected
    )
    # NOTE: NaN fills every amplitude the executor must not read.
    monkeypatch.setattr(shared, "_POISON", True)
    for component in (compiled, raised):
        samples, other, stats = sample_lanes(
            component, f_params, 17, postselected=postselected
        )
        np.testing.assert_array_equal(samples, reference)
        assert other == deviation
        assert stats["dead"] > 0


@pytest.mark.parametrize("postselect", [False, True])
def test_lanes_split_only_for_the_coordinates_and_outcomes_of_their_shots(postselect):
    for name in NAMES:
        for planned, component_layout, compiled in _compiled(name):
            postselected = np.full(compiled.num_outputs, postselect)
            patterns = f_patterns(planned.num_f)
            f_params = _f_params(component_layout, patterns, 500)
            _, _, stats = sample_lanes(
                compiled, f_params, 3, postselected=postselected, bucket_cost=0
            )
            program = component_program(compiled, postselected)[1]
            bits = len(program.dense) + int((program.branch >= 0).sum())
            assert stats["groups"] == 1
            # NOTE: a pruning copies a dying lane for the shots it rescues, and
            # then drops the lane.
            assert stats["peak lanes"] <= min(len(f_params), 2 ** (bits + postselect))
            _, _, alone = sample_lanes(
                compiled, f_params, 3, share=False, postselected=postselected
            )
            # NOTE: a lane of one shot never splits.
            assert alone["groups"] == alone["peak lanes"] == len(f_params)


@pytest.mark.parametrize("postselect", [False, True])
def test_shots_grouped_by_key_give_the_samples_of_buckets(postselect):
    # NOTE: a bucket cost of 0 never groups, a negative one always does, and
    # small ones stop some groupings that find too many keys.
    grouped = stopped = False
    for name in NAMES:
        for planned, component_layout, compiled in _compiled(name):
            postselected = np.full(compiled.num_outputs, postselect)
            f_params = _f_params(component_layout, f_patterns(planned.num_f, 5), 300)
            samples, _, stats = sample_lanes(
                compiled, f_params, 4, postselected=postselected, bucket_cost=0
            )
            for cost in (1, 4, -1):
                other, _, more = sample_lanes(
                    compiled, f_params, 4, postselected=postselected, bucket_cost=cost
                )
                np.testing.assert_array_equal(other, samples)
                np.testing.assert_array_equal(more["alive"], stats["alive"])
                grouped |= cost < 0 and more["groups"] > 1
                stopped |= cost > 0 and more["groups"] == 1
    assert grouped and stopped


@pytest.mark.parametrize("compiled", [False, True])
def test_shots_group_by_key_into_one_lane_per_key(compiled):
    group = shared._group_keys if compiled else vars(shared._group_keys)["py_func"]
    rng = np.random.default_rng(5)
    keys = rng.integers(0, 2**63, (40, 2), dtype=np.uint64)
    shots = 1000
    which = rng.integers(0, len(keys), shots)
    # NOTE: the key sits after a word of something else, and a dead shot is
    # left out.
    words = np.hstack(
        [rng.integers(0, 2**63, (shots, 1), dtype=np.uint64), keys[which]]
    )
    live = np.flatnonzero(np.arange(shots) != 7)
    n = len(live)
    symbols = np.zeros((shots, 3), dtype=np.uint64)
    code = np.full(shots, -1, dtype=np.int64)
    count = np.zeros(shots, dtype=np.int64)
    lanes = group(words, live, n, 1, 2, symbols, 1, code, count, n)
    assert lanes == len(np.unique(which[live]))
    np.testing.assert_array_equal(symbols[code[live], 1:], words[live, 1:])
    assert code[7] == -1
    np.testing.assert_array_equal(count[:lanes], np.bincount(code[live]))
    # NOTE: past ``most`` lanes it gives up.
    assert group(words, live, n, 1, 2, symbols, 1, code, count, lanes - 1) == -1


def test_shots_whose_lanes_all_die_are_still_sampled():
    all_died = False
    for name in NAMES:
        for planned, component_layout, compiled in _compiled(name):
            postselected = np.ones(compiled.num_outputs, dtype=bool)
            f_params = _f_params(component_layout, f_patterns(planned.num_f, 1)[:1], 1)
            for seed in range(40):
                samples, _, stats = sample_lanes(
                    compiled, f_params, seed, postselected=postselected
                )
                assert samples.shape == (1, compiled.num_outputs)
                all_died |= stats["lanes"] == 0
            samples, _, _ = sample_lanes(
                compiled, f_params[:0], 0, postselected=postselected
            )
            assert samples.shape == (0, compiled.num_outputs)
    assert all_died


@pytest.mark.parametrize("name", [*NAMES, "coherent"])
def test_every_action_stays_within_its_extent(name, coherent):
    compiled_components = [coherent] if name == "coherent" else _compiled(name)
    for _, _, compiled in compiled_components:
        tape = compiled.tape
        reach = 1 << np.asarray(tape.extent, dtype=np.int64)
        support = np.asarray(tape.x_mask) | np.asarray(tape.z_mask)
        assert np.all(support < reach)
        measured = np.isin(np.asarray(tape.kind), (MEASURE, MEASURE_DIAG))
        assert np.all((1 << np.asarray(tape.pivot))[measured] < reach[measured])


def _noiseless_rotations(width=6, layers=8):
    """Random U3 pairs and CX gates, then every qubit measured: a long prefix."""
    rng = np.random.default_rng(width)
    lines = []
    for _ in range(layers):
        perm = rng.permutation(width)
        for a, b in zip(perm[::2], perm[1::2], strict=False):
            for q in (a, b):
                t = rng.uniform(-1, 1, 3)
                lines.append(f"U3({t[0]},{t[1]},{t[2]}) {q}")
            lines.append(f"CX {a} {b}")
    lines.append("M " + " ".join(map(str, range(width))))
    lines += [f"DETECTOR rec[{i - width}]" for i in range(width)]
    return "\n".join(lines)


@pytest.mark.parametrize("name", [*NAMES, "long_prefix"])
def test_the_common_prefix_runs_the_leading_shared_rotations(name):
    text = (
        _noiseless_rotations()
        if name == "long_prefix"
        else {**CIRCUITS, **SHARING_CIRCUITS}[name]
    )
    starts = []
    for planned, _, compiled in _compiled_text(text):
        _, program = component_lane_program(compiled)
        assert len(program.kind) == len(planned.actions)
        start, amps = shared.common_prefix(program)
        starts.append(start)
        psi = np.zeros(1 << program.width, dtype=complex)
        psi[0] = 1
        for a in range(start):
            action = planned.actions[a]
            if not isinstance(action, Rotate):
                assert not program.splits[a]
                continue
            assert not program.sign_row[a].any()
            psi = reference_rotate(
                psi, action.x, action.z, action.angle, bool(program.sign_const[a])
            )
        np.testing.assert_allclose(amps, psi, atol=1e-12)
        # NOTE: the prefix ends at the first action that depends on the shot.
        if start < len(program.kind):
            assert program.splits[start] or program.sign_row[start].any()
    if name == "long_prefix":
        assert max(starts) >= 20


def test_lanes_start_in_held_amplitudes_that_fit():
    lanes_in, grown = vars(shared._lanes_in)["py_func"], vars(shared._grown)["py_func"]
    held = np.full((4, 8), np.nan, dtype=np.complex128)
    assert lanes_in(held, 4, 3) is held
    for rows, width in ((5, 3), (2, 2)):
        assert lanes_in(held, rows, width).shape == (rows, 1 << width)
    more = grown(np.arange(6, dtype=np.complex128).reshape(2, 3), 5, 1)
    assert more.shape == (5, 3)
    np.testing.assert_array_equal(more[0], [0, 1, 2])


def _python_kernels(monkeypatch):
    """Run ``run_lanes`` and the kernels it calls as Python, which coverage sees."""
    python = vars(shared.run_lanes)["py_func"]
    monkeypatch.setattr(shared, "run_lanes", lambda work, *args: python(*args))
    for name, value in list(vars(shared).items()):
        if hasattr(value, "py_func"):
            monkeypatch.setattr(shared, name, value.py_func)
    monkeypatch.setattr(shared, "_popcount", lambda v: np.uint64(int(v).bit_count()))
    monkeypatch.setattr(
        shared,
        "_trailing_zeros",
        lambda v: np.uint64((int(v) & -int(v)).bit_length() - 1),
    )


@pytest.mark.parametrize("postselect", [False, True])
@pytest.mark.parametrize(("share", "bucket_cost"), [(True, 0), (True, -1), (False, 0)])
def test_the_executor_runs_alike_as_python(share, bucket_cost, postselect, monkeypatch):
    # NOTE: chunks of many shots, of one (whose lanes may all be certain or
    # their buckets empty) and of none.
    cases = []
    for name in NAMES:
        for planned, component_layout, compiled in _compiled(name):
            postselected = np.full(compiled.num_outputs, postselect)
            f_params = _f_params(component_layout, f_patterns(planned.num_f, 4), 40)
            for rows in (f_params, f_params[:1], f_params[-1:], f_params[:0]):
                cases.append((compiled, rows, postselected))
    seeds = range(3)
    expected = [
        sample_lanes(c, f, seed, share, p, parallel_work=1, bucket_cost=bucket_cost)
        for c, f, p in cases
        for seed in seeds
    ]
    _python_kernels(monkeypatch)
    # NOTE: parallel chunks for the amplitude loops, and NaN in every amplitude
    # the executor must not read; the uint64 scalars wrap as they do in numba.
    monkeypatch.setattr(shared, "_POISON", True)
    with np.errstate(over="ignore", invalid="ignore"):
        got = [
            sample_lanes(c, f, seed, share, p, parallel_work=1, bucket_cost=bucket_cost)
            for c, f, p in cases
            for seed in seeds
        ]
    for (samples, deviation, stats), (other, other_deviation, more) in zip(
        expected, got, strict=True
    ):
        np.testing.assert_array_equal(other, samples)
        np.testing.assert_array_equal(more.pop("alive"), stats.pop("alive"))
        assert other_deviation == deviation
        assert more == stats
