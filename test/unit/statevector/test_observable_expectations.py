import math
import pickle
from typing import Any, cast

import numpy as np
import pytest

import tsim.sampler as sampler_module
import tsim.statevector.gpu.tape as gpu_tape
import tsim.statevector.program as sv_program
import tsim.statevector.schedule as sv_schedule
import tsim.statevector.shared as sv_shared
import tsim.statevector.shots as shots_module
from test.helpers.statevector import CIRCUITS, shot_sampler
from tsim.circuit import Circuit
from tsim.core.graph import prepare_graph
from tsim.noise.channels import _BLOCK_SHOTS, ChannelSampler
from tsim.statevector.metal.sampler import MetalShotSampler
from tsim.statevector.pbc import MEASUREMENT, ROTATION, ComponentLayout, PauliOps
from tsim.statevector.plan import (
    AffineRow,
    MeasureActive,
    MeasureDormant,
    Plan,
    Rotate,
    plan,
)
from tsim.statevector.schedule import schedule

INV_SQRT2 = 1.0 / math.sqrt(2.0)

EIGENSTATE_SPARSE_CIRCUIT = """
R 0 1 2 3
X 1
H 2 3
Z 3
M 0 1
MPP X2 X3
DETECTOR rec[-4]
OBSERVABLE_INCLUDE(0) rec[-4]
OBSERVABLE_INCLUDE(1) rec[-3]
OBSERVABLE_INCLUDE(2) rec[-2]
OBSERVABLE_INCLUDE(3) rec[-1]
OBSERVABLE_INCLUDE(5)
"""

FAIR_COIN_CIRCUIT = """
R 0 1 2
H 0 1 2
M 0 1 2
DETECTOR rec[-3]
DETECTOR rec[-2] rec[-1]
OBSERVABLE_INCLUDE(0) rec[-3]
OBSERVABLE_INCLUDE(1) rec[-2]
OBSERVABLE_INCLUDE(2) rec[-2] rec[-1]
OBSERVABLE_INCLUDE(3) rec[-3] rec[-1]
"""

# NOTE: M 0 (observable) commutes with T 1 and H 1; M 1 (detector), so without
# detector-first scheduling and GF(2) pure-coin elimination M 0 would see 0 or ±1.
BELL_T_DETECTOR_CONDITIONED = """
R 0 1
H 0
CNOT 0 1
T 1
H 0 1
M 0 1
DETECTOR rec[-1]
OBSERVABLE_INCLUDE(0) rec[-2]
"""

REFERENCE_SAMPLE_CIRCUIT = """
R 0 1 2
X 0
X_ERROR(0.2) 0
X 1
H 2
T 2
M 0
M 1
MPP X2
DETECTOR rec[-3]
OBSERVABLE_INCLUDE(0) rec[-2]
OBSERVABLE_INCLUDE(1) rec[-1]
"""

ZERO_SHOTS_REF_CIRCUIT = """
R 0 1
X_ERROR(0.3) 0
M 0
DETECTOR rec[-1]
H 1
T 1
MPP X1
OBSERVABLE_INCLUDE(0) rec[-1]
"""

POSTSELECTED_BELL_T_CIRCUIT = """
R 0 1 2
X_ERROR(0.2) 0
M 0
DETECTOR rec[-1]
H 1
CNOT 1 2
T 2
Z_ERROR(0.15) 1
H 1 2
M 1 2
DETECTOR rec[-1]
OBSERVABLE_INCLUDE(0) rec[-2]
OBSERVABLE_INCLUDE(1) rec[-3]
"""

DIRECT_CONSTANT_CIRCUIT = """
R 0 1 2
X_ERROR(0.25) 0
X_ERROR(0.35) 1
X 2
M 0 1 2
DETECTOR rec[-3]
OBSERVABLE_INCLUDE(0) rec[-3]
OBSERVABLE_INCLUDE(1) rec[-2]
OBSERVABLE_INCLUDE(2) rec[-1]
"""

DIRECT_PURE_NOISE_CIRCUIT = """
R 0 1
X_ERROR(0.3) 0 1
M 0 1
DETECTOR rec[-2]
OBSERVABLE_INCLUDE(0) rec[-2]
OBSERVABLE_INCLUDE(1) rec[-1]
"""

MULTIPART_CIRCUIT = """
R 0 1 2 3
X_ERROR(0.15) 0
M 0
DETECTOR rec[-1]
H 1
T 1
Z_ERROR(0.2) 1
H 1
M 1
DETECTOR rec[-1]
H 2
T 2
X_ERROR(0.25) 2
MPP X2 Y2
OBSERVABLE_INCLUDE(0) rec[-4]
OBSERVABLE_INCLUDE(1) rec[-2]
OBSERVABLE_INCLUDE(2) rec[-1]
X_ERROR(0.3) 3
M 3
OBSERVABLE_INCLUDE(3) rec[-1]
"""


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"observable_expectations": True}, "separate_observables=True"),
        (
            {"observable_expectations": True, "append_observables": True},
            "separate_observables=True",
        ),
        (
            {"observable_expectations": True, "prepend_observables": True},
            "separate_observables=True",
        ),
        (
            {
                "observable_expectations": True,
                "separate_observables": True,
                "append_observables": True,
            },
            "separate_observables=True",
        ),
        (
            {
                "observable_expectations": True,
                "separate_observables": True,
                "bit_packed": True,
            },
            "bit_packed=True",
        ),
    ],
)
def test_invalid_observable_expectations_flags_raise(kwargs, match):
    text = "R 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    sampler = Circuit(text).compile_detector_sampler(seed=0)
    with pytest.raises(ValueError, match=match):
        sampler.sample(4, **kwargs)


def test_observable_expectations_rejects_stabilizer_rank_and_metal(monkeypatch):
    circuit = Circuit("R 0\nH 0\nT 0\nH 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]")
    cat5 = circuit.compile_detector_sampler(strategy="cat5", seed=0)
    with pytest.raises(ValueError, match="strategy='active_statevector'"):
        cat5.sample(4, separate_observables=True, observable_expectations=True)

    monkeypatch.setattr(
        sampler_module.metal,
        "shot_sampler",
        lambda host, *_args, **_kwargs: host,
    )
    metal_sampler = circuit.compile_detector_sampler(device="metal", seed=0)
    with pytest.raises(ValueError, match="device='metal'"):
        metal_sampler.sample(4, separate_observables=True, observable_expectations=True)


def test_deterministic_eigenstates_and_sparse_observables():
    sampler = Circuit(EIGENSTATE_SPARSE_CIRCUIT).compile_detector_sampler(seed=1)
    dets, ev = sampler.sample(
        16, separate_observables=True, observable_expectations=True
    )
    assert dets.dtype == np.bool_
    assert dets.shape == (16, 1)
    assert not dets.any()
    assert ev.dtype == np.float64
    assert ev.shape == (16, 6)
    expected = np.tile(np.array([1.0, -1.0, 1.0, -1.0, 1.0, 1.0]), (16, 1))
    np.testing.assert_array_equal(ev, expected)


@pytest.mark.parametrize(
    ("measure_line", "expected_ev"),
    [
        ("MPP X0", INV_SQRT2),
        ("MPP !X0", -INV_SQRT2),
        ("MPP Y0", INV_SQRT2),
        ("MPP !Y0", -INV_SQRT2),
        ("MPP Z0", 0.0),
        ("M 0", 0.0),
    ],
)
def test_noiseless_t_state_exact_zero_variance_expectations(measure_line, expected_ev):
    circuit = Circuit(f"R 0\nH 0\nT 0\n{measure_line}\nOBSERVABLE_INCLUDE(0) rec[-1]")
    sampler = circuit.compile_detector_sampler(seed=7)
    dets, ev = sampler.sample(
        64, separate_observables=True, observable_expectations=True
    )
    assert dets.shape == (64, 0)
    assert ev.dtype == np.float64
    assert ev.shape == (64, 1)
    np.testing.assert_allclose(ev, expected_ev, rtol=0, atol=1e-12)


def test_fair_coin_vs_detector_shared_coin_expectations():
    sampler = Circuit(FAIR_COIN_CIRCUIT).compile_detector_sampler(seed=11)
    dets, ev = sampler.sample(
        128, separate_observables=True, observable_expectations=True
    )
    assert dets.shape == (128, 2)
    assert ev.shape == (128, 4)
    np.testing.assert_array_equal(ev[:, 0], np.where(dets[:, 0], -1.0, 1.0))
    np.testing.assert_array_equal(ev[:, 1], np.zeros(128))
    np.testing.assert_array_equal(ev[:, 2], np.where(dets[:, 1], -1.0, 1.0))
    np.testing.assert_array_equal(ev[:, 3], np.zeros(128))


def test_detector_first_scheduling_conditions_observable_on_component_detector():
    circuit = Circuit(BELL_T_DETECTOR_CONDITIONED)
    sampler = circuit.compile_detector_sampler(seed=19, device="cpu")
    assert sampler.active_width == 1
    dets, ev = sampler.sample(
        200, separate_observables=True, observable_expectations=True
    )
    assert dets.shape == (200, 1)
    assert ev.shape == (200, 1)
    # Prepare (|00> + e^{i pi/4}|11>)/sqrt(2), measure X1 (det) and X0 (obs):
    # P(obs = det) = cos^2(pi/8), so E[(-1)^obs | det] = (-1)^det / sqrt(2).
    expected = np.where(dets[:, 0], -INV_SQRT2, INV_SQRT2)
    np.testing.assert_allclose(ev[:, 0], expected, rtol=0, atol=1e-12)


def test_measurement_sampler_keeps_sample_detectors_false():
    circuit = Circuit(BELL_T_DETECTOR_CONDITIONED)
    det_graph = prepare_graph(circuit, sample_detectors=True)
    meas_graph = prepare_graph(circuit, sample_detectors=False)
    assert det_graph.sample_detectors is True
    assert meas_graph.sample_detectors is False
    meas_sampler = circuit.compile_sampler(seed=3, device="cpu")
    assert meas_sampler._program.sample_detectors is False
    host = shot_sampler(meas_sampler)
    assert host._observables_from is None
    assert host._num_observables == 0
    assert host.plan(None, expectations=True).expectations == ()
    meas_samples = meas_sampler.sample(500)
    assert meas_samples.shape == (500, 2)
    assert meas_samples.dtype == np.bool_


def test_schedule_holds_observables_and_avoids_ancestor_cycles():
    ops_bell = PauliOps(
        kind=np.array([ROTATION, MEASUREMENT, ROTATION, MEASUREMENT], dtype=np.uint8),
        x=np.array([[1, 1], [1, 0], [0, 0], [0, 1]], dtype=bool),
        z=np.array([[0, 0], [1, 0], [0, 1], [0, 0]], dtype=bool),
        angle=np.array([np.pi / 4, 0.0, np.pi / 8, 0.0]),
        sign=np.zeros((4, 1), dtype=bool),
        slot=np.array([-1, 1, -1, 0], dtype=np.int32),
    )
    unheld = schedule(ops_bell, defer=True)
    held = schedule(ops_bell, defer=True, observables=np.array([False, True]))
    assert unheld.width == held.width == 1
    assert list(unheld.order).index(1) < list(unheld.order).index(3)
    assert list(held.order).index(3) < list(held.order).index(1)

    # Detector op 2 anticommutes with rotation op 1, which anticommutes with
    # observable op 0; holding must not create a synthetic cycle.
    ops_dependent = PauliOps(
        kind=np.array([MEASUREMENT, ROTATION, MEASUREMENT], dtype=np.uint8),
        x=np.array([[0], [1], [0]], dtype=bool),
        z=np.array([[1], [0], [1]], dtype=bool),
        angle=np.array([0.0, np.pi / 8, 0.0]),
        sign=np.zeros((3, 1), dtype=bool),
        slot=np.array([1, -1, 0], dtype=np.int32),
    )
    for defer in (False, True):
        ordered = schedule(
            ops_dependent, defer=defer, observables=np.array([False, True])
        )
        assert list(ordered.order) == [0, 1, 2]

    # Mixed dependency: detector 0 (op 2) depends on observable (op 0), while
    # detector 1 (op 4) is independent and must still run before observable op 0.
    ops_mixed = PauliOps(
        kind=np.array(
            [MEASUREMENT, ROTATION, MEASUREMENT, ROTATION, MEASUREMENT], dtype=np.uint8
        ),
        x=np.array([[0, 0], [1, 0], [0, 0], [0, 1], [0, 0]], dtype=bool),
        z=np.array([[1, 0], [0, 0], [1, 0], [0, 0], [0, 1]], dtype=bool),
        angle=np.array([0.0, np.pi / 8, 0.0, np.pi / 8, 0.0]),
        sign=np.zeros((5, 1), dtype=bool),
        slot=np.array([2, -1, 0, -1, 1], dtype=np.int32),
    )
    for defer in (False, True):
        mixed_order = list(
            schedule(
                ops_mixed, defer=defer, observables=np.array([False, False, True])
            ).order
        )
        assert mixed_order.index(4) < mixed_order.index(0)


def test_default_planning_never_widens_chain_pauli_ops(monkeypatch):
    # Rot(X_0), Rot(Z_0 X_1), ..., Rot(Z_{n-2} X_{n-1}), then Meas(Z_0 .. Z_{n-1})
    # where only Z_{n-1} is a detector (slot 0) and Z_0 .. Z_{n-2} are observables
    # (slots 1 .. n-1). Unheld scheduling frees each qubit before rotating the next
    # (width 1), whereas holding all observables past the detector reaches width 12
    # (exceeding Metal's 11-qubit cap). plan_component must keep width 1.
    n = 12
    theta = 0.3
    x = np.zeros((2 * n, n), dtype=bool)
    z = np.zeros((2 * n, n), dtype=bool)
    x[0, 0] = True
    for i in range(1, n):
        z[i, i - 1] = True
        x[i, i] = True
    for i in range(n):
        z[n + i, i] = True
    slots = [-1] * n + [i + 1 for i in range(n - 1)] + [0]
    chain_ops = PauliOps(
        kind=np.array([ROTATION] * n + [MEASUREMENT] * n, dtype=np.uint8),
        x=x,
        z=z,
        angle=np.array([theta] * n + [0.0] * n),
        sign=np.zeros((2 * n, 1), dtype=bool),
        slot=np.array(slots, dtype=np.int32),
    )
    obs_mask = np.array([False] + [True] * (n - 1))
    assert schedule(chain_ops).width == 1
    assert schedule(chain_ops, observables=obs_mask).width == n

    prepared = prepare_graph(
        Circuit(BELL_T_DETECTOR_CONDITIONED), sample_detectors=True
    )
    (component_graph,) = prepared.graph.connected_components()
    monkeypatch.setattr(sv_program, "read_pauli_ops", lambda *_args: chain_ops)
    comp = sv_program.compile_statevector_component(
        component_graph,
        tuple(range(n)),
        prepared.layout,
        observables_from=1,
    )
    assert comp.width == 1
    assert comp.expectation_source is not None
    held = sv_program.plan_held_component(
        *comp.expectation_source,
        comp.width,
        np.arange(n, dtype=np.int64) >= 1,
    )
    assert held is None
    program = sampler_module.CompiledProgram(
        components=(comp,),
        direct_f_indices=np.empty(0, dtype=np.int32),
        direct_flips=np.empty(0, dtype=bool),
        output_order=np.arange(n, dtype=np.int32),
        output_reindex=None,
        num_outputs=n,
        num_detectors=1,
    )
    channels = ChannelSampler([], np.zeros((0, 0), dtype=np.uint8), seed=0)
    host = shots_module.ShotSampler(program, channels, 1, np.random.SeedSequence(5))
    ep_chain = host.plan(None, expectations=True).expectations[0]
    assert ep_chain is not None and ep_chain.num_watched == 0
    (dets, ev), _ = host.sample(
        4_000, [np.arange(1, dtype=np.int64)], bit_packed=False, expectations=True
    )
    assert dets.shape == (4_000, 1)
    assert ev.shape == (4_000, n - 1)
    # All 11 observables run before detector Z_{n-1}, falling back to unbiased ±1.0.
    assert np.all(np.isin(ev, [-1.0, 1.0]))
    want = math.cos(2.0 * theta)
    se = math.sqrt((1.0 - want * want) / 4_000)
    assert np.all(np.abs(ev.mean(axis=0) - want) <= 4.5 * se)

    # Also verify postselection on Z_{n-1} occurring after all 11 early observables.
    (dets_ps, ev_ps), _ = host.sample(
        4_000,
        [np.arange(1, dtype=np.int64)],
        bit_packed=False,
        mask=np.array([True]),
        expectations=True,
    )
    assert 1_000 < len(dets_ps) < 4_000
    assert not dets_ps.any()
    assert dets_ps.base is None
    assert ev_ps.base is None
    assert np.all(np.isin(ev_ps, [-1.0, 1.0]))


def test_same_width_planning_preserves_gpu_support(monkeypatch):
    # 4-qubit component where unheld scheduling measures Z_0 before ZIZI(1e-5) and
    # eliminates the tiny-angle rotation (width 2, GPU supported), whereas holding
    # observable 0 (Z_0) after detector 0 (Z_1) keeps width 2 but retains the 1e-5
    # rotation (rarest_branch ~ 1e-10 < RESOLVABLE = 1e-8 -> GPU unsupported).
    ops = PauliOps(
        kind=np.array([ROTATION] * 6 + [MEASUREMENT] * 4, dtype=np.uint8),
        x=np.array(
            [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
                [0, 0, 1, 1],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
            ],
            dtype=bool,
        ),
        z=np.array(
            [
                [0, 0, 0, 0],
                [1, 0, 0, 0],
                [1, 0, 1, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 1, 0, 0],
                [1, 0, 0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ],
            dtype=bool,
        ),
        angle=np.array([0.3, 0.3, 1e-5, 0.3, 0.3, 0.3, 0.0, 0.0, 0.0, 0.0]),
        sign=np.zeros((10, 1), dtype=bool),
        slot=np.array([-1, -1, -1, -1, -1, -1, 0, 1, 2, 3], dtype=np.int32),
    )
    obs_mask = np.array([False, True, True, True])
    comp_layout = ComponentLayout(
        f_selection=(), f_position={}, output_indices=(0, 1, 2, 3)
    )
    base_plan = plan(ops, schedule(ops))
    held_plan = plan(ops, schedule(ops, observables=obs_mask))
    assert base_plan.width == held_plan.width == 2
    channels = ChannelSampler([], np.zeros((0, 0), dtype=np.uint8), seed=0)

    def _program_for(
        comp: sv_program.StatevectorComponent,
    ) -> sampler_module.CompiledProgram:
        return sampler_module.CompiledProgram(
            components=(comp,),
            direct_f_indices=np.empty(0, dtype=np.int32),
            direct_flips=np.empty(0, dtype=bool),
            output_order=np.arange(4, dtype=np.int32),
            output_reindex=None,
            num_outputs=4,
            num_detectors=1,
        )

    base_host = shots_module.ShotSampler(
        _program_for(sv_program.lower(base_plan, comp_layout)),
        channels,
        1,
        np.random.SeedSequence(0),
    )
    held_host = shots_module.ShotSampler(
        _program_for(sv_program.lower(held_plan, comp_layout)),
        channels,
        1,
        np.random.SeedSequence(0),
    )
    assert gpu_tape.supports(base_host.layout) is True
    assert gpu_tape.supports(held_host.layout) is False

    # Default compilation never runs held scheduling and preserves GPU eligibility.
    held_calls: list[bool] = []
    real_schedule = sv_program.schedule

    def tracking_schedule(*args, **kwargs):
        if kwargs.get("observables") is not None:
            held_calls.append(True)
        return real_schedule(*args, **kwargs)

    prepared = prepare_graph(
        Circuit(BELL_T_DETECTOR_CONDITIONED), sample_detectors=True
    )
    (component_graph,) = prepared.graph.connected_components()
    monkeypatch.setattr(sv_program, "read_pauli_ops", lambda *_args: ops)
    monkeypatch.setattr(sv_program, "schedule", tracking_schedule)
    comp = sv_program.compile_statevector_component(
        component_graph, (0, 1, 2, 3), prepared.layout, observables_from=1
    )
    assert held_calls == []
    assert comp.expectation_source is not None

    host = shots_module.ShotSampler(
        _program_for(comp), channels, 1, np.random.SeedSequence(0)
    )
    assert gpu_tape.supports(host.layout) is True
    assert held_calls == []

    # Uncalled sampler survives pickle before lazy expectation planning runs.
    restored = pickle.loads(pickle.dumps(host))  # noqa: S301 (trusted round-trip)
    assert gpu_tape.supports(restored.layout) is True
    (dets, ev), _ = restored.sample(
        16, [np.arange(1, dtype=np.int64)], bit_packed=False, expectations=True
    )
    assert len(held_calls) >= 1
    assert dets.shape == (16, 1)
    assert ev.shape == (16, 3) and ev.dtype == np.float64
    assert restored._expectation_program is None


def test_pure_coin_elimination_and_coin_free_detector_fallback():
    # Case 1 (D_zero fallback): det_0 = c0 ^ b1, det_1 = c0, obs_0 = c0.
    # Eliminating c0 gives det_0 ^ det_1 = b1 in D_zero, so b1 is fixed by the
    # detectors and obs_0 must fall back to exact ±1.0 ((-1)^det_1), NOT ±1/sqrt(2).
    plan_dzero = Plan(
        width=1,
        num_f=0,
        actions=(
            MeasureDormant(branch=0),
            Rotate(x=1, z=0, angle=np.pi / 8, sign=AffineRow(False, frozenset())),
            MeasureActive(x=0, z=1, pivot=0, branch=1),
        ),
        outputs=(
            AffineRow(False, frozenset({0, 1})),
            AffineRow(False, frozenset({0})),
            AffineRow(False, frozenset({0})),
        ),
    )
    comp_dzero = sv_program.lower(
        plan_dzero,
        ComponentLayout(f_selection=(), f_position={}, output_indices=(0, 1, 2)),
    )
    prog_dzero = sampler_module.CompiledProgram(
        components=(comp_dzero,),
        direct_f_indices=np.empty(0, dtype=np.int32),
        direct_flips=np.empty(0, dtype=bool),
        output_order=np.array([0, 1, 2], dtype=np.int32),
        output_reindex=None,
        num_outputs=3,
        num_detectors=2,
    )
    channels = ChannelSampler([], np.zeros((0, 0), dtype=np.uint8), seed=0)
    host_dzero = shots_module.ShotSampler(
        prog_dzero, channels, 2, np.random.SeedSequence(17)
    )
    ep_dzero = host_dzero.plan(None, expectations=True).expectations[0]
    assert ep_dzero is not None
    assert ep_dzero.obs_watch.tolist() == [-1]
    assert ep_dzero.num_watched == 0
    (dets_dz, ev_dz), _ = host_dzero.sample(
        128, [np.arange(2, dtype=np.int64)], bit_packed=False, expectations=True
    )
    np.testing.assert_array_equal(ev_dz[:, 0], np.where(dets_dz[:, 1], -1.0, 1.0))

    # Case 2 (2-coin pivot chain + postselected _prune watched_ev compaction):
    # det_0 = c0 ^ c1, det_1 = c1 ^ b1, obs_0 = c0 -> obs_0 ^ det_0 ^ det_1 = b1.
    plan_chain = Plan(
        width=1,
        num_f=0,
        actions=(
            MeasureDormant(branch=0),
            MeasureDormant(branch=1),
            Rotate(x=1, z=0, angle=np.pi / 8, sign=AffineRow(False, frozenset())),
            MeasureActive(x=0, z=1, pivot=0, branch=2),
        ),
        outputs=(
            AffineRow(False, frozenset({0, 1})),
            AffineRow(False, frozenset({1, 2})),
            AffineRow(False, frozenset({0})),
        ),
    )
    comp_chain = sv_program.lower(
        plan_chain,
        ComponentLayout(f_selection=(), f_position={}, output_indices=(0, 1, 2)),
    )
    prog_chain = sampler_module.CompiledProgram(
        components=(comp_chain,),
        direct_f_indices=np.empty(0, dtype=np.int32),
        direct_flips=np.empty(0, dtype=bool),
        output_order=np.array([0, 1, 2], dtype=np.int32),
        output_reindex=None,
        num_outputs=3,
        num_detectors=2,
    )
    for share in (True, False):
        for n_shots in (5, 256):
            host_c = shots_module.ShotSampler(
                prog_chain, channels, 2, np.random.SeedSequence(31)
            )
            host_c._share = share
            (dets_c, ev_c), _ = host_c.sample(
                n_shots,
                [np.arange(2, dtype=np.int64)],
                bit_packed=False,
                mask=np.array([True, True]),
                expectations=True,
            )
            if len(ev_c):
                assert not dets_c.any()
                np.testing.assert_allclose(ev_c[:, 0], INV_SQRT2, rtol=0, atol=1e-12)


def test_observable_reference_sample_flips_signed_expectation():
    circuit = Circuit(REFERENCE_SAMPLE_CIRCUIT)
    raw_sampler = circuit.compile_detector_sampler(seed=13, device="cpu")
    raw_dets, raw_ev = raw_sampler.sample(
        32,
        separate_observables=True,
        use_detector_reference_sample=False,
        use_observable_reference_sample=False,
        observable_expectations=True,
    )
    np.testing.assert_array_equal(raw_ev[:, 0], np.full(32, -1.0))
    np.testing.assert_allclose(raw_ev[:, 1], np.full(32, INV_SQRT2), rtol=0, atol=1e-12)

    # Deterministic direct flip control covering both ref_bit=0 and ref_bit=1.
    host = shot_sampler(circuit.compile_detector_sampler(seed=0, device="cpu"))
    (_, ev_unflipped), _ = host.sample(
        16,
        [np.arange(1, dtype=np.int64)],
        bit_packed=False,
        flip=np.array([False, False, False]),
        expectations=True,
    )
    (_, ev_flipped), _ = host.sample(
        16,
        [np.arange(1, dtype=np.int64)],
        bit_packed=False,
        flip=np.array([False, False, True]),
        expectations=True,
    )
    np.testing.assert_allclose(ev_unflipped[:, 1], INV_SQRT2, rtol=0, atol=1e-12)
    np.testing.assert_allclose(ev_flipped[:, 1], -INV_SQRT2, rtol=0, atol=1e-12)

    seen_signs: set[int] = set()
    for seed in (0, 12, 13, 27, 31):
        probe = circuit.compile_detector_sampler(seed=seed, device="cpu")
        ref_bits = probe._reference_sample()
        sampler = circuit.compile_detector_sampler(seed=seed, device="cpu")
        ref_dets, ref_ev = sampler.sample(
            32,
            separate_observables=True,
            use_detector_reference_sample=True,
            use_observable_reference_sample=True,
            observable_expectations=True,
        )
        if seed == 13:
            np.testing.assert_array_equal(ref_dets, ~raw_dets)
        # Noiseless obs 0 is deterministically 1, so reference XOR always gives +1.0.
        np.testing.assert_array_equal(ref_ev[:, 0], np.full(32, 1.0))
        sign = -1 if bool(ref_bits[2]) else 1
        seen_signs.add(sign)
        np.testing.assert_allclose(
            ref_ev[:, 1], np.full(32, sign * INV_SQRT2), rtol=0, atol=1e-12
        )
    # Seeds 0/12/13 draw ref_bits[2]=False (+1) and seeds 27/31 draw True (-1).
    assert seen_signs == {-1, 1}


@pytest.mark.parametrize("seed", [0, 12, 27, 31])
def test_zero_shots_with_reference_sample_preserves_reference_rng_stream(seed):
    circuit = Circuit(ZERO_SHOTS_REF_CIRCUIT)
    fresh = circuit.compile_detector_sampler(seed=seed, device="cpu")
    used = circuit.compile_detector_sampler(seed=seed, device="cpu")

    d0, ev0 = used.sample(
        0,
        separate_observables=True,
        use_detector_reference_sample=True,
        use_observable_reference_sample=True,
        observable_expectations=True,
    )
    assert d0.shape == (0, 1) and d0.dtype == np.bool_
    assert ev0.shape == (0, 1) and ev0.dtype == np.float64

    d_used, ev_used = used.sample(
        64,
        separate_observables=True,
        use_detector_reference_sample=True,
        use_observable_reference_sample=True,
        observable_expectations=True,
    )
    d_fresh, ev_fresh = fresh.sample(
        64,
        separate_observables=True,
        use_detector_reference_sample=True,
        use_observable_reference_sample=True,
        observable_expectations=True,
    )
    assert d_used.shape == (64, 1) and d_used.any() and not d_used.all()
    np.testing.assert_array_equal(d_used, d_fresh)
    np.testing.assert_array_equal(ev_used, ev_fresh)


@pytest.mark.parametrize(
    "name", ["t_ghz", "injection_check", "midcircuit_feedforward", "two_components"]
)
def test_noisy_circuits_match_sampled_mean_with_lower_variance_and_exact_dets(name):
    circuit = Circuit(CIRCUITS[name])
    shots = 8_000
    s_ev = circuit.compile_detector_sampler(seed=29, device="cpu")
    s_bit = circuit.compile_detector_sampler(seed=29, device="cpu")

    dets_ev, ev = s_ev.sample(
        shots, separate_observables=True, observable_expectations=True
    )
    dets_bit, obs_bit = s_bit.sample(shots, separate_observables=True)

    host_ev = shot_sampler(s_ev)
    if host_ev._layout_for(True) is host_ev.layout:
        np.testing.assert_array_equal(dets_ev, dets_bit)
    else:
        # Lazy detector-first scheduling changes action order (and thus RNG
        # coupling with the default schedule), while preserving the joint
        # detector distribution.
        weights = 1 << np.arange(dets_ev.shape[1], dtype=np.int64)
        n_states = 1 << dets_ev.shape[1]
        p_ev = np.bincount(dets_ev @ weights, minlength=n_states) / shots
        p_bit = np.bincount(dets_bit @ weights, minlength=n_states) / shots
        se = np.sqrt((p_ev * (1.0 - p_ev) + p_bit * (1.0 - p_bit)) / shots)
        assert np.all(np.abs(p_ev - p_bit) <= 5.0 * np.maximum(se, 1.0 / shots))
    assert ev.dtype == np.float64
    assert ev.shape == obs_bit.shape
    assert np.all((ev >= -1.0 - 1e-12) & (ev <= 1.0 + 1e-12))

    signed_bits = np.where(obs_bit, -1.0, 1.0)
    se = np.sqrt(np.maximum(signed_bits.var(axis=0), 1e-6) / shots)
    assert np.all(np.abs(ev.mean(axis=0) - signed_bits.mean(axis=0)) <= 4.5 * se)
    assert np.all(ev.var(axis=0) <= signed_bits.var(axis=0) + 1e-12)
    if name in ("t_ghz", "two_components"):
        assert np.any(ev.var(axis=0) < 0.7 * signed_bits.var(axis=0))


def test_postselection_conditioning_and_all_discarded_shapes():
    circuit = Circuit(POSTSELECTED_BELL_T_CIRCUIT)
    mask = np.array([True, True])
    dets_ev, ev = circuit.compile_detector_sampler(seed=41, device="cpu").sample(
        10_000,
        separate_observables=True,
        postselection_mask=mask,
        observable_expectations=True,
    )
    dets_bit, obs_bit = circuit.compile_detector_sampler(seed=41, device="cpu").sample(
        10_000,
        separate_observables=True,
        postselection_mask=mask,
    )
    assert 500 < len(dets_ev) < 10_000
    assert dets_ev.base is None
    assert ev.base is None
    np.testing.assert_array_equal(dets_ev, dets_bit)
    assert not dets_ev.any()
    # Direct observable 1 equals postselected direct detector 0 (= 0 -> +1.0).
    np.testing.assert_array_equal(ev[:, 1], np.ones(len(ev)))
    np.testing.assert_allclose(np.abs(ev[:, 0]), INV_SQRT2, rtol=0, atol=1e-12)
    assert np.any(ev[:, 0] > 0.5) and np.any(ev[:, 0] < -0.5)
    signed = np.where(obs_bit[:, 0], -1.0, 1.0)
    assert abs(float(ev[:, 0].mean() - signed.mean())) < 0.04

    # Constant-1 postselected detector discards every shot -> (0, D) and (0, M).
    dead = Circuit("R 0\nX 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]")
    with pytest.warns(UserWarning, match="always read 1"):
        d_empty, ev_empty = dead.compile_detector_sampler(seed=0).sample(
            32,
            separate_observables=True,
            postselection_mask=np.array([True]),
            observable_expectations=True,
        )
    assert d_empty.shape == (0, 1) and d_empty.dtype == np.bool_
    assert ev_empty.shape == (0, 1) and ev_empty.dtype == np.float64
    assert d_empty.base is None and ev_empty.base is None


@pytest.mark.parametrize("postselect", [False, True])
def test_direct_only_circuits_unscreened_screened_and_constant(postselect):
    for text in (DIRECT_CONSTANT_CIRCUIT, DIRECT_PURE_NOISE_CIRCUIT):
        c = Circuit(text)
        mask = np.array([True]) if postselect else None
        dets, ev = c.compile_detector_sampler(seed=53, device="cpu").sample(
            200,
            separate_observables=True,
            postselection_mask=mask,
            observable_expectations=True,
        )
        dets_b, obs_b = c.compile_detector_sampler(seed=53, device="cpu").sample(
            200,
            separate_observables=True,
            postselection_mask=mask,
        )
        assert 50 < len(dets) <= 200
        if postselect:
            assert len(dets) < 200
            assert dets.base is None and ev.base is None
        np.testing.assert_array_equal(dets, dets_b)
        np.testing.assert_array_equal(ev, np.where(obs_b, -1.0, 1.0))


def test_zero_shots_and_zero_observables_shapes():
    text = "R 0\nH 0\nT 0\nH 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    c_with_obs = Circuit(text)
    d0, ev0 = c_with_obs.compile_detector_sampler(seed=1).sample(
        0, separate_observables=True, observable_expectations=True
    )
    assert d0.shape == (0, 1) and d0.dtype == np.bool_
    assert ev0.shape == (0, 1) and ev0.dtype == np.float64

    c_no_obs = Circuit("R 0\nH 0\nT 0\nH 0\nM 0\nDETECTOR rec[-1]")
    dn, evn = c_no_obs.compile_detector_sampler(seed=1).sample(
        12, separate_observables=True, observable_expectations=True
    )
    assert dn.shape == (12, 1) and dn.dtype == np.bool_
    assert evn.shape == (12, 0) and evn.dtype == np.float64


@pytest.mark.parametrize("postselect", [False, True])
def test_multipart_batch_size_and_share_invariance(postselect, monkeypatch):
    circuit = Circuit(MULTIPART_CIRCUIT)
    shots = 2 * _BLOCK_SHOTS + 29
    mask = np.array([True, True]) if postselect else None

    s_base = circuit.compile_detector_sampler(seed=67, device="cpu")
    want_dets, want_ev = s_base.sample(
        shots,
        batch_size=19,
        separate_observables=True,
        postselection_mask=mask,
        observable_expectations=True,
    )
    if postselect:
        assert 500 < len(want_dets) < shots
    else:
        assert len(want_dets) == shots

    s_noshare = circuit.compile_detector_sampler(seed=67, device="cpu")
    shot_sampler(s_noshare)._share = False
    ns_dets, ns_ev = s_noshare.sample(
        shots,
        batch_size=7,
        separate_observables=True,
        postselection_mask=mask,
        observable_expectations=True,
    )
    np.testing.assert_array_equal(ns_dets, want_dets)
    np.testing.assert_allclose(ns_ev, want_ev, rtol=0, atol=1e-14)

    # For any nw >= 1, budget = 2 * 8 * nw * 2 * _BLOCK_SHOTS fits exactly
    # 2 blocks for nw alone, and strictly fewer than 2 blocks (clamped to 1)
    # when 4 extra float64 words per shot are counted.
    s_parted = circuit.compile_detector_sampler(seed=67, device="cpu")
    executor = shot_sampler(s_parted)
    nw = executor.layout.num_words
    budget = 2 * 8 * nw * 2 * _BLOCK_SHOTS
    monkeypatch.setattr(shots_module, "memory_budget", lambda: budget)
    assert executor._part_shots(0) == 2 * _BLOCK_SHOTS
    assert executor._part_shots(4) == _BLOCK_SHOTS

    starts = []
    orig_part = executor._sample_part

    def spy(start, *args):
        starts.append(start)
        return orig_part(start, *args)

    monkeypatch.setattr(executor, "_sample_part", spy)
    got_dets, got_ev = s_parted.sample(
        shots,
        batch_size=64,
        separate_observables=True,
        postselection_mask=mask,
        observable_expectations=True,
    )
    assert starts == [0, _BLOCK_SHOTS, 2 * _BLOCK_SHOTS]
    np.testing.assert_array_equal(got_dets, want_dets)
    np.testing.assert_array_equal(got_ev, want_ev)


def test_default_sampling_has_zero_watched_overhead_and_preserves_head_budget(
    monkeypatch,
):
    num_watched = 256
    actions = []
    outputs = []
    for k in range(num_watched):
        actions.append(
            Rotate(x=1, z=0, angle=np.pi / 8, sign=AffineRow(False, frozenset()))
        )
        actions.append(MeasureActive(x=0, z=1, pivot=0, branch=k))
        outputs.append(AffineRow(False, frozenset({k})))
    planned = Plan(width=1, num_f=0, actions=tuple(actions), outputs=tuple(outputs))
    comp = sv_program.lower(
        planned,
        ComponentLayout(
            f_selection=(),
            f_position={},
            output_indices=tuple(range(num_watched)),
        ),
    )
    program = sampler_module.CompiledProgram(
        components=(comp,),
        direct_f_indices=np.empty(0, dtype=np.int32),
        direct_flips=np.empty(0, dtype=bool),
        output_order=np.arange(num_watched, dtype=np.int32),
        output_reindex=None,
        num_outputs=num_watched,
        num_detectors=0,
    )
    channels = ChannelSampler([], np.zeros((0, 0), dtype=np.uint8), seed=0)

    # Under a tight 1,000 B budget, ShotSampler still constructs (352 B == HEAD)
    # and runs normal sampling with zero GF(2) watch metadata built.
    monkeypatch.setattr(shots_module, "memory_budget", lambda: 1_000)
    host = shots_module.ShotSampler(program, channels, 0, np.random.SeedSequence(83))
    assert host.bytes_per_shot() == 352
    assert host.plan(None).expectations == ()
    (obs_bits,), _ = host.sample(
        16, [np.arange(num_watched, dtype=np.int64)], bit_packed=False
    )
    assert obs_bits.shape == (16, num_watched)

    # Under a 2 MiB budget, normal _schedule keeps HEAD's (1024, 4), while
    # expectations=True charges exact 8 * lp.num_watched bytes per lane -> (218, 4).
    budget = 2 * 2**20
    monkeypatch.setattr(shots_module, "memory_budget", lambda: budget)
    assert host._schedule(4096, None, 4) == (1024, 4)
    ep_ev = host.plan(None, expectations=True).expectations[0]
    assert ep_ev is not None
    assert ep_ev.num_watched == num_watched
    extra = 8 * ep_ev.num_watched
    chunk, workers = host._schedule(4096, None, 4, extra_lane_bytes=extra)
    assert (chunk, workers) == (218, 4)
    assert chunk * workers * (host.bytes_per_shot() + extra) <= budget

    for small_n in (1, 3, 64):
        (dets, ev), _ = host.sample(
            small_n, [np.empty(0, dtype=np.int64)], bit_packed=False, expectations=True
        )
        assert dets.shape == (small_n, 0)
        assert ev.shape == (small_n, num_watched)
        np.testing.assert_allclose(ev, INV_SQRT2, rtol=0, atol=1e-12)


@pytest.mark.parametrize("reject_all", [True, False])
def test_postselected_multipart_ev_releases_unused_memory_and_refreshes_budget(
    reject_all, monkeypatch
):
    num_obs = 256
    obs_lines = "\n".join(f"OBSERVABLE_INCLUDE({k}) rec[-1]" for k in range(num_obs))
    det_prep = "X 0" if reject_all else "X_ERROR(0.8) 0"
    lines = [
        "R 0 1",
        det_prep,
        "M 0",
        "DETECTOR rec[-1]",
        "H 1",
        "T 1",
        "MPP X1",
        obs_lines,
    ]
    circuit = Circuit("\n".join(lines))
    shots = 6 * _BLOCK_SHOTS
    mask = np.array([True])

    baseline = circuit.compile_detector_sampler(seed=97, device="cpu")
    sampler = circuit.compile_detector_sampler(seed=97, device="cpu")
    executor = shot_sampler(sampler)
    nw = executor.layout.num_words
    one_block_budget = 2 * 8 * (nw + num_obs) * _BLOCK_SHOTS

    # Dynamic budgets across parts: 2 blocks -> 1 block -> 3 blocks, forcing
    # intervals [0, 8192), [8192, 12288), [12288, 24576); caching _part_shots fails.
    part_blocks = [2, 1, 3]
    current_budget = part_blocks[0] * one_block_budget
    intervals: list[tuple[int, int]] = []
    orig_part = executor._sample_part

    def spy_part(start, stop, *args):
        nonlocal current_budget
        idx = len(intervals)
        intervals.append((start, stop))
        result = orig_part(start, stop, *args)
        if idx + 1 < len(part_blocks):
            current_budget = part_blocks[idx + 1] * one_block_budget
        return result

    monkeypatch.setattr(shots_module, "memory_budget", lambda: current_budget)
    monkeypatch.setattr(executor, "_sample_part", spy_part)
    if reject_all:
        with pytest.warns(UserWarning, match="always read 1"):
            want_dets, want_ev = baseline.sample(
                shots,
                separate_observables=True,
                postselection_mask=mask,
                observable_expectations=True,
            )
        with pytest.warns(UserWarning, match="always read 1"):
            dets, ev = sampler.sample(
                shots,
                separate_observables=True,
                postselection_mask=mask,
                observable_expectations=True,
            )
        assert len(ev) == 0
    else:
        want_dets, want_ev = baseline.sample(
            shots,
            separate_observables=True,
            postselection_mask=mask,
            observable_expectations=True,
        )
        dets, ev = sampler.sample(
            shots,
            separate_observables=True,
            postselection_mask=mask,
            observable_expectations=True,
        )
        assert 0 < len(ev) < shots // 2
        np.testing.assert_allclose(ev, INV_SQRT2, rtol=0, atol=1e-12)

    assert intervals == [
        (0, 2 * _BLOCK_SHOTS),
        (2 * _BLOCK_SHOTS, 3 * _BLOCK_SHOTS),
        (3 * _BLOCK_SHOTS, 6 * _BLOCK_SHOTS),
    ]
    np.testing.assert_array_equal(dets, want_dets)
    np.testing.assert_array_equal(ev, want_ev)
    assert dets.shape == (len(ev), 1)
    assert ev.shape == (len(ev), num_obs)
    assert ev.base is None
    assert ev.nbytes == len(ev) * num_obs * 8
    assert dets.base is None
    assert dets.nbytes == len(dets)

    # Next sampling call still draws from the identical stream after dynamic parts.
    np.testing.assert_array_equal(sampler.sample(64), baseline.sample(64))


def test_synthetic_tape_late_coin_dormant_rotation_and_metal_delegation():
    # Synthetic component exercising:
    # 1. MeasureDormant read by a later Rotate sign (kind[r] == MEASURE_DORMANT -> 0.0)
    # 2. Late MeasureDormant pure coin after MeasureActive (q_setter ignores pure coins)
    # 3. Multiple watched MeasureActive actions splitting shared lanes
    #    (watched_ev[child, w] = watched_ev[r, w] copy across splits)
    # 4. 10-arg backwards-compatible shared.run_lanes call without ev
    # 5. MetalShotSampler.sample(..., expectations=True) CPU host delegation
    # 6. ShotSampler pickle round-trip with expectations=True
    planned = Plan(
        width=1,
        num_f=0,
        actions=(
            MeasureDormant(branch=0),
            Rotate(x=1, z=0, angle=np.pi / 8, sign=AffineRow(False, frozenset({0}))),
            MeasureActive(x=0, z=1, pivot=0, branch=1),
            Rotate(x=1, z=0, angle=np.pi / 12, sign=AffineRow(False, frozenset())),
            MeasureActive(x=0, z=1, pivot=0, branch=2),
            MeasureDormant(branch=3),
        ),
        outputs=(
            AffineRow(False, frozenset({3})),
            AffineRow(False, frozenset({0})),
            AffineRow(False, frozenset({1, 3})),
            AffineRow(False, frozenset({2})),
        ),
    )
    comp = sv_program.lower(
        planned,
        ComponentLayout(f_selection=(), f_position={}, output_indices=(0, 1, 2, 3)),
    )
    program = sampler_module.CompiledProgram(
        components=(comp,),
        direct_f_indices=np.empty(0, dtype=np.int32),
        direct_flips=np.empty(0, dtype=bool),
        output_order=np.array([0, 1, 2, 3], dtype=np.int32),
        output_reindex=None,
        num_outputs=4,
        num_detectors=1,
    )
    channels = ChannelSampler([], np.zeros((0, 0), dtype=np.uint8), seed=0)
    host = shots_module.ShotSampler(program, channels, 1, np.random.SeedSequence(123))

    assert host.plan(None).expectations == ()
    plan_ev = host.plan(None, expectations=True)
    lp = plan_ev.programs[0]
    ep = plan_ev.expectations[0]
    assert ep is not None
    assert ep.num_watched == 2
    words = np.zeros((8, host.layout.num_words), dtype=np.uint64)
    alive = np.ones(8, dtype=bool)
    sv_shared.run_lanes(0, words, alive, 0, np.uint64(1), True, lp, False, 1 << 16, 1)
    assert alive.all()

    restored = pickle.loads(pickle.dumps(host))  # noqa: S301 (trusted round-trip)

    metal_wrapper = object.__new__(MetalShotSampler)
    metal_wrapper._host = host
    (dets, ev), _ = metal_wrapper.sample(
        64, [np.arange(1, dtype=np.int64)], bit_packed=False, expectations=True
    )
    (dets_p, ev_p), _ = restored.sample(
        64, [np.arange(1, dtype=np.int64)], bit_packed=False, expectations=True
    )
    np.testing.assert_array_equal(dets_p, dets)
    np.testing.assert_array_equal(ev_p, ev)
    assert dets.shape == (64, 1)
    assert ev.shape == (64, 3) and ev.dtype == np.float64
    np.testing.assert_array_equal(ev[:, 0], np.zeros(64))
    np.testing.assert_allclose(
        ev[:, 1], np.where(dets[:, 0], -INV_SQRT2, INV_SQRT2), rtol=0, atol=1e-15
    )
    np.testing.assert_allclose(ev[:, 2], math.sqrt(3.0) / 2.0, rtol=0, atol=1e-15)


def test_py_func_parity_and_edge_branches():
    """Verify pure-Python reference parity for Numba kernels and edge branches."""
    # 1. Pure-Python vs JIT parity for _run_lanes (default path, shared splitting,
    #    unshared path, all expectation modes) and _prune (watched_ev compaction).
    serial_run_lanes = cast(Any, sv_shared._run_lanes).py_func

    planned = Plan(
        width=1,
        num_f=0,
        actions=(
            MeasureDormant(branch=0),
            Rotate(x=1, z=0, angle=np.pi / 8, sign=AffineRow(False, frozenset({0}))),
            MeasureActive(x=0, z=1, pivot=0, branch=1),
            Rotate(x=1, z=0, angle=np.pi / 12, sign=AffineRow(False, frozenset())),
            MeasureActive(x=0, z=1, pivot=0, branch=2),
            MeasureDormant(branch=3),
        ),
        outputs=(
            AffineRow(False, frozenset({3})),
            AffineRow(False, frozenset({0})),
            AffineRow(False, frozenset({1, 3})),
            AffineRow(False, frozenset({2})),
        ),
    )
    comp = sv_program.lower(
        planned,
        ComponentLayout(f_selection=(), f_position={}, output_indices=(0, 1, 2, 3)),
    )
    program = sampler_module.CompiledProgram(
        components=(comp,),
        direct_f_indices=np.empty(0, dtype=np.int32),
        direct_flips=np.empty(0, dtype=bool),
        output_order=np.array([0, 1, 2, 3], dtype=np.int32),
        output_reindex=None,
        num_outputs=4,
        num_detectors=1,
    )
    channels = ChannelSampler([], np.zeros((0, 0), dtype=np.uint8), seed=0)
    host = shots_module.ShotSampler(program, channels, 1, np.random.SeedSequence(321))
    plan_ev = host.plan(None, expectations=True)
    lp = plan_ev.programs[0]
    ep = plan_ev.expectations[0]
    assert ep is not None

    for share in (True, False):
        for use_exp in (False, True):
            words_jit = np.zeros((16, host.layout.num_words), dtype=np.uint64)
            words_py = np.zeros((16, host.layout.num_words), dtype=np.uint64)
            alive_jit = np.ones(16, dtype=bool)
            alive_py = np.ones(16, dtype=bool)
            ev_jit = np.zeros((16, 3), dtype=np.float64) if use_exp else None
            ev_py = np.zeros((16, 3), dtype=np.float64) if use_exp else None
            ep_arg = ep if use_exp else None

            sv_shared.run_lanes(
                0,
                words_jit,
                alive_jit,
                0,
                np.uint64(17),
                share,
                lp,
                False,
                1 << 16,
                1,
                ep_arg,
                ev_jit,
            )
            serial_run_lanes(
                words_py,
                alive_py,
                0,
                np.uint64(17),
                share,
                lp,
                False,
                1 << 16,
                1,
                ep_arg,
                ev_py,
            )
            np.testing.assert_array_equal(words_py, words_jit)
            np.testing.assert_array_equal(alive_py, alive_jit)
            if use_exp:
                assert ev_py is not None and ev_jit is not None
                np.testing.assert_allclose(ev_py, ev_jit, rtol=0, atol=1e-15)

    # _prune.py_func watched_ev compaction when lane 0 dies and lane 1 survives.
    amps = np.array([[1.0 + 0j, 0.0], [0.0, 1.0 + 0j]], dtype=np.complex128)
    symbols = np.array([[1], [0]], dtype=np.uint64)
    live = np.array([0, 1], dtype=np.int64)
    row = np.array([0, 1], dtype=np.int64)
    code_row = np.array([0, 1], dtype=np.int64)
    alive = np.array([True, True], dtype=np.bool_)
    watched_ev = np.array([[0.25, -0.5], [0.75, -0.125]], dtype=np.float64)
    prune_row = np.array([[1]], dtype=np.uint64)
    tests = np.array([True], dtype=np.bool_)
    prune_py = cast(Any, sv_shared._prune).py_func
    kept, m, pruned = prune_py(
        amps, symbols, 2, 2, live, row, 2, code_row, alive, prune_row, tests, watched_ev
    )
    assert (kept, m, pruned) == (1, 1, 1)
    assert not alive[0] and alive[1]
    np.testing.assert_array_equal(watched_ev[0], np.array([0.75, -0.125]))

    # _fill_direct_expectations.py_func parity with JIT version.
    words_dir = np.array([[0b01], [0b10], [0b11], [0b00]], dtype=np.uint64)
    cols = np.array([0, 1], dtype=np.int64)
    bits = np.array([0, 1], dtype=np.int64)
    ev_dir_jit = np.zeros((4, 2), dtype=np.float64)
    ev_dir_py = np.zeros((4, 2), dtype=np.float64)
    shots_module._fill_direct_expectations(words_dir, cols, bits, ev_dir_jit)
    fill_direct_py = cast(Any, shots_module._fill_direct_expectations).py_func
    fill_direct_py(words_dir, cols, bits, ev_dir_py)
    np.testing.assert_array_equal(ev_dir_py, ev_dir_jit)

    # 2. shots._merge_parts single-chunk owned and sliced-view paths.
    owned = np.array([[1.0, 2.0]], dtype=np.float64)
    merged_owned = shots_module._merge_parts(
        [owned], np.empty((0, 2), dtype=np.float64)
    )
    assert merged_owned is owned
    base = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    merged_view = shots_module._merge_parts(
        [base[:1]], np.empty((0, 2), dtype=np.float64)
    )
    assert merged_view.base is None
    np.testing.assert_array_equal(merged_view, np.array([[1.0, 2.0]]))

    # 3. ShotSampler._sample_part zero-shot path (expectations=True/False) &
    #    _layout_for double-checked locking path.
    noise_seeds = np.zeros((1, 2), dtype=np.uint64)
    comp_seeds = np.zeros(1, dtype=np.uint64)
    constant = np.zeros(host.layout.num_words, dtype=np.uint64)
    w0, ev0, dev0 = host._sample_part(
        0, 0, noise_seeds, comp_seeds, plan_ev, constant, 16, True
    )
    assert w0.shape[0] == 0 and ev0 is not None and ev0.shape == (0, 3) and dev0 == 0.0
    w1, ev1, dev1 = host._sample_part(
        0, 0, noise_seeds, comp_seeds, host.plan(None), constant, 16, False
    )
    assert w1.shape[0] == 0 and ev1 is None and dev1 == 0.0

    # Concurrent lazy _layout_for(True) calls share one initialized ShotLayout.
    import threading
    from concurrent.futures import ThreadPoolExecutor

    host2 = shots_module.ShotSampler(program, channels, 1, np.random.SeedSequence(322))
    barrier = threading.Barrier(4)

    def _get_layout(_: int):
        barrier.wait()
        return host2._layout_for(True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        layouts = list(pool.map(_get_layout, range(4)))
    assert all(layout is layouts[0] for layout in layouts)

    # 4. Post-selected batch where output width (1 uint64 word) < total words
    #    (>= 2 uint64 words, crossed once noise f-bits exceed 64) forces copy shrink.
    lines = ["H 0", "T 0", "H 0"]
    for _ in range(70):
        lines.append("X_ERROR(0.005) 0")
    lines.append("M 0")
    lines.append("H 1")
    lines.append("T 1")
    lines.append("H 1")
    lines.append("M 1")
    lines.append("DETECTOR rec[-2]")
    lines.append("OBSERVABLE_INCLUDE(0) rec[-1]")
    c_wide = Circuit("\n".join(lines))
    wide_sampler = c_wide.compile_detector_sampler(seed=7)
    w_dets, w_ev = wide_sampler.sample(
        shots=32,
        separate_observables=True,
        postselection_mask=np.array([True]),
        observable_expectations=True,
    )
    assert w_dets.shape[1] == 1 and w_ev.shape == (w_dets.shape[0], 1)

    # 5. schedule._observable_masks / observables_after_detectors single-kind &
    #    greedy detector completion clearing `hold`.
    ops_obs_only = PauliOps(
        x=np.array([[1], [0]], dtype=bool),
        z=np.array([[0], [1]], dtype=bool),
        sign=np.zeros((2, 1), dtype=bool),
        kind=np.array([ROTATION, MEASUREMENT], dtype=np.uint8),
        angle=np.array([np.pi / 4, 0.0], dtype=np.float64),
        slot=np.array([-1, 0], dtype=np.int32),
    )
    assert sv_schedule.observables_after_detectors(
        ops_obs_only, np.array([0, 1], dtype=np.int64), np.array([True])
    )

    ops_greedy_hold = PauliOps(
        x=np.array([[1, 0], [0, 1], [0, 0], [0, 0]], dtype=bool),
        z=np.array([[0, 0], [0, 0], [1, 0], [0, 1]], dtype=bool),
        sign=np.zeros((4, 1), dtype=bool),
        kind=np.array([ROTATION, ROTATION, MEASUREMENT, MEASUREMENT], dtype=np.uint8),
        angle=np.array([np.pi / 4, np.pi / 4, 0.0, 0.0], dtype=np.float64),
        slot=np.array([-1, -1, 0, 1], dtype=np.int32),
    )
    scheduled_gh = schedule(
        ops_greedy_hold, defer=False, observables=np.array([False, True])
    )
    assert sv_schedule.observables_after_detectors(
        ops_greedy_hold, scheduled_gh.order, np.array([False, True])
    )
