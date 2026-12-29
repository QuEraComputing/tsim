import pytest
import stim

from tsim.noise.dem import get_detector_error_model


def test_get_detector_error_model():
    c_with_nondet_obs = stim.Circuit("""
        RX 6
        S 6
        H 6
        R 0 1 2 3 4 5
        SQRT_Y_DAG 0 1 2 3 4 5
        CZ 1 2 3 4 5 6
        SQRT_Y 6
        CZ 0 3 2 5 4 6
        DEPOLARIZE2(0.01) 0 3 2 5 4 6
        SQRT_Y 2 3 4 5 6
        DEPOLARIZE1(0.01) 0 1 2 3 4 5 6
        CZ 0 1 2 3 4 5
        DEPOLARIZE2(0.01) 0 1 2 3 4 5
        SQRT_Y 1 2 4
        M 0 1 2
        OBSERVABLE_INCLUDE(0) rec[-3]
        M 3 4 5 6
        DETECTOR rec[-7] rec[-6] rec[-5] rec[-4]
        DETECTOR rec[-6] rec[-5] rec[-3] rec[-2]
        DETECTOR rec[-5] rec[-4] rec[-3] rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-6] rec[-2]
        """)

    c = stim.Circuit("""
        R 0 1 2 3 4 5
        SQRT_Y_DAG 0 1 2 3 4 5
        CZ 1 2 3 4 5 6
        SQRT_Y 6
        CZ 0 3 2 5 4 6
        DEPOLARIZE2(0.01) 0 3 2 5 4 6
        SQRT_Y 2 3 4 5 6
        DEPOLARIZE1(0.01) 0 1 2 3 4 5 6
        CZ 0 1 2 3 4 5
        DEPOLARIZE2(0.01) 0 1 2 3 4 5
        SQRT_Y 1 2 4
        M 0 1 2
        OBSERVABLE_INCLUDE(0) rec[-3]
        M 3 4 5 6
        DETECTOR rec[-7] rec[-6] rec[-5] rec[-4]
        DETECTOR rec[-6] rec[-5] rec[-3] rec[-2]
        DETECTOR rec[-5] rec[-4] rec[-3] rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-6] rec[-2]
        """)

    dem = get_detector_error_model(c_with_nondet_obs)
    dem2 = c.detector_error_model()
    assert dem.approx_equals(dem2, atol=1e-12)


def test_get_detector_error_model_with_gauge_detectors():
    c = stim.Circuit("""
        R 0 1
        H 0
        CNOT 0 1
        H 1
        X_ERROR(0.01) 0
        M 0 1
        OBSERVABLE_INCLUDE(0) rec[-1] rec[-2]
        DETECTOR rec[-2]
        """)
    # Gauge errors that only trigger observables (error(0.5) L0) are removed,
    # but gauge errors that trigger detectors (error(0.5) D0) are kept.
    assert get_detector_error_model(c).approx_equals(
        stim.DetectorErrorModel("error(0.5) D0\n error(0.01) D0 L0"),
        atol=1e-12,
    )


def test_get_detector_error_model_no_errors():
    c = stim.Circuit("""
        R 0 1
        M 0 1
        OBSERVABLE_INCLUDE(0) rec[-1]
        """)
    assert str(get_detector_error_model(c)) == "logical_observable L0"

    c = stim.Circuit("""
        R 0 1
        M 0 1
        DETECTOR rec[-1]
        """)
    assert str(get_detector_error_model(c)) == "detector D0"

    c = stim.Circuit("""
        R 0 1
        M 0 1
        OBSERVABLE_INCLUDE(0) rec[-1]
        OBSERVABLE_INCLUDE(1) rec[-1]
        """)
    assert (
        str(get_detector_error_model(c))
        == "logical_observable L0\nlogical_observable L1"
    )


def test_get_detector_error_model_with_logical_observables():
    """Distance-1 circuit with a non-deterministic observable preserves the logical error."""
    c = stim.Circuit("""
        R 0
        H 0
        X_ERROR(0.01) 0
        M 0
        OBSERVABLE_INCLUDE(0) rec[-1]
        """)
    dem = get_detector_error_model(c)
    assert dem.approx_equals(stim.DetectorErrorModel("error(0.01) L0"), atol=1e-12)


def test_get_detector_error_model_with_mpp_single_product():
    """Test that a single MPP product is correctly counted as 1 measurement."""
    # MPP X0*X1*X2 measures a single Pauli product and produces exactly 1 measurement
    c = stim.Circuit("""
        R 0 1 2
        H 0 1 2
        X_ERROR(0.01) 0
        MPP X0*X1*X2
        OBSERVABLE_INCLUDE(0) rec[-1]
        M 0
        DETECTOR rec[-1] rec[-2]
        """)
    dem = get_detector_error_model(c)
    assert dem.num_detectors == 1
    assert dem.num_observables == 1
    assert "D0" in str(dem)
    assert "L0" in str(dem)


def test_get_detector_error_model_with_mpp_multiple_products():
    """Test that MPP with multiple products produces one measurement per product.

    MPP X0*X1 Z2*Z3 Y4 produces 3 measurements (one per space-separated product).
    """
    c = stim.Circuit("""
        R 0 1 2 3 4
        H 0 1 2 3 4
        X_ERROR(0.01) 0
        MPP X0*X1 Z2*Z3 Y4
        OBSERVABLE_INCLUDE(0) rec[-3]
        M 0
        DETECTOR rec[-1] rec[-4]
        """)
    dem = get_detector_error_model(c)
    # rec[-3] refers to the first MPP product (X0*X1) since MPP produces 3 measurements
    # and then M produces 1, so rec[-4] is X0*X1, rec[-3] is Z2*Z3, rec[-2] is Y4, rec[-1] is M
    assert dem.num_detectors == 1
    assert dem.num_observables == 1


def test_get_detector_error_model_with_multiple_mpp_instructions():
    """Test multiple separate MPP instructions with OBSERVABLE_INCLUDE between them."""
    c = stim.Circuit("""
        R 0 1 2 3
        H 0 1 2 3
        X_ERROR(0.01) 0
        MPP X0*X1
        OBSERVABLE_INCLUDE(0) rec[-1]
        MPP X2*X3
        DETECTOR rec[-1] rec[-2]
        """)
    dem = get_detector_error_model(c)
    assert dem.num_detectors == 1
    assert dem.num_observables == 1


@pytest.mark.parametrize("pair_name", ["MXX", "MYY", "MZZ"])
def test_get_detector_error_model_with_pair_measurement(pair_name):
    """Pair measurements MXX/MYY/MZZ add 1 record per qubit pair; the rec
    indices of preceding OBSERVABLE_INCLUDE instructions must shift accordingly.
    """
    c = stim.Circuit(f"""
        R 0 1
        X_ERROR(0.1) 0
        M 0
        OBSERVABLE_INCLUDE(0) rec[-1]
        {pair_name} 0 1
        DETECTOR rec[-1]
        """)
    expected = c.detector_error_model(allow_gauge_detectors=True)
    assert get_detector_error_model(c).approx_equals(expected, atol=1e-12)


def test_get_detector_error_model_with_pair_measurement_multi():
    """Multiple pairs in a single MXX instruction add multiple records."""
    c = stim.Circuit("""
        R 0 1 2 3
        X_ERROR(0.1) 0
        M 0
        OBSERVABLE_INCLUDE(0) rec[-1]
        MXX 0 1 2 3
        DETECTOR rec[-1]
        DETECTOR rec[-2]
        """)
    expected = c.detector_error_model(allow_gauge_detectors=True)
    assert get_detector_error_model(c).approx_equals(expected, atol=1e-12)


def test_get_detector_error_model_with_mpad():
    """MPAD writes one record per target; OBSERVABLE_INCLUDE rec indices must shift."""
    c = stim.Circuit("""
        R 0
        X_ERROR(0.1) 0
        M 0
        OBSERVABLE_INCLUDE(0) rec[-1]
        MPAD 0
        DETECTOR rec[-1]
        """)
    expected = c.detector_error_model(allow_gauge_detectors=True)
    assert get_detector_error_model(c).approx_equals(expected, atol=1e-12)


def test_get_detector_error_model_with_mrz():
    """MRZ appends one record per target; OBSERVABLE_INCLUDE rec indices must shift."""
    c = stim.Circuit("""
        R 0 1
        X_ERROR(0.1) 0
        M 0
        OBSERVABLE_INCLUDE(0) rec[-1]
        MRZ 1
        DETECTOR rec[-1]
        """)
    expected = c.detector_error_model(allow_gauge_detectors=True)
    assert get_detector_error_model(c).approx_equals(expected, atol=1e-12)


def test_get_detector_error_model_with_heralded_erase():
    """HERALDED_ERASE appends one record per target; rec indices must shift."""
    c = stim.Circuit("""
        R 0 1 2
        X_ERROR(0.1) 0
        M 0
        OBSERVABLE_INCLUDE(0) rec[-1]
        HERALDED_ERASE(0.05) 1 2
        DETECTOR rec[-1]
        DETECTOR rec[-2]
        """)
    expected = c.detector_error_model(
        allow_gauge_detectors=True, approximate_disjoint_errors=True
    )
    assert get_detector_error_model(c, approximate_disjoint_errors=True).approx_equals(
        expected, atol=1e-12
    )


def test_get_detector_error_model_with_heralded_pauli_channel_1():
    """HERALDED_PAULI_CHANNEL_1 appends one record per target; rec indices must shift."""
    c = stim.Circuit("""
        R 0 1 2
        X_ERROR(0.1) 0
        M 0
        OBSERVABLE_INCLUDE(0) rec[-1]
        HERALDED_PAULI_CHANNEL_1(0.01, 0.02, 0.03, 0.04) 1 2
        DETECTOR rec[-1]
        DETECTOR rec[-2]
        """)
    expected = c.detector_error_model(
        allow_gauge_detectors=True, approximate_disjoint_errors=True
    )
    assert get_detector_error_model(c, approximate_disjoint_errors=True).approx_equals(
        expected, atol=1e-12
    )


def test_get_detector_error_model_mpp_measurement_counting():
    """Untouched non-deterministic MPP observable Z2*Z3 is preserved in the DEM."""
    c = stim.Circuit("""
        R 0 1 2 3
        H 0 1 2 3
        Z_ERROR(0.01) 0
        MPP Z0*Z1 Z2*Z3
        M 0 1
        OBSERVABLE_INCLUDE(0) rec[-3]
        DETECTOR rec[-4] rec[-2] rec[-1]
        """)
    dem = get_detector_error_model(c)
    assert dem.num_detectors == 1
    assert dem.num_observables == 1
    assert dem.approx_equals(
        stim.DetectorErrorModel("detector D0\nlogical_observable L0"),
        atol=1e-12,
    )


def _errors(dem: stim.DetectorErrorModel) -> list[tuple[float, list[stim.DemTarget]]]:
    """The probability and targets of each error in the flattened model."""
    errors = []
    for instruction in dem.flattened():
        if isinstance(instruction, stim.DemInstruction) and instruction.type == "error":
            targets = [
                t for t in instruction.targets_copy() if isinstance(t, stim.DemTarget)
            ]
            errors.append((instruction.args_copy()[0], targets))
    return errors


def _merged_mechanisms(dem: stim.DetectorErrorModel) -> dict[frozenset, float]:
    """Each error's full effect (its components XORed), equal effects merged."""
    merged: dict[frozenset, float] = {}
    for p, targets in _errors(dem):
        effect: set[tuple[bool, int]] = set()
        for t in targets:
            if not t.is_separator():
                effect ^= {(t.is_logical_observable_id(), t.val)}
        key = frozenset(effect)
        q = merged.get(key, 0.0)
        merged[key] = p + q - 2 * p * q
    return merged


def test_get_detector_error_model_decompose_errors():
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=3,
        rounds=2,
        after_clifford_depolarization=0.001,
    )
    dem = get_detector_error_model(c, decompose_errors=True)

    # Every component is graphlike, and some mechanism was actually split.
    components = []
    for _, targets in _errors(dem):
        component: list[stim.DemTarget] = []
        for t in [*targets, stim.target_separator()]:
            if t.is_separator():
                components.append(component)
                component = []
            else:
                component.append(t)
    assert all(sum(t.is_relative_detector_id() for t in k) <= 2 for k in components)
    assert any(t.is_separator() for _, targets in _errors(dem) for t in targets)

    # Recombining the components gives back the undecomposed model exactly.
    decomposed = _merged_mechanisms(dem)
    undecomposed = _merged_mechanisms(get_detector_error_model(c))
    assert decomposed.keys() == undecomposed.keys()
    for key, p in undecomposed.items():
        assert decomposed[key] == pytest.approx(p, abs=1e-12)

    # It is Stim's own decomposition.
    assert dem == c.detector_error_model(decompose_errors=True)


def test_get_detector_error_model_decompose_errors_keeps_observable_edges():
    # An error flipping two detectors and an observable is already graphlike.
    # With the observable turned into a detector it would have three symptoms
    # and, with nothing to split it against, fail to decompose.
    c = stim.Circuit("""
        R 0 1 2 3
        X_ERROR(0.1) 0
        CX 0 1 0 2 0 3
        M 1 2 3
        DETECTOR rec[-3]
        DETECTOR rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
        """)
    dem = get_detector_error_model(c, decompose_errors=True)
    assert dem.approx_equals(stim.DetectorErrorModel("error(0.1) D0 D1 L0"), atol=1e-12)


def test_get_detector_error_model_decompose_errors_needs_deterministic_observables():
    c = stim.Circuit("""
        R 0 1
        H 0
        X_ERROR(0.1) 1
        M 0 1
        DETECTOR rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-2]
        """)
    with pytest.raises(ValueError, match="non-deterministic observables"):
        get_detector_error_model(c, decompose_errors=True)


def test_get_detector_error_model_nondeterministic_observable_untouched():
    """Issue #269: untouched non-deterministic observables must not raise ValueError."""
    # Noiseless random observable.
    c1 = stim.Circuit("H 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]")
    dem1 = get_detector_error_model(c1)
    assert dem1.num_observables == 1
    assert str(dem1) == "logical_observable L0"

    # Noise elsewhere in the circuit that does not flip L0.
    c2 = stim.Circuit(
        "H 0\nX_ERROR(0.01) 1\nM 0 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]"
    )
    dem2 = get_detector_error_model(c2)
    assert dem2.num_detectors == 1
    assert dem2.num_observables == 1
    assert dem2.approx_equals(
        stim.DetectorErrorModel("error(0.01) D0\nlogical_observable L0"),
        atol=1e-12,
    )


def test_get_detector_error_model_t_gadget_observable_attribution():
    """Issue #269 comment: two non-deterministic observables must not misattribute flips."""
    from tsim import Circuit

    program = """
        RX 0 2
        Z_ERROR(0.1) 0
        R 1
        H 1
        T 1
        CX 0 1 2 1
        M 1
        OBSERVABLE_INCLUDE(0) rec[-1]
        Z_ERROR(0.01) 0
        MX 0 2
        DETECTOR rec[-1] rec[-2]
        OBSERVABLE_INCLUDE(1) rec[-2]
    """
    circuit = Circuit(program)
    dem = circuit.detector_error_model()
    expected_p = 0.1 + 0.01 - 2 * 0.1 * 0.01
    assert dem.num_detectors == 1
    assert dem.num_observables == 2
    assert dem.approx_equals(
        stim.DetectorErrorModel(f"error({expected_p}) D0 L1\nlogical_observable L0"),
        atol=1e-12,
    )


def test_get_detector_error_model_solo_nondet_obs_before_reset():
    """Error before a reset that randomizes a single observable still records the flip."""
    c = stim.Circuit("""
        RX 0 2
        Z_ERROR(0.1) 0
        R 1
        H 1
        S 1
        CX 0 1 2 1
        M 1
        MX 0 2
        DETECTOR rec[-1] rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-2]
        """)
    dem = get_detector_error_model(c)
    assert dem.approx_equals(stim.DetectorErrorModel("error(0.1) D0 L0"), atol=1e-12)


def test_get_detector_error_model_sparse_nondeterministic_observables():
    """Sparse non-deterministic observable indices keep exact num_observables."""
    c = stim.Circuit("""
        H 0 1 2
        X_ERROR(0.05) 1
        M 0 1 2
        OBSERVABLE_INCLUDE(0) rec[-3]
        OBSERVABLE_INCLUDE(2) rec[-2]
        OBSERVABLE_INCLUDE(4) rec[-1]
        """)
    dem = get_detector_error_model(c)
    assert dem.num_observables == 5
    assert dem.approx_equals(
        stim.DetectorErrorModel(
            "error(0.05) L2\nlogical_observable L0\nlogical_observable L4"
        ),
        atol=1e-12,
    )


def test_get_detector_error_model_nondet_obs_preserves_coords_and_repeat():
    """Detector coordinates and SHIFT_COORDS are preserved with non-deterministic observables."""
    c = stim.Circuit("""
        H 2
        R 0 1
        REPEAT 2 {
            X_ERROR(0.02) 0
            M 0
            DETECTOR(1, 2) rec[-1]
            SHIFT_COORDS(0, 10)
            R 0
        }
        M 2
        OBSERVABLE_INCLUDE(0) rec[-1]
        """)
    dem = get_detector_error_model(c)
    assert dem.num_detectors == 2
    assert dem.num_observables == 1
    assert dem.approx_equals(
        stim.DetectorErrorModel("""
            error(0.02) D0
            error(0.02) D1
            detector(1, 2) D0
            detector(1, 12) D1
            logical_observable L0
            """),
        atol=1e-12,
    )


def test_get_detector_error_model_nondet_obs_all_noise_channels():
    """Exact equivalence to Stim across every noise channel on the forward-propagation path."""
    from tsim.noise.dem import _dem_with_nondeterministic_observables

    # Fully deterministic circuit exercising every Stim noise channel type.
    det_circuit = stim.Circuit("""
        R 0 1 2 3 4 7 8
        RX 5 6
        H 0 1
        CX 0 2 1 3
        X_ERROR(0.01) 0
        Y_ERROR(0.02) 1
        Z_ERROR(0.03) 2
        I_ERROR(0.1) 0
        II_ERROR(0.1) 0 1
        DEPOLARIZE1(0.09) 0
        DEPOLARIZE2(0.075) 0 1
        PAULI_CHANNEL_1(0.01, 0.02, 0.03) 2
        PAULI_CHANNEL_1(0.01, 0.02, 0.0) 3
        PAULI_CHANNEL_2(0.001, 0.002, 0.003, 0.004, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.005) 0 1
        E(0.04) X0 Z1
        ELSE_CORRELATED_ERROR(0.05) Y2
        HERALDED_ERASE(0.04) 4
        DETECTOR rec[-1]
        HERALDED_PAULI_CHANNEL_1(0.005, 0.01, 0.015, 0.02) 4
        DETECTOR rec[-1]
        Z_ERROR(0.02) 5
        X_ERROR(0.015) 7
        CX 0 2 1 3
        H 0 1
        M(0.01) 0 !1
        MR(0.02) 2
        M(0.015) 3 4
        MXX(0.03) 5 6
        MPP(0.025) X5*X6 !Z7*Z8
        DETECTOR rec[-8]
        DETECTOR rec[-7]
        DETECTOR rec[-6]
        DETECTOR rec[-5]
        DETECTOR rec[-4]
        DETECTOR rec[-3]
        DETECTOR rec[-2]
        DETECTOR rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-8]
        OBSERVABLE_INCLUDE(1) rec[-2]
        """)

    expected = det_circuit.detector_error_model(
        approximate_disjoint_errors=True,
        flatten_loops=True,
    )
    actual = _dem_with_nondeterministic_observables(
        det_circuit,
        approximate_disjoint_errors=True,
    )
    assert actual.approx_equals(expected, atol=1e-12)


def test_get_detector_error_model_nondet_obs_disjoint_validation():
    """approximate_disjoint_errors and over-mixing validation still hold on fallback path."""
    c_pc1 = stim.Circuit("""
        H 1
        R 0
        PAULI_CHANNEL_1(0.01, 0.02, 0.0) 0
        M 0 1
        DETECTOR rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
        """)
    with pytest.raises(ValueError, match="approximate_disjoint_errors"):
        get_detector_error_model(c_pc1, approximate_disjoint_errors=False)
    with pytest.raises(ValueError, match="threshold"):
        get_detector_error_model(c_pc1, approximate_disjoint_errors=0.015)
    dem_ok = get_detector_error_model(c_pc1, approximate_disjoint_errors=0.05)
    assert dem_ok.approx_equals(
        stim.DetectorErrorModel("error(0.03) D0\nlogical_observable L0"),
        atol=1e-12,
    )

    c_overmix = stim.Circuit("""
        H 1
        R 0
        DEPOLARIZE1(0.8) 0
        M 0 1
        DETECTOR rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
        """)
    with pytest.raises(ValueError, match="over-mixing DEPOLARIZE1"):
        get_detector_error_model(c_overmix)


def test_get_detector_error_model_nondet_obs_classical_feedback():
    """Classical feedback (CX rec[-1] q) propagates measurement flips accurately."""
    c = stim.Circuit("""
        H 1
        R 0
        M(0.05) 0
        CX rec[-1] 1
        M 1
        DETECTOR rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
        """)
    dem = get_detector_error_model(c)
    assert dem.approx_equals(stim.DetectorErrorModel("error(0.05) D0 L0"), atol=1e-12)
