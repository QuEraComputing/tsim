import re
from collections.abc import Mapping
from test.helpers.gate_matrices import H
from test.helpers.tensors import channel, doubled
from typing import Literal
from unittest.mock import patch

import numpy as np
import pytest
import stim
import zxparam
from zxparam.viz.layout import compute_positions

from tsim.circuit import Circuit


@pytest.mark.parametrize(
    "stim_gate",
    [
        "QUBIT_COORDS(0, 0)",
        # Pauli gates
        "I",
        "I_ERROR",
        "X",
        "Y",
        "Z",
        # Single-qubit Clifford gates
        "C_NXYZ",
        "C_NZYX",
        "C_XNYZ",
        "C_XYNZ",
        "C_XYZ",
        "C_ZNYX",
        "C_ZYNX",
        "C_ZYX",
        "H",
        "H_NXY",
        "H_NXZ",
        "H_NYZ",
        "H_XY",
        "H_XZ",
        "H_YZ",
        "S",
        "SQRT_X",
        "SQRT_X_DAG",
        "SQRT_Y",
        "SQRT_Y_DAG",
        "SQRT_Z",
        "SQRT_Z_DAG",
        "S_DAG",
    ],
)
def test_single_qubit_gate(stim_gate: str):
    c = Circuit(f"{stim_gate} 0")
    stim_c = stim.Circuit(f"{stim_gate} 0")
    stim_c_matrix = stim_c.to_tableau().to_unitary_matrix(endian="big")
    np.testing.assert_allclose(
        c.to_tensor(), doubled(np.asarray(stim_c_matrix)), atol=1e-9
    )


def test_t_gate():
    c = Circuit("S[T] 0")
    t_matrix = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]])
    np.testing.assert_allclose(c.to_tensor(), doubled(t_matrix), atol=1e-9)


def test_t_gate_shorthand():
    """Test that T shorthand is equivalent to S[T]."""
    c1 = Circuit("T 0")
    c2 = Circuit("S[T] 0")
    assert c1._stim_circ == c2._stim_circ


def test_t_dag_gate():
    c = Circuit("S_DAG[T] 0")
    t_dag_matrix = np.array([[1, 0], [0, np.exp(-1j * np.pi / 4)]])
    np.testing.assert_allclose(c.to_tensor(), doubled(t_dag_matrix), atol=1e-9)


def test_t_dag_gate_shorthand():
    """Test that T_DAG shorthand is equivalent to S_DAG[T]."""
    c1 = Circuit("T_DAG 0")
    c2 = Circuit("S_DAG[T] 0")
    assert c1._stim_circ == c2._stim_circ


def test_tpp_shorthand():
    """Test that TPP shorthand is equivalent to SPP[T]."""
    c1 = Circuit("TPP X0*Z1")
    c2 = Circuit("SPP[T] X0*Z1")
    assert c1._stim_circ == c2._stim_circ


def test_tpp_dag_shorthand():
    """Test that TPP_DAG shorthand is equivalent to SPP_DAG[T]."""
    c1 = Circuit("TPP_DAG Y0")
    c2 = Circuit("SPP_DAG[T] Y0")
    assert c1._stim_circ == c2._stim_circ


def test_tpp_append():
    """Test that circuit.append('TPP', ...) works correctly."""
    import stim

    c = Circuit()
    c.append("TPP", [stim.target_x(0), stim.target_combiner(), stim.target_z(1)])
    c2 = Circuit("TPP X0*Z1")
    assert c._stim_circ == c2._stim_circ


def test_tpp_dag_append():
    """Test that circuit.append('TPP_DAG', ...) works correctly."""
    import stim

    c = Circuit()
    c.append("TPP_DAG", [stim.target_y(0)])
    c2 = Circuit("TPP_DAG Y0")
    assert c._stim_circ == c2._stim_circ


def test_rotation_gate_shorthand():
    """Test that R_Z(angle) shorthand is converted correctly."""
    c1 = Circuit("R_Z(0.25) 0")
    c2 = Circuit("I[R_Z(theta=0.25*pi)] 0")
    assert c1._stim_circ == c2._stim_circ

    c1 = Circuit("R_X(-0.5) 0")
    c2 = Circuit("I[R_X(theta=-0.5*pi)] 0")
    assert c1._stim_circ == c2._stim_circ

    c1 = Circuit("R_Y(0.333) 0")
    c2 = Circuit("I[R_Y(theta=0.333*pi)] 0")
    assert c1._stim_circ == c2._stim_circ


@pytest.mark.parametrize(
    "program",
    ["SPP[R_X(0.1)] X0", "SPP_DAG[U3(theta=0.1*pi, phi=0*pi, lambda=0*pi)] Z0"],
)
def test_non_r_pauli_parametric_tag_on_spp_raises(program):
    with pytest.raises(ValueError, match="is not supported on SPP"):
        Circuit(program).to_tensor()


@pytest.mark.parametrize(
    "stim_program, shorthand",
    [
        ("I[R_X(theta=0.1*pi)] 0", "R_X(0.1) 0"),
        (
            "I[U3(theta=0.3*pi, phi=0.24*pi, lambda=0.49*pi)] 0",
            "U3(0.3, 0.24, 0.49) 0",
        ),
        ("SPP[R_PAULI(theta=0.1*pi)] X0*Y1", "R_PAULI(0.1) X0*Y1"),
    ],
)
def test_legacy_tag_from_stim_matches_shorthand(stim_program, shorthand):
    c1 = Circuit.from_stim_program(stim.Circuit(stim_program))
    c2 = Circuit(shorthand)
    assert c1 == c2
    np.testing.assert_allclose(c1.to_tensor(), c2.to_tensor(), atol=1e-12)
    np.testing.assert_allclose(
        c1.inverse().to_tensor(), c2.inverse().to_tensor(), atol=1e-12
    )


def test_u3_gate_shorthand():
    """Test that U3(theta, phi, lambda) shorthand is converted correctly."""
    c1 = Circuit("U3(0.3, 0.24, 0.49) 0")
    c2 = Circuit("I[U3(theta=0.3*pi, phi=0.24*pi, lambda=0.49*pi)] 0")
    assert c1._stim_circ == c2._stim_circ


def test_ccz_ccx_shorthand_and_append():
    """Test that CCZ/CCX shorthand matches append behavior."""
    c1 = Circuit("CCZ 0 1 2\nCCX 0 1 2")

    c2 = Circuit()
    c2.append("CCZ", [0, 1, 2])
    c2.append("CCX", [0, 1, 2])

    assert c1._stim_circ == c2._stim_circ


def test_tagged_ccx_shorthand_expands_with_tags():
    c = Circuit("""
        X 0
        CCX[tag] 0 1 2
        M 2
        """)
    assert str(c) == "\n".join(
        [
            "X 0",
            "H[tag] 2",
            "CX[tag] 1 2",
            "T_DAG[tag] 2",
            "CX[tag] 0 2",
            "T[tag] 2",
            "CX[tag] 1 2",
            "T_DAG[tag] 2",
            "CX[tag] 0 2",
            "T[tag] 1 2",
            "CX[tag] 0 1",
            "T[tag] 0",
            "T_DAG[tag] 1",
            "CX[tag] 0 1",
            "H[tag] 2",
            "M 2",
        ]
    )


def test_tagged_controlled_gate_append_matches_shorthand():
    c1 = Circuit("CCZ[tag] 0 1 2\nCCX[tag] 0 1 2")

    c2 = Circuit()
    c2.append("CCZ", [0, 1, 2], tag="tag")
    c2.append("CCX", [0, 1, 2], tag="tag")

    assert c1._stim_circ == c2._stim_circ


def test_cs_shorthand_and_append():
    c1 = Circuit("CS 0 1 2 3\nCS_DAG[tag] 1 0")

    c2 = Circuit()
    c2.append("CS", [0, 1, 2, 3])
    c2.append("CS_DAG", [1, 0], tag="tag")

    assert c1._stim_circ == c2._stim_circ
    assert Circuit(str(c1)) == c1


_CS = np.diag([1, 1, 1, 1j])
_CS_DAG = np.diag([1, 1, 1, -1j])


@pytest.mark.parametrize("tag", ["", "[tag]"])
@pytest.mark.parametrize("gate, matrix", [("CS", _CS), ("CS_DAG", _CS_DAG)])
def test_cs_gate_matrix(gate, tag, matrix):
    np.testing.assert_allclose(
        Circuit(f"{gate}{tag} 0 1").to_tensor(), doubled(matrix), atol=1e-9
    )


def test_cs_samples_phase_kickback():
    # CS² = CZ, and H·CZ·H on the target is a CNOT, so qubit 1 flips.
    c = Circuit("X 0\nH 1\nCS 0 1\nCS 0 1\nH 1\nM 0 1")
    samples = c.compile_sampler(seed=0).sample(100)
    assert np.all(samples == [True, True])


_CCZ = np.diag([1, 1, 1, 1, 1, 1, 1, -1]).astype(complex)
_CCX = np.eye(8)[[0, 1, 2, 3, 4, 5, 7, 6]].astype(complex)


@pytest.mark.parametrize("tag", ["", "[tag]"])
@pytest.mark.parametrize("gate, matrix", [("CCZ", _CCZ), ("CCX", _CCX)])
def test_toffoli_family_gate_matrix(gate, tag, matrix):
    np.testing.assert_allclose(
        Circuit(f"{gate}{tag} 0 1 2").to_tensor(), doubled(matrix), atol=1e-9
    )


@pytest.mark.parametrize(
    "stim_gate",
    [
        "CNOT",
        "CX",
        "CXSWAP",
        "CY",
        "CZ",
        "CZSWAP",
        "ISWAP",
        "ISWAP_DAG",
        "SQRT_XX",
        "SQRT_XX_DAG",
        "SQRT_YY",
        "SQRT_YY_DAG",
        "SQRT_ZZ",
        "SQRT_ZZ_DAG",
        "SWAP",
        "SWAPCX",
        "SWAPCZ",
        "XCX",
        "XCY",
        "XCZ",
        "YCX",
        "YCY",
        "YCZ",
        "ZCX",
        "ZCY",
        "ZCZ",
        "II",
        "II_ERROR",
    ],
)
def test_two_qubit_gate(stim_gate: str):
    c = Circuit(f"{stim_gate} 0 1")
    stim_c = stim.Circuit(f"{stim_gate} 0 1")
    stim_c_matrix = stim_c.to_tableau().to_unitary_matrix(endian="big")
    np.testing.assert_allclose(
        c.to_tensor(), doubled(np.asarray(stim_c_matrix)), atol=1e-9
    )


@pytest.mark.parametrize("gate", ["R_XX", "R_YY", "R_ZZ"])
@pytest.mark.parametrize("alpha", [0.0, 1.0, 2.0, 3.0])
def test_pauli_rotation_clifford_matches_stim(gate: str, alpha: float):
    """At Clifford angles, R_XX/R_YY/R_ZZ match Stim's reference Clifford gate.

    R_PP(alpha) = exp(-i alpha pi/2 PP) is Clifford for integer alpha: identity for
    even alpha, and the Pauli pair PP for odd alpha (both up to global phase).
    """
    pauli = gate[2]
    stim_program = "I 0\nI 1" if alpha % 2 == 0 else f"{pauli} 0\n{pauli} 1"
    c = Circuit(f"{gate}({alpha}) 0 1")
    stim_matrix = (
        stim.Circuit(stim_program).to_tableau().to_unitary_matrix(endian="big")
    )
    np.testing.assert_allclose(
        c.to_tensor(), doubled(np.asarray(stim_matrix)), atol=1e-9
    )


def test_num_measurements():
    c = Circuit()
    assert c.num_measurements == 0

    c = Circuit("M 0")
    assert c.num_measurements == 1

    c = Circuit("M 0 1 2")
    assert c.num_measurements == 3


def test_num_detectors():
    c = Circuit()
    assert c.num_detectors == 0

    c = Circuit("M 0\nDETECTOR rec[-1]")
    assert c.num_detectors == 1

    c = Circuit("M 0 1\nDETECTOR rec[-1]\nDETECTOR rec[-2]")
    assert c.num_detectors == 2


def test_num_observables():
    c = Circuit("M 0")
    assert c.num_observables == 0

    c = Circuit("M 0 1\nOBSERVABLE_INCLUDE(0) rec[-1]")
    assert c.num_observables == 1

    c = Circuit("M 0 1\nOBSERVABLE_INCLUDE(0) rec[-1]\nOBSERVABLE_INCLUDE(2) rec[-2]")
    assert c.num_observables == 3

    c = Circuit(
        "M 0 1 2\n"
        "OBSERVABLE_INCLUDE(0) rec[-1]\n"
        "OBSERVABLE_INCLUDE(2) rec[-2]\n"
        "OBSERVABLE_INCLUDE(5) rec[-1] rec[-2]"
    )
    assert c.num_observables == 6


def test_num_qubits():
    c = Circuit()
    assert c.num_qubits == 0

    c = Circuit("H 0")
    assert c.num_qubits == 1

    c = Circuit("H 0\nX 5")
    assert c.num_qubits == 6

    c = Circuit("H 0\nX 5\nCNOT 2 3")
    assert c.num_qubits == 6


def test_from_stim_program():
    stim_circ = stim.Circuit("H 0\nCNOT 0 1\nM 0 1")
    c = Circuit.from_stim_program(stim_circ)
    assert c._stim_circ == stim_circ


def test_constructor_accepts_stim_circuit():
    stim_circ = stim.Circuit("H 0\nCNOT 0 1\nM 0 1")
    c = Circuit(stim_circ)
    assert c == Circuit.from_stim_program(stim_circ)
    c.append("X", [0])
    assert stim_circ == stim.Circuit("H 0\nCNOT 0 1\nM 0 1")


def test_constructor_accepts_circuit():
    c1 = Circuit("H 0\nT 0\nM 0")
    c2 = Circuit(c1)
    assert c1 == c2
    c2.append("X", [0])
    assert c1 != c2


def test_constructor_rejects_other_types():
    with pytest.raises(TypeError, match="got int"):
        Circuit(3)  # type: ignore[arg-type]


def test_from_stim_program_text():
    c = Circuit("H 0\nCNOT 0 1\nM 0 1")
    assert c._stim_circ == stim.Circuit("H 0\nCNOT 0 1\nM 0 1")


def test_circuit_copy():
    c1 = Circuit("H 0\nCNOT 0 1")
    c2 = c1.copy()
    assert c1 == c2
    assert c1 is not c2


def test_circuit_add():
    c1 = Circuit("H 0")
    c2 = Circuit("CNOT 0 1")
    c3 = c1 + c2
    assert c3._stim_circ == c1._stim_circ + c2._stim_circ


def test_circuit_iadd():
    c1 = Circuit("H 0")
    c2 = Circuit("CNOT 0 1")

    c1_stim = c1._stim_circ.copy()
    c2_stim = c2._stim_circ.copy()

    c1 += c2
    assert c1._stim_circ == c1_stim + c2_stim


def test_circuit_mul():
    c1 = Circuit("H 0")
    c1_stim = c1._stim_circ.copy()
    c2 = c1 * 3
    assert c2._stim_circ == c1_stim * 3


def test_circuit_without_noise():
    c = Circuit("H 0\nDEPOLARIZE1(0.01) 0\nM 0")
    c_clean = c.without_noise()
    assert c_clean._stim_circ == c._stim_circ.without_noise()


def test_circuit_without_annotations():
    c = Circuit("H 0\nOBSERVABLE_INCLUDE(0) rec[-1]\nDETECTOR rec[-1]\nM 0")
    c_clean = c.without_annotations()
    assert c_clean._stim_circ == stim.Circuit("H 0\nM 0")


def test_without_annotations_repeat_block():
    c = Circuit("H 0")
    block = stim.CircuitRepeatBlock(
        3, stim.Circuit("CNOT 0 1\nM 0\nDETECTOR rec[-1]\nM 0")
    )
    c.append(block)
    c.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], 0)

    c_clean = c.without_annotations()
    # structure should be preserved
    assert len(c_clean) == 2
    inst = c_clean[1]
    assert isinstance(inst, stim.CircuitRepeatBlock)
    assert inst.repeat_count == 3
    # annotations should be stripped inside the repeat block too
    assert c_clean.flattened() == c.flattened().without_annotations()


def test_circuit_eq():
    c1 = Circuit("H 0")
    c2 = Circuit("H 0")
    c3 = Circuit("X 0")
    assert c1 == c2
    assert c1 != c3


def test_from_file_preprocesses_shorthand(tmp_path):
    path = tmp_path / "prog.stim"
    path.write_text("T 0\nT_DAG 1\nR_Z(0.25) 0\n", encoding="utf-8")

    loaded = Circuit.from_file(path)
    expected = Circuit("T 0\nT_DAG 1\nR_Z(0.25) 0\n")

    assert loaded._stim_circ == expected._stim_circ


def test_append_from_stim_program_text():
    c = Circuit("H 0")
    c.append_from_stim_program_text("CNOT 0 1\nM 0 1")
    expected = Circuit("H 0\nCNOT 0 1\nM 0 1")
    assert c == expected


def test_append_from_stim_program_text_t_gate():
    c = Circuit("H 0")
    c.append_from_stim_program_text("T 0")
    expected = Circuit("H 0\nT 0")
    assert c._stim_circ == expected._stim_circ


def test_append_from_stim_program_text_empty():
    c = Circuit("H 0")
    c.append_from_stim_program_text("")
    expected = Circuit("H 0")
    assert c == expected


def test_circuit_repr():
    """Test that __repr__ returns a string that can recreate the circuit."""
    c = Circuit("H 0\nCNOT 0 1")
    repr_str = repr(c)
    assert repr_str.startswith("tsim.Circuit('''")
    assert repr_str.endswith("''')")
    # The repr should contain the circuit content
    assert "H 0" in repr_str


def test_circuit_str():
    c = Circuit("H 0\nCNOT 0 1")
    str_repr = str(c)
    assert "H 0" in str_repr
    assert "CX 0 1" in str_repr or "CNOT 0 1" in str_repr


def test_circuit_str_empty():
    c = Circuit()
    assert str(c) == ""


def test_circuit_len_empty():
    """Test length of empty circuit."""
    c = Circuit()
    assert len(c) == 0


def test_circuit_len():
    """Test length of circuit with instructions."""
    c = Circuit("H 0\nCNOT 0 1\nM 0 1")
    assert len(c) == 3


def test_circuit_imul():
    """Test in-place multiplication."""
    c = Circuit("H 0")
    c *= 3
    assert c.flattened() == Circuit("H 0\nH 0\nH 0")


def test_circuit_imul_zero():
    """Test in-place multiplication by zero."""
    c = Circuit("H 0")
    c *= 0
    assert len(c) == 0


def test_circuit_rmul():
    """Test right multiplication (n * circuit)."""
    c = Circuit("H 0")
    result = 3 * c
    assert result.flattened() == Circuit("H 0\nH 0\nH 0")


def test_circuit_getitem_int():
    c = Circuit("H 0\nX 1\nCNOT 0 1")
    instr = c[0]
    assert isinstance(instr, stim.CircuitInstruction)
    assert instr.name == "H"


def test_get_item_type_error():
    c = Circuit("H 0\nX 1\nCNOT 0 1")
    with pytest.raises(TypeError):
        c[None]  # type: ignore


def test_circuit_getitem_negative_int():
    c = Circuit("H 0\nX 1\nCNOT 0 1")
    instr = c[-1]
    assert isinstance(instr, stim.CircuitInstruction)
    assert instr.name == "CX"


def test_circuit_getitem_slice():
    c = Circuit("H 0\nX 1\nCNOT 0 1\nM 0 1")
    sliced = c[1:3]
    assert isinstance(sliced, Circuit)
    assert len(sliced) == 2


def test_approx_equals_identical_circuits():
    c1 = Circuit("DEPOLARIZE1(0.01) 0")
    c2 = Circuit("DEPOLARIZE1(0.01) 0")
    assert c1.approx_equals(c2, atol=0.001)


def test_approx_equals_tsim_stim_circuits():
    c1 = Circuit("DEPOLARIZE1(0.01) 0")
    c2 = stim.Circuit("DEPOLARIZE1(0.01) 0")
    assert c1.approx_equals(c2, atol=0.001)


def test_approx_equals_within_tolerance():
    c1 = Circuit()
    c1._stim_circ = stim.Circuit("DEPOLARIZE1(0.010) 0")
    c2 = Circuit()
    c2._stim_circ = stim.Circuit("DEPOLARIZE1(0.011) 0")
    assert c1.approx_equals(c2, atol=0.01)


def test_approx_equals_outside_tolerance():
    c1 = Circuit()
    c1._stim_circ = stim.Circuit("DEPOLARIZE1(0.01) 0")
    c2 = Circuit()
    c2._stim_circ = stim.Circuit("DEPOLARIZE1(0.05) 0")
    assert not c1.approx_equals(c2, atol=0.001)


def test_approx_equals_with_non_circuit():
    c = Circuit("H 0")
    assert not c.approx_equals("not a circuit", atol=0.01)
    assert not c.approx_equals(42, atol=0.01)


def test_stim_circuit_property():
    """Test stim_circuit property returns a copy."""
    c = Circuit("H 0\nCNOT 0 1")
    stim_c = c.stim_circuit
    assert isinstance(stim_c, stim.Circuit)
    assert stim_c == c._stim_circ
    stim_c.append("X", [0], [])
    assert stim_c != c._stim_circ


def test_num_ticks_empty():
    c = Circuit("H 0")
    assert c.num_ticks == 0


def test_num_ticks():
    c = Circuit("H 0\nTICK\nCNOT 0 1\nTICK\nM 0")
    assert c.num_ticks == 2


def test_pop_last():
    c = Circuit("H 0\nX 1\nCNOT 0 1")
    instr = c.pop()
    assert instr.name == "CX"
    assert len(c) == 2


def test_pop_index():
    c = Circuit("H 0\nX 1\nCNOT 0 1")
    instr = c.pop(0)
    assert instr.name == "H"
    assert len(c) == 2


def test_pop_index_error():
    c = Circuit("H 0")
    with pytest.raises(IndexError):
        c.pop(5)


def test_circuit_iadd_with_stim_circuit():
    c = Circuit("H 0")
    stim_c = stim.Circuit("CNOT 0 1")
    c += stim_c
    expected = Circuit("H 0\nCNOT 0 1")
    assert c == expected


def test_circuit_add_with_stim_circuit():
    c = Circuit("H 0")
    stim_c = stim.Circuit("CNOT 0 1")
    result = c + stim_c
    expected = Circuit("H 0\nCNOT 0 1")
    assert result == expected


def test_compile_m2d_converter():
    c = Circuit("H 0\nM 0\nDETECTOR rec[-1]")
    converter = c.compile_m2d_converter()
    assert isinstance(converter, stim.CompiledMeasurementsToDetectionEventsConverter)


@pytest.mark.parametrize("skip_reference_sample", [False, True])
def test_compile_m2d_converter_clifford_rotation(skip_reference_sample):
    c = Circuit("R_X(1) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]")
    converter = c.compile_m2d_converter(skip_reference_sample=skip_reference_sample)
    events = converter.convert(
        measurements=np.array([[1], [0]], dtype=bool), append_observables=True
    )
    # R_X(1) prepares |1>, so only the second row flips relative to the reference.
    expected = [[1, 1], [0, 0]] if skip_reference_sample else [[0, 0], [1, 1]]
    np.testing.assert_array_equal(events, expected)


def test_tcount_no_t_gates():
    c = Circuit("H 0\nCNOT 0 1")
    assert c.tcount() == 0


def test_tcount_with_t_gates():
    c = Circuit("H 0\nT 0\nT 1\nT 0")
    assert c.tcount() == 3


def test_is_clifford_with_stim_gates():
    c = Circuit("H 0\nCNOT 0 1\nM 0 1\nDETECTOR rec[-1]")
    assert c.is_clifford


def test_is_clifford_with_half_pi_parametric_gates():
    c = Circuit("R_Z(0.5) 0\nR_X(-1.5) 0\nU3(0.5, -1.0, 1.5) 0")
    assert c.is_clifford


def test_is_clifford_rejects_t_gate():
    c = Circuit("T 0")
    assert not c.is_clifford


def test_is_clifford_rejects_tpp():
    c = Circuit("TPP Z0")
    assert not c.is_clifford


def test_is_clifford_rejects_tpp_dag():
    c = Circuit("TPP_DAG X0*Y1")
    assert not c.is_clifford


def test_is_clifford_rejects_non_r_pauli_tag_on_spp():
    c = Circuit("SPP[R_X(theta=0.5*pi)] X0")
    assert not c.is_clifford


@pytest.mark.parametrize(
    "lower,upper",
    [
        ("t 0\nt_dag 1", "T 0\nT_DAG 1"),
        ("tpp X0*Y1\ntpp_dag Z0", "TPP X0*Y1\nTPP_DAG Z0"),
        ("r_x(0.1) 0\nr_zz(0.2) 0 1", "R_X(0.1) 0\nR_ZZ(0.2) 0 1"),
        ("r_pauli(0.3) x0*y1", "R_PAULI(0.3) X0*Y1"),
        ("u3(0.1, 0.2, 0.3) 0", "U3(0.1, 0.2, 0.3) 0"),
        ("ccz 0 1 2\nccx 0 1 2", "CCZ 0 1 2\nCCX 0 1 2"),
        ("cs 0 1\ncs_dag 0 1", "CS 0 1\nCS_DAG 0 1"),
        ("Tpp_Dag X0\nR_zz(0.2) 0 1", "TPP_DAG X0\nR_ZZ(0.2) 0 1"),
        ("t[mytag] 0  # comment", "T[mytag] 0"),
        (
            "repeat 2 {\n    t 0\n    ccz 0 1 2\n}",
            "REPEAT 2 {\n    T 0\n    CCZ 0 1 2\n}",
        ),
    ],
)
def test_gate_names_are_case_insensitive(lower, upper):
    circuit = Circuit(lower)
    assert circuit == Circuit(upper)
    assert Circuit(str(circuit)) == circuit


@pytest.mark.parametrize(
    "name,targets,arg",
    [
        ("t", [0], None),
        ("tpp", [stim.target_x(0)], None),
        ("r_y", [0], 0.3),
        ("r_xx", [0, 1], 0.3),
        ("u3", [0], [0.1, 0.2, 0.3]),
        ("ccz", [0, 1, 2], None),
    ],
)
def test_append_gate_names_are_case_insensitive(name, targets, arg):
    lower, upper = Circuit(), Circuit()
    lower.append(name, targets, arg)
    upper.append(name.upper(), targets, arg)
    assert lower == upper


def _assert_stim_tsim_samples_match(program: str, n_shots: int = 16) -> None:
    """Assert Stim and Tsim produce the same samples for a deterministic circuit.

    Samples the program ``n_shots`` times with Stim. All rows must be identical
    (otherwise the test circuit is not deterministic and the test is invalid).
    Then samples with Tsim's compiled sampler and verifies exact agreement.
    """
    stim_samples = stim.Circuit(program).compile_sampler().sample(n_shots)
    assert np.all(stim_samples == stim_samples[0]), (
        f"Test circuit is not deterministic under Stim:\n{program}\n"
        f"samples:\n{stim_samples}"
    )

    tsim_samples = (
        Circuit(program).compile_sampler(seed=0).sample(n_shots, batch_size=n_shots)
    )
    np.testing.assert_array_equal(tsim_samples, stim_samples)


@pytest.mark.parametrize(
    "instruction,inverse",
    [
        ("SPP Z0", "SPP_DAG Z0"),
        ("SPP X0", "SPP_DAG X0"),
        ("SPP Y0", "SPP_DAG Y0"),
        ("SPP_DAG Z0", "SPP Z0"),
        ("SPP_DAG X0", "SPP X0"),
        ("SPP X0*Z1", "SPP_DAG X0*Z1"),
        ("SPP_DAG Y0*Y1", "SPP Y0*Y1"),
        ("SPP !X0", "SPP X0"),  # ! toggles dagger: SPP !X0 == SPP_DAG X0
        ("SPP !Z0*X1", "SPP Z0*X1"),
        ("SPP X0*X0", ""),  # cancels to identity, no inverse needed
        ("SPP X0*Y1*X0", "SPP_DAG Y1"),  # reduces to SPP Y1
        ("SPP_DAG Z0*Z0", ""),  # cancels to identity
    ],
)
def test_spp_stim_tsim_equivalence(instruction: str, inverse: str):
    """SPP followed by its inverse should give identity; Stim and Tsim must agree."""
    program = f"R 0 1\n{instruction}\n{inverse}\nM 0 1"
    _assert_stim_tsim_samples_match(program)


@pytest.mark.parametrize(
    "instruction",
    [
        "MPP Z0",  # +1 eigenstate: |0⟩ → 0
        "MPP !Z0",  # flipped → 1
        "MPP Z1",
        "MPP Z0*Z1",  # +1 eigenstate: |00⟩ → 0
        "MPP !Z0*Z1",
        "MPP Z0 Z1",  # two products, both deterministic
        "MPP X0*X0",  # identity → 0
        "MPP !X0*X0",  # identity flipped → 1
        "MPP Y1*Y1",  # identity → 0
        "MPP Z0*X0*Z0*X0",  # -I → 1
        "MPP !Z0*X0*Z0*X0",  # -I flipped → 0
    ],
)
def test_mpp_stim_tsim_equivalence(instruction: str):
    """MPP measurement on |00⟩ should match between Stim and Tsim."""
    program = f"R 0 1\n{instruction}"
    _assert_stim_tsim_samples_match(program)


def test_is_clifford_rejects_non_clifford_rotation():
    c = Circuit("H 0\nR_Z(0.25) 0\nCNOT 0 1")
    assert not c.is_clifford


def test_is_clifford_rejects_non_clifford_u3():
    c = Circuit("U3(0.5, 0.25, 1.0) 0")
    assert not c.is_clifford


def test_stim_circuit_repeat_block_preserves_non_clifford():
    """REPEAT blocks containing non-Clifford gates round-trip through stim_circuit."""
    c = Circuit("REPEAT 2 {\n    T 0\n}")
    stim_c = c.stim_circuit
    # T is encoded internally as S with tag "T"; the block structure is preserved.
    assert len(stim_c) == 1
    block = stim_c[0]
    assert isinstance(block, stim.CircuitRepeatBlock)
    assert block.repeat_count == 2


def test_stim_circuit_preserves_repeat_block_tags():
    """Tags on REPEAT blocks survive the round-trip through stim_circuit."""
    c = Circuit(
        "REPEAT[outer] 3 {\n    H 0\n    REPEAT[inner] 2 {\n        CX 0 1\n    }\n}"
    )
    stim_c = c.stim_circuit
    outer = stim_c[0]
    assert isinstance(outer, stim.CircuitRepeatBlock)
    assert outer.tag == "outer"
    inner = outer.body_copy()[-1]
    assert isinstance(inner, stim.CircuitRepeatBlock)
    assert inner.tag == "inner"


def test_get_graph():
    """Test get_graph returns a ZX graph."""
    c = Circuit("H 0\nCNOT 0 1")
    assert isinstance(c.get_graph(), zxparam.Graph)


def test_get_sampling_graph_measurements():
    """Test get_sampling_graph for measurements."""
    c = Circuit("H 0\nM 0")
    g = c.get_sampling_graph(sample_detectors=False)
    assert isinstance(g, zxparam.Graph)
    assert len(g.outputs()) == 1


def test_get_sampling_graph_detectors():
    """Test get_sampling_graph for detectors."""
    c = Circuit("H 0\nM 0\nDETECTOR rec[-1]")
    g = c.get_sampling_graph(sample_detectors=True)
    assert isinstance(g, zxparam.Graph)
    assert len(g.outputs()) == 1


def test_to_tensor():
    c = Circuit("H 0")
    tensor = c.to_tensor()
    assert isinstance(tensor, np.ndarray)
    assert tensor.shape == (2, 2, 2, 2)
    np.testing.assert_allclose(tensor, doubled(H), atol=1e-9)


def test_to_tensor_defaults_errors_to_zero():
    c = Circuit("X_ERROR(0.3) 0")
    x = np.array([[0, 1], [1, 0]])
    np.testing.assert_allclose(c.to_tensor(), doubled(np.eye(2)), atol=1e-9)
    np.testing.assert_allclose(c.to_tensor({0: 1}), doubled(x), atol=1e-9)


@pytest.mark.parametrize("key", [1, -1])
def test_to_tensor_rejects_keys_that_are_not_error_indices(key: int):
    with pytest.raises(ValueError, match="not an error index"):
        Circuit("X_ERROR(0.3) 0").to_tensor({key: 1})


def test_to_tensor_leaves_out_detectors():
    zero, one = np.array([1, 0]), np.array([0, 1])
    dephasing = channel(np.outer(zero, zero), np.outer(one, one))
    np.testing.assert_allclose(
        Circuit("M 0\nDETECTOR rec[-1]").to_tensor(), dephasing, atol=1e-9
    )
    repeated = Circuit(
        "M 0\nDETECTOR rec[-1] rec[-1]\n"
        "OBSERVABLE_INCLUDE(0) rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    np.testing.assert_allclose(repeated.to_tensor(), dephasing, atol=1e-9)


def test_detector_error_model_basic():
    """Test detector_error_model returns a DEM."""
    c = Circuit("H 0\nDEPOLARIZE1(0.01) 0\nM 0\nDETECTOR rec[-1]")
    dem = c.detector_error_model(allow_gauge_detectors=True)
    assert isinstance(dem, stim.DetectorErrorModel)


def _assert_identity_channel(c: Circuit) -> None:
    t = c.to_tensor()
    np.testing.assert_allclose(t, doubled(np.eye(2 ** (t.ndim // 4))), atol=1e-9)


@pytest.mark.parametrize(
    "text",
    [
        "R_Z(0.25) 0",
        "H 0",
        "R_X(0.3) 0",
        "R_Y(-0.5) 0",
        "U3(0.3, 0.24, 0.49) 0",
        "T 0",
        "T_DAG 0",
        "TPP Z0",
        "TPP_DAG X0*Y1",
        "R_XX(0.345) 0 1",
        "R_PAULI(0.345) X0*Y1*Z2",
        "H 0\nT 0\nR_Z(0.22) 0\nCNOT 0 1",
    ],
)
def test_circuit_then_inverse_is_identity(text):
    c = Circuit(text)
    _assert_identity_channel(c + c.inverse())


def test_inverse_simple():
    c = Circuit("H 0\nS 0")
    c_inv = c.inverse()
    assert isinstance(c_inv, Circuit)
    assert len(c_inv) == len(c)


def test_r_pauli_duplicate_target_in_product_rejected():
    """Repeated qubits within one R_PAULI product are rejected before simplification."""
    with pytest.raises(ValueError, match="distinct"):
        Circuit("R_PAULI(0.25) X0*X0").get_graph()


def test_r_pauli_qubit_limit_is_per_product():
    """Stim merges same-angle R_ZZ lines into one SPP; each 2-qubit product is in range."""
    n = 33
    text = "".join(f"R_ZZ(0.1) {2 * i} {2 * i + 1}\n" for i in range(n))
    c = Circuit(text)
    assert len(c._stim_circ) == 1
    c.get_graph()


def test_r_pauli_rejects_product_over_qubit_limit():
    """A single Pauli product over the limit is still rejected."""
    product = "*".join(f"Z{q}" for q in range(65))
    with pytest.raises(ValueError, match="at most 64 qubits per Pauli product, got 65"):
        Circuit(f"R_PAULI(0.25) {product}").get_graph()


def test_r_pauli_long_product_roundtrip():
    """A same-axis product with >2 factors round-trips as R_PAULI, not a mangled R_XX."""
    c = Circuit("R_PAULI(0.3) X0*X1*X2")
    assert str(c) == "R_PAULI(0.3) X0*X1*X2"
    assert Circuit(str(c)) == c


def test_inverse_with_repeat_block():
    c = Circuit("H 0\nT 0\nR_Z(0.22) 0\nCNOT 0 1")
    c_repeat = c * 3
    c_inv = c_repeat.inverse()
    # inverse should preserve repeat structure, not flatten
    assert len(c_inv) == len(c_repeat)
    assert isinstance(c_inv[0], stim.CircuitRepeatBlock)
    assert c_inv.flattened() == c_repeat.flattened().inverse()
    _assert_identity_channel(c_repeat + c_inv)


def test_diagram_timeline_svg():
    c = Circuit("H 0\nCNOT 0 1\nM 0 1")
    diagram = c.diagram(type="timeline-svg")
    svg_str = str(diagram)
    assert "<svg" in svg_str
    assert "</svg>" in svg_str


def test_diagram_timeslice_svg():
    c = Circuit("H 0\nTICK\nCNOT 0 1\nTICK\nM 0 1")
    diagram = c.diagram(type="timeslice-svg", tick=range(0, 2))
    svg_str = str(diagram)
    assert "<svg" in svg_str


def _assert_drew_a_graph(mock_draw, result) -> None:
    mock_draw.assert_called_once()
    assert isinstance(mock_draw.call_args.args[0], zxparam.Graph)
    assert isinstance(mock_draw.call_args.kwargs["param_names"], Mapping)
    assert result is mock_draw.return_value


@pytest.mark.parametrize(
    "text, type",
    [
        ("H 0\nCNOT 0 1", "zx"),
        ("", "zx"),
        ("H 0\nM 0", "zx-meas"),
        ("H 0\nM 0\nDETECTOR rec[-1]", "zx-dets"),
    ],
)
def test_diagram_draws_a_graph(text, type):
    with patch("zxparam.draw") as mock_draw:
        result = Circuit(text).diagram(type=type)
    _assert_drew_a_graph(mock_draw, result)


def test_diagram_zx_draws_annotation_boundaries():
    c = Circuit("H 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]")
    with patch("zxparam.draw") as mock_draw:
        c.diagram(type="zx")
    g = mock_draw.call_args.args[0]
    classical = [
        v
        for v in g.vertices()
        if g.vertex_type(v) == zxparam.VertexType.BOUNDARY
        and g.vertex_domain(v) == zxparam.Domain.CLASSICAL
    ]
    assert len(classical) == 2
    for b in classical:
        (spider,) = g.neighbors(b)
        assert g.vertex_type(spider) == zxparam.VertexType.X


@pytest.mark.parametrize("type", ["zx-meas", "zx-dets"])
def test_reduced_diagrams_are_red_green_with_outputs_in_a_row(
    type: Literal["zx-meas", "zx-dets"],
):
    c = Circuit(
        "R 0 1 2\nH 0\nT 0\nCNOT 0 1\nCNOT 1 2\nX_ERROR(0.1) 1\nM 0 1 2\n"
        "DETECTOR rec[-1] rec[-2]\nDETECTOR rec[-2] rec[-3]\n"
        "OBSERVABLE_INCLUDE(0) rec[-1]"
    )
    with patch("zxparam.draw") as mock_draw:
        c.diagram(type=type)
    g = mock_draw.call_args.args[0]
    layout = mock_draw.call_args.kwargs["layout"]
    assert layout == "outputs"
    positions = compute_positions(g, layout)
    outputs = g.outputs()
    assert len({positions[v][1] for v in outputs}) == 1
    assert len({positions[v][0] for v in outputs}) == len(outputs)
    assert any(g.vertex_type(v) == zxparam.VertexType.X for v in g.vertices())


@pytest.mark.parametrize(
    "type,labels",
    [("zx-meas", ["rec[0]", "rec[1]"]), ("zx-dets", ["det[0]", "obs[0]"])],
)
def test_reduced_diagrams_keep_labels_on_their_outputs(
    type: Literal["zx-meas", "zx-dets"], labels: list[str]
):
    c = Circuit(
        "R 0 1\nH 0\nT 0\nCNOT 0 1\nX_ERROR(0.1) 1\nM 0 1\n"
        "DETECTOR rec[-1] rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    with patch("zxparam.draw") as mock_draw:
        c.diagram(type=type)
    g = mock_draw.call_args.args[0]
    assert [g.vertex_label(v) for v in g.outputs()] == labels
    assert all(
        g.vertex_label(v) is None
        for v in g.vertices()
        if g.vertex_type(v) != zxparam.VertexType.BOUNDARY
    )


@pytest.mark.parametrize("scale", [2, 0, False])
@pytest.mark.parametrize("type", ["zx", "zx-meas", "zx-dets"])
def test_diagram_zx_scale_horizontally(
    type: Literal["zx", "zx-meas", "zx-dets"], scale: float
):
    c = Circuit("H 0\nCNOT 0 1")
    with patch("zxparam.draw") as mock_draw:
        result = c.diagram(type=type, scale_horizontally=scale)
        _assert_drew_a_graph(mock_draw, result)
    kwargs = mock_draw.call_args.kwargs
    assert "scale_horizontally" not in kwargs
    assert kwargs.get("scale") == ((40 * scale, 40) if scale else None)


@pytest.mark.parametrize("type", ["zx", "zx-meas", "zx-dets"])
def test_diagram_zx_passes_draw_options_through(
    type: Literal["zx", "zx-meas", "zx-dets"],
):
    c = Circuit("X_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]")
    with patch("zxparam.draw") as mock_draw:
        c.diagram(
            type=type,
            layout="stored",
            param_names={0: "x"},
            scale=(30, 20),
            scale_horizontally=2,
        )
    kwargs = mock_draw.call_args.kwargs
    assert kwargs["layout"] == "stored"
    assert kwargs["param_names"][0] == "x"
    assert kwargs["scale"] == (60, 20)


@pytest.mark.parametrize("type", ["zx", "zx-meas", "zx-dets"])
def test_diagram_zx_with_zero_scale_draws(type: Literal["zx", "zx-meas", "zx-dets"]):
    html = Circuit("H 0\nM 0").diagram(type=type, scale_horizontally=0)
    assert "renderZx" in html._repr_html_()


@pytest.mark.parametrize("type", ["pyzx", "pyzx-dets", "pyzx-meas"])
def test_removed_pyzx_diagram_types_raise(type: str):
    replacement = type.replace("pyzx", "zx")
    with pytest.raises(ValueError, match=re.escape(f"use {replacement!r}")):
        Circuit("H 0\nM 0").diagram(type=type)  # type: ignore[arg-type]


def test_append():
    c = Circuit()
    c.append("T", [0, 1])
    assert str(c) == "T 0 1"

    c.append("T_DAG", 2)
    assert "T_DAG 2" in str(c)

    c.append("R_Z", 0, arg=0.25)
    assert "R_Z(0.25) 0" in str(c)

    c.append("R_X", 1, arg=[0.1])
    assert "R_X(0.1) 1" in str(c)

    c.append("U3", 0, arg=(0.3, 0.24, 0.49))
    assert "U3(0.3, 0.24, 0.49) 0" in str(c)


def test_append_circuit_instruction():
    c = Circuit()
    c.append(stim.CircuitInstruction("H", [0]))
    assert str(c) == "H 0"


def test_append_circuit_repeat_block():
    c = Circuit()
    block = stim.CircuitRepeatBlock(3, stim.Circuit("H 0"))
    c.append(block)
    assert str(c.flattened()) == "H 0 0 0"
    assert len(c) == 1  # single repeat block


def test_append_circuit():
    c = Circuit()
    sub_c = stim.Circuit("H 0\nCNOT 0 1")
    c.append(sub_c)
    assert "H 0" in str(c)
    assert "CX 0 1" in str(c) or "CNOT 0 1" in str(c)


def test_append_u3_with_generator_arg():
    """U3 must work when arg is a one-shot generator (not just a list)."""
    c = Circuit()
    c.append("U3", 0, (x for x in [0.3, 0.24, 0.49]))
    # The circuit should contain a single U3 instruction.
    assert len(c) == 1
    assert "U3" in str(c)


def test_append_repetition_code():
    stim_c = stim.Circuit.generated("repetition_code:memory", distance=2, rounds=4)
    c = Circuit()
    for instr in stim_c:
        c.append(instr)

    assert str(c.flattened()) == str(stim_c.flattened())
    assert str(c) == str(stim_c)


def _circuit_with_repeat_block() -> Circuit:
    """Helper: build a Circuit that contains a REPEAT block."""
    c = Circuit("H 0")
    block = stim.CircuitRepeatBlock(5, stim.Circuit("CNOT 0 1\nTICK"))
    c.append(block)
    c.append("M", [0, 1])
    return c


def test_mul_preserves_repeat_block():
    """c * n should wrap in a repeat block, not flatten."""
    c = Circuit("H 0\nCNOT 0 1")
    c2 = c * 4
    assert c2._stim_circ == c._stim_circ * 4
    # flattened form should equal the naive expansion
    assert c2.flattened() == c + c + c + c


def test_imul_preserves_repeat_block():
    c = Circuit("H 0\nCNOT 0 1")
    flat_4x = c + c + c + c
    c *= 4
    assert c.flattened() == flat_4x


def test_getitem_repeat_block():
    """Indexing into a circuit may return a CircuitRepeatBlock."""
    c = _circuit_with_repeat_block()
    item = c[1]
    assert isinstance(item, stim.CircuitRepeatBlock)
    assert item.repeat_count == 5


def test_getitem_slice_with_repeat_block():
    c = _circuit_with_repeat_block()
    sliced = c[0:2]
    assert isinstance(sliced, Circuit)
    assert len(sliced) == 2


def test_pop_repeat_block():
    c = Circuit()
    block = stim.CircuitRepeatBlock(3, stim.Circuit("X 0"))
    c.append(block)
    popped = c.pop()
    assert isinstance(popped, stim.CircuitRepeatBlock)
    assert popped.repeat_count == 3
    assert len(c) == 0


def test_copy_preserves_repeat_block():
    c = _circuit_with_repeat_block()
    c2 = c.copy()
    assert c == c2
    assert c is not c2
    assert str(c) == str(c2)


def test_is_clifford_repeat_block_half_pi_parametric():
    c = Circuit()
    c.append("R_Z", [0], 0.5)
    c = c * 4
    assert c.is_clifford


def test_is_clifford_repeat_block_clifford_body():
    c = Circuit("REPEAT 3 {\n    H 0\n    CNOT 0 1\n}")
    assert c.is_clifford


def test_is_clifford_repeat_block_rejects_non_clifford_body():
    c = Circuit("REPEAT 2 {\n    T 0\n}")
    assert not c.is_clifford


def test_is_clifford_repeat_block_rejects_non_clifford_parametric():
    c = Circuit()
    c.append("R_Z", [0], 0.25)
    c = c * 2
    assert not c.is_clifford


def test_stim_circuit_repeat_block_keeps_non_clifford_parametric():
    """Non-Clifford parametric rotations inside REPEAT are not expanded."""
    c = Circuit()
    c.append("R_X", [0], 0.3)
    c = c * 2
    expanded = c.stim_circuit
    block = expanded[0]
    assert isinstance(block, stim.CircuitRepeatBlock)
    body = block.body_copy()
    instr = body[0]
    assert instr.name == "I"
    assert instr.tag == "R_X(0.3)"


def test_stim_circuit_repeat_block_expands_half_pi_parametric():
    """Half-π parametric rotations inside REPEAT are expanded to Clifford gates."""
    c = Circuit()
    c.append("R_X", [0], 0.5)
    c = c * 3
    expanded = c.stim_circuit
    assert len(expanded) == 1
    block = expanded[0]
    assert isinstance(block, stim.CircuitRepeatBlock)
    assert block.repeat_count == 3
    body = block.body_copy()
    assert [instr.name for instr in body] == ["SQRT_X"]


@pytest.mark.parametrize("type", ["zx", "zx-meas", "zx-dets"])
def test_diagram_zx_names_parameters_by_kind_and_index(
    type: Literal["zx", "zx-meas", "zx-dets"],
):
    c = Circuit("X_ERROR(0.1) 0 1\nCX 0 1\nM 0 1\nDETECTOR rec[-1]\nDETECTOR rec[-2]")
    with patch("zxparam.draw") as mock_draw:
        c.diagram(type=type)
    g = mock_draw.call_args.args[0]
    names = mock_draw.call_args.kwargs["param_names"]
    assert g.parameters() and set(names) == set(g.parameters())
    if type == "zx":
        expected = {p: f"e{p}" for p in g.parameters()}
    else:  # two error bits, so error-basis bit j has ID 2 + 2j
        expected = {p: f"f{(p - 2) // 2}" for p in g.parameters()}
    assert names == expected


def test_detector_error_model_decompose_errors():
    stim_circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=2,
        after_clifford_depolarization=0.001,
    )
    # A non-Clifford rotation, which Stim alone cannot parse.
    program = str(stim_circuit).replace("TICK", "TICK\nR_Z(0.1) 1", 1)
    c = Circuit(program)
    dem = c.detector_error_model(decompose_errors=True)
    assert dem.num_detectors == stim_circuit.num_detectors
    assert any(
        isinstance(t, stim.DemTarget) and t.is_separator()
        for instruction in dem.flattened()
        if isinstance(instruction, stim.DemInstruction)
        for t in instruction.targets_copy()
    )


def _rotation_unitary(pauli: stim.PauliString, alpha: float) -> np.ndarray:
    """Return exp(-i * alpha * pi / 2 * P), with the sign of ``pauli`` included."""
    p = np.array([[1]], dtype=complex)
    for k in range(len(pauli)):
        p = np.kron(p, pauli[k : k + 1].to_unitary_matrix(endian="big"))
    p = pauli.sign * p
    angle = alpha * np.pi / 2
    return np.cos(angle) * np.eye(len(p)) - 1j * np.sin(angle) * p


@pytest.mark.parametrize(
    "pauli", ["X", "-X", "-Y", "-Z", "+XZ", "-XZ", "-YZ", "-ZZ", "-XYZ"]
)
def test_append_r_pauli_pauli_string_sign(pauli: str):
    """A -1 PauliString rotates by exp(-i a pi/2 (-P)), i.e. in the opposite direction."""
    ps = stim.PauliString(pauli)
    c = Circuit()
    c.append("R_PAULI", ps, 0.3)
    expected = channel(_rotation_unitary(ps, 0.3))
    np.testing.assert_allclose(c.to_tensor(), expected, atol=1e-9)
    if ps.sign == -1:
        opposite = channel(_rotation_unitary(-ps, 0.3))
        assert not np.allclose(c.to_tensor(), opposite, atol=1e-6)


def test_append_r_pauli_negative_string_matches_negated_angle():
    c = Circuit()
    c.append("R_PAULI", stim.PauliString("-XY"), 0.3)
    assert c == Circuit("SPP[R_PAULI(theta=0.3*pi)] !X0*Y1")
    assert str(c) == "R_PAULI(0.3) !X0*Y1"
    np.testing.assert_allclose(
        c.to_tensor(), Circuit("R_PAULI(-0.3) X0*Y1").to_tensor(), atol=1e-9
    )


def test_append_r_pauli_sign_applies_per_pauli_string():
    c = Circuit()
    c.append("R_PAULI", [stim.PauliString("-X"), stim.PauliString("Z1")], 0.3)
    np.testing.assert_allclose(
        c.to_tensor(),
        Circuit("R_PAULI(-0.3) X0\nR_PAULI(0.3) Z1").to_tensor(),
        atol=1e-9,
    )


@pytest.mark.parametrize("pauli", ["iX", "-iXY"])
def test_append_r_pauli_anti_hermitian_pauli_string_rejected(pauli: str):
    with pytest.raises(ValueError, match="sign"):
        Circuit().append("R_PAULI", stim.PauliString(pauli), 0.3)


@pytest.mark.parametrize(
    "name, pauli, expected",
    [
        ("TPP", "-Z", "T_DAG 0"),
        ("TPP_DAG", "-Z", "T 0"),
        ("TPP", "-XZ", "TPP_DAG X0*Z1"),
        ("TPP_DAG", "-XZ", "TPP X0*Z1"),
    ],
)
def test_append_tpp_pauli_string_sign(name: str, pauli: str, expected: str):
    c = Circuit()
    c.append(name, stim.PauliString(pauli))
    np.testing.assert_allclose(c.to_tensor(), Circuit(expected).to_tensor(), atol=1e-9)
    assert Circuit(str(c)) == c


@pytest.mark.parametrize("name", ["TPP", "TPP_DAG"])
def test_append_tpp_anti_hermitian_pauli_string_rejected(name: str):
    with pytest.raises(ValueError, match="sign"):
        Circuit().append(name, stim.PauliString("iX"))


@pytest.mark.parametrize(
    "name, pauli, arg, tag, expected",
    [
        ("MPP", "-Z", None, "", "MPP !Z0"),
        ("MPP", "-XZ", None, "", "MPP !X0*Z1"),
        ("mpp", "-Z", None, "", "MPP !Z0"),
        ("SPP", "-Z", None, "", "SPP !Z0"),
        ("SPP_DAG", "-XZ", None, "", "SPP_DAG !X0*Z1"),
        ("SPP", "-Z", None, "T", "TPP !Z0"),
        ("SPP", "-XY", None, "R_PAULI(0.3)", "R_PAULI(0.3) !X0*Y1"),
        ("SPP", "-XY", None, "R_PAULI(theta=0.3*pi)", "R_PAULI(0.3) !X0*Y1"),
        ("OBSERVABLE_INCLUDE", "-Z", 0, "", "OBSERVABLE_INCLUDE(0) !Z0"),
        ("OBSERVABLE_INCLUDE", "XZ", 0, "", "OBSERVABLE_INCLUDE(0) X0 Z1"),
        ("OBSERVABLE_INCLUDE", "-XZ", 0, "", "OBSERVABLE_INCLUDE(0) !X0 Z1"),
    ],
)
def test_append_pauli_product_gate_keeps_sign(
    name: str, pauli: str, arg: float | None, tag: str, expected: str
):
    c = Circuit()
    c.append(name, stim.PauliString(pauli), arg, tag=tag)
    assert c == Circuit(expected)


def test_append_mpp_negative_pauli_string_flips_result():
    c = Circuit()
    c.append("MPP", [stim.PauliString("-Z"), stim.PauliString("Z")])
    samples = np.asarray(c.compile_sampler(seed=0).sample(10))
    assert samples[:, 0].all()
    assert not samples[:, 1].any()


def test_append_spp_negative_pauli_string_is_dagger():
    c = Circuit()
    c.append("SPP", stim.PauliString("-Z"))
    np.testing.assert_allclose(c.to_tensor(), Circuit("S_DAG 0").to_tensor(), atol=1e-9)


@pytest.mark.parametrize(
    "name, arg", [("MPP", None), ("SPP", None), ("SPP_DAG", None), ("R_PAULI", 0.3)]
)
@pytest.mark.parametrize(
    "pauli, match", [("iX", "Imaginary sign"), ("-II", "Identity")]
)
def test_append_pauli_product_gate_rejects_invalid_pauli_string(
    name: str, arg: float | None, pauli: str, match: str
):
    with pytest.raises(ValueError, match=match):
        Circuit().append(name, stim.PauliString(pauli), arg)


@pytest.mark.parametrize(
    "name, arg, expected",
    [
        ("MPP", None, "MPP !X0"),
        ("TPP", None, "TPP !X0"),
        ("R_PAULI", 0.3, "R_PAULI(0.3) !X0"),
    ],
)
def test_append_pauli_product_gate_accepts_string_target(
    name: str, arg: float | None, expected: str
):
    c = Circuit()
    c.append(name, "!X0", arg)  # type: ignore
    assert c == Circuit(expected)


@pytest.mark.parametrize(
    "name, targets",
    [
        ("CS", [stim.target_inv(0), 1]),
        ("CS_DAG", [stim.target_inv(0), 1]),
        ("CCZ", [stim.target_inv(0), 1, 2]),
        ("CCX", [stim.target_inv(0), 1, 2]),
    ],
)
def test_append_controlled_gate_rejects_inverted_target(name: str, targets):
    with pytest.raises(ValueError, match="bare qubit targets"):
        Circuit().append(name, targets)


@pytest.mark.parametrize("text", ["CS 0 1 2", "CS_DAG 0 rec[-1]"])
def test_cs_shorthand_rejects_bad_targets(text: str):
    with pytest.raises(ValueError, match=r"CS(_DAG)? expects bare qubit integer"):
        Circuit(text)


@pytest.mark.parametrize("text", ["CS 0 0", "CS_DAG 1 1", "CCZ 0 0 1", "CCX 0 1 1"])
def test_controlled_gate_rejects_repeated_qubit(text: str):
    with pytest.raises(ValueError, match="target qubits must be distinct"):
        Circuit(text)


def test_append_cs_rejects_repeated_qubit():
    with pytest.raises(ValueError, match="target qubits must be distinct"):
        Circuit().append("CS", [1, 1])


def test_cs_shorthand_rejects_non_ascii_digits():
    with pytest.raises(ValueError, match="CS expects bare qubit integer"):
        Circuit("CS \uff10 \uff11")


@pytest.mark.parametrize("gate", ["CS", "CCZ"])
def test_controlled_gate_tag_may_contain_hash(gate: str):
    qubits = [0, 1] if gate == "CS" else [0, 1, 2]
    c = Circuit(f"{gate}[a#b] {' '.join(map(str, qubits))}  # comment")
    expected = Circuit()
    expected.append(gate, qubits, tag="a#b")
    assert c == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("REPEAT 2 { CS 0 1\n}", "REPEAT 2 {\n    CS 0 1\n}"),
        ("REPEAT 2 {\nH 0\n} CS 0 1", "REPEAT 2 {\n    H 0\n}\nCS 0 1"),
        ("REPEAT 2 { CCZ 0 1 2\n}", "REPEAT 2 {\n    CCZ 0 1 2\n}"),
    ],
)
def test_controlled_gate_after_block_delimiter_on_same_line(text, expected):
    assert Circuit(text) == Circuit(expected)


def test_cs_in_repeat_block_matrix():
    np.testing.assert_allclose(
        Circuit("REPEAT 3 {\n    CS 0 1\n}").to_tensor(),
        doubled(_CS @ _CS @ _CS),
        atol=1e-9,
    )


@pytest.mark.parametrize("gate, inverse", [("CS", "CS_DAG"), ("CS_DAG", "CS")])
def test_cs_inverse(gate, inverse):
    np.testing.assert_allclose(
        Circuit(f"{gate} 0 1").inverse().to_tensor(),
        Circuit(f"{inverse} 0 1").to_tensor(),
        atol=1e-9,
    )


def test_append_cs_rejects_odd_targets():
    with pytest.raises(ValueError, match="in groups of 2"):
        Circuit().append("CS", [0, 1, 2])


@pytest.mark.parametrize("product", ["!X0*Y1", "X0*!Y1"])
def test_r_pauli_shorthand_inverted_target_matches_negated_angle(product: str):
    c = Circuit(f"R_PAULI(0.3) {product}")
    np.testing.assert_allclose(
        c.to_tensor(), Circuit("R_PAULI(-0.3) X0*Y1").to_tensor(), atol=1e-9
    )


@pytest.mark.parametrize("kwargs", [{"targets": [5]}, {"arg": 0.1}, {"tag": "x"}])
def test_append_instruction_rejects_extra_arguments(kwargs):
    c = Circuit()
    with pytest.raises(ValueError, match="Can't specify targets"):
        c.append(stim.CircuitInstruction("H", [0]), **kwargs)


def test_append_canonicalizes_legacy_parametric_tag():
    c = Circuit()
    c.append("I", [0], tag="R_X(theta=0.25*pi)")
    assert c.stim_circuit == stim.Circuit("I[R_X(0.25)] 0")
    assert c == Circuit("R_X(0.25) 0")


_LEGACY_STIM = (
    "I[R_X(theta=0.1*pi)] 0\n"
    "REPEAT 2 {\n"
    "    SPP[R_PAULI(theta=0.3*pi)] X0*Y1\n"
    "    I[U3(theta=0.1*pi, phi=0.2*pi, lambda=0.3*pi)] 1\n"
    "}"
)
_CANONICAL_STIM = (
    "I[R_X(0.1)] 0\n"
    "REPEAT 2 {\n"
    "    SPP[R_PAULI(0.3)] X0*Y1\n"
    "    I[U3(0.1, 0.2, 0.3)] 1\n"
    "}"
)


def _append_instructions(circuit: stim.Circuit) -> Circuit:
    c = Circuit()
    for instr in circuit:
        c.append(instr)
    return c


def _iadd(circuit: stim.Circuit) -> Circuit:
    c = Circuit()
    c += circuit
    return c


@pytest.mark.parametrize(
    "build",
    [Circuit, Circuit.from_stim_program, _iadd, _append_instructions],
)
def test_legacy_tags_from_stim_circuit_are_canonicalized(build):
    c = build(stim.Circuit(_LEGACY_STIM))
    assert c._stim_circ == stim.Circuit(_CANONICAL_STIM)
    assert c == Circuit(_LEGACY_STIM)
    assert Circuit(str(c)) == c


def test_approx_equals_reads_legacy_stim_tags():
    assert Circuit(_CANONICAL_STIM).approx_equals(stim.Circuit(_LEGACY_STIM), atol=1e-9)


@pytest.mark.parametrize("program", ["R_X(-0.0) 0", "U3(-0.0, 0.1, -0.0) 0"])
def test_negative_zero_angle_roundtrip(program):
    c = Circuit(program)
    assert "-0.0" not in str(c._stim_circ)
    assert Circuit(str(c)) == c


@pytest.mark.parametrize("tag", ["note I[R_X(0.1)", "a S[T", "b SPP[R_PAULI(0.1)"])
def test_gate_like_text_inside_another_tag_roundtrips(tag):
    c = Circuit()
    c.append("X", [0], tag=tag)
    assert str(c).startswith("X[")
    assert Circuit(str(c)) == c


@pytest.mark.parametrize("tag", ["R_X(1e400)", "R_X(theta=1e400*pi)"])
def test_out_of_range_parametric_tag_is_kept_as_is(tag):
    c = Circuit(f"I[{tag}] 0")
    assert str(c) == f"I[{tag}] 0"
