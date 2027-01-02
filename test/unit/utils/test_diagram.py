from typing import Literal
from xml.etree import ElementTree

import pytest
import stim

from tsim.circuit import Circuit
from tsim.utils.diagram import _width_from_viewbox, render_svg, wrap_svg


def test_width_from_viewbox_scales_width():
    svg = '<svg viewBox="0 0 10 5"></svg>'
    assert _width_from_viewbox(svg, 20.0) == pytest.approx(40.0)


def test_wrap_svg_uses_given_width():
    svg = '<svg viewBox="0 0 4 2"></svg>'
    wrapped = wrap_svg(svg, width=20.0)
    assert "width: 20.0px" in wrapped
    assert svg in wrapped


def test_render_svg_wraps_when_width_given():
    c = stim.Circuit("I[R_Z(theta=0.25*pi)] 0")
    diagram = render_svg(c, "timeline-svg", width=50, zoomable=False)
    # str() returns raw SVG suitable for saving to .svg files
    assert str(diagram).strip().startswith("<svg")
    # _repr_html_() returns the HTML-wrapped version for Jupyter
    html = diagram._repr_html_()
    assert "<div" in html
    assert "width: 50" in html


def _labels(svg: str) -> list[str]:
    root = ElementTree.fromstring(svg)  # noqa: S314 - rendered locally from test data
    return ["".join(node.itertext()) for node in root.findall(".//{*}text")]


@pytest.mark.parametrize("diagram_type", ["timeline-svg", "timeslice-svg"])
def test_pauli_rotation_and_clifford_keep_their_own_labels(
    diagram_type: Literal["timeline-svg", "timeslice-svg"],
):
    c = Circuit("SPP X0*Z1\nTICK\nR_PAULI(0.25) X0*Z1")
    labels = _labels(str(c.diagram(diagram_type)))
    assert labels.count("SPPX") == labels.count("SPPZ") == 1
    assert "RX" in labels and "RZ" in labels
    assert labels.count("0.25π") == 1


@pytest.mark.parametrize("diagram_type", ["timeline-svg", "timeslice-svg"])
def test_svg_selected_tick_shows_only_its_rotation(
    diagram_type: Literal["timeline-svg", "timeslice-svg"],
):
    c = Circuit("T 0\nTICK\nR_YY(-0.125) 0 1\nTICK\nR_X(0.5) 0")
    labels = _labels(str(c.diagram(diagram_type, tick=1)))
    assert labels.count("RY") == 2
    assert labels.count("-0.125π") == 1
    assert "T" not in labels and "RX" not in labels


def test_svg_noise_and_unknown_tags_are_preserved():
    circuit = stim.Circuit("I[unknown] 0 1\nI_ERROR(0.25) 0\nI[R_Z(2.5e-1)] 1")
    labels = _labels(str(render_svg(circuit, "timeline-svg")))
    assert labels.count("I") == 2
    assert "0.25" in labels
    assert "RZ" in labels and "2.5e-1π" in labels


def test_timeslice_svg_passes_rows_and_preserves_notebook_sizing():
    c = Circuit("T 0\nTICK\nT_DAG 1")
    horizontal = c.diagram("timeslice-svg", tick=range(2), rows=1, height=225)
    vertical = c.diagram("timeslice-svg", tick=range(2), rows=2)
    horizontal_width = _width_from_viewbox(str(horizontal), 225)
    vertical_width = _width_from_viewbox(str(vertical), 225)
    assert horizontal_width is not None and vertical_width is not None
    assert horizontal_width > vertical_width
    assert "height:225px" in horizontal._repr_html_()


def test_timeslice_separates_operations_that_reuse_a_qubit():
    circuit = Circuit("T 0\nR_Z(0.125) 0\nTICK\nH 0")
    labels = _labels(str(circuit.diagram("timeslice-svg", tick=0)))
    assert {"Tick 0 / 1", "Tick 0 / 2", "T", "RZ", "0.125π"} <= set(labels)
    assert "H" not in labels


def test_selected_timeline_iteration_keeps_measurement_numbering():
    circuit = Circuit("REPEAT 3 {\nR_X(0.25) 0\nM 0\nTICK\n}\nH 0")
    labels = _labels(str(circuit.diagram("timeline-svg", tick=2)))
    assert {"RX", "0.25π", "rec[2]"} <= set(labels)
    assert "H" not in labels and "REP3" not in labels


@pytest.mark.parametrize("diagram_type", ["timeline-svg", "timeslice-svg"])
def test_render_svg_labels_all_gates(
    diagram_type: Literal["timeline-svg", "timeslice-svg"],
):
    c = Circuit("""
        S[T] 0
        TICK
        S_DAG[T] 1
        TICK
        I[R_Z(theta=0.25*pi)] 0
        I[R_X(theta=0.5*pi)] 1
        I[R_Y(theta=-0.75*pi)] 2
        TICK
        I[U3(theta=0.1*pi, phi=0.2*pi, lambda=0.3*pi)] 0
        """)
    labels = _labels(str(c.diagram(diagram_type)))
    assert {"T", "T†", "RX", "RY", "RZ", "U3"} <= set(labels)
    assert {"0.25π", "0.5π", "-0.75π"} <= set(labels)
    for angle in ("0.1π", "0.2π", "0.3π"):
        assert any(angle in label for label in labels)


@pytest.mark.parametrize("diagram_type", ["timeline-svg", "timeslice-svg"])
def test_render_svg_tpp_labels(
    diagram_type: Literal["timeline-svg", "timeslice-svg"],
):
    c = Circuit("""
        TPP X0*Y1*Z2
        TICK
        TPP_DAG Z0*X1
        """)
    labels = _labels(str(c.diagram(diagram_type)))
    assert {"TPPX", "TPPY", "TPPZ", "TPP†Z", "TPP†X"} <= set(labels)
    assert not any(label.startswith("SPP") for label in labels)


def test_render_svg_mixed_spp_and_tpp():
    c = Circuit("""
        SPP X0*Z1
        TICK
        TPP Y0*Z1
        """)
    html = str(c.diagram("timeline-svg"))

    # Both SPP and TPP labels should appear
    assert "SPP" in html
    assert "TPP" in html


def test_diagram_repeat_block():
    c = Circuit("""
        T 0
        REPEAT 100 {
            T 0
        }
    """)
    diagram = c.diagram("timeline-svg", height=150)
    assert "REP100" in str(diagram)
