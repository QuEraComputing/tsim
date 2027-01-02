"""``GraphBuilder``: the ZX graph of a Stim circuit and its bookkeeping.

``GraphBuilder`` owns the graph while a circuit is parsed: wire ends,
measurement records, error bits, pending correlated errors, and detectors and
observables. The gate library (``tsim.core.instructions``) builds on its
methods and never adds vertices itself; ``build`` returns the finished open or
closed graph.

Qubit wires are quantum. Every wire vertex starts as a quantum boundary, and
gates turn a wire's trailing boundary into a spider in place (see
``GraphBuilder.spider``), so the spider stays quantum. Only measurements
(``merge_mirror_copies``) and detector and observable annotations create
classical vertices. NOTE: zxparam's ``Graph.add_vertex`` defaults to the
classical domain, so wire vertices are only ever added here.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Literal, NamedTuple, get_args

import numpy as np
from zxparam import Domain, EdgeType, Graph, Phase, Vertex, VertexType

from tsim.noise.channels import (
    chain_error_probs,
    channel_num_bits,
    correlated_error_probs,
)

HELPER_LANE = -1
"""Qubit index, and row, of the helper wire used by MPP, MPAD and heralded channels."""

MAX_CORRELATED_ERROR_BITS = 20
"""Most error bits of an E/ELSE_CORRELATED_ERROR chain's channel (``2^20`` outcomes).

NOTE: channel simplification and the sampling tables visit every outcome of a
channel, so compiling a 22-bit chain takes about a minute and 5 GB.
"""

ANNOTATION_ROW = -2.0
"""Row of the detector and observable spiders, above the helper wire."""

Outputs = Literal["detectors", "records", "none"]
"""The classical outputs of a built graph (see ``GraphBuilder.build``)."""


class Site(NamedTuple):
    """Where a noise channel sits in the flattened circuit.

    Attributes:
        instruction: Index of its instruction in the flattened circuit.
        start: Index of its first target in the instruction.
        end: One past the index of its last target.
        record: Index of the measurement record it flips, if it flips one.

    """

    instruction: int
    start: int
    end: int
    record: int


def error_phase(error_bit: int) -> Phase:
    """Return the phase of a noise spider for error bit ``error_bit`` (ID = bit)."""
    # NOTE: zxparam takes an int value about 3x faster than a Fraction, though its
    # stub asks for a Fraction, and a circuit has a noise spider per error bit.
    return Phase(0, frozenset({error_bit}))  # pyright: ignore[reportArgumentType]


@dataclass
class _ChainRun:
    """The pending chain's noise spiders on a wire since anything else acted on it.

    Attributes:
        newest: The last of the spiders, joined to the wire's trailing boundary.
        spiders: The chain's spider index of each spider type, at most one each.

    """

    newest: Vertex
    spiders: dict[VertexType, int]


def _move_label(g: Graph, source: Vertex, target: Vertex) -> None:
    """Move the display label of ``source`` to ``target``."""
    g.set_vertex_label(target, g.vertex_label(source))
    g.set_vertex_label(source, None)


class GraphBuilder:
    """Builds the ZX graph of a Stim circuit, with quantum wires and classical records.

    Qubit wires are quantum; measurement records, detectors and observables are
    classical spiders, read through the properties below (their labels are only
    for display). ``build`` returns the finished open or closed graph.
    """

    def __init__(self) -> None:
        """Start an empty circuit."""
        self._graph = Graph()
        self._records: list[Vertex] = []
        self._silent_records: list[Vertex] = []
        self._detectors: list[Vertex] = []
        self._observables: dict[int, Vertex] = {}
        self._annotation_next: dict[float, float] = {}
        """The reserved annotation columns, each mapped to a later column ``d`` such
        that ``c, c + 1, …, d - 1`` are all reserved (see ``_annotation_col``)."""
        self._annotation_end: float = 0
        """One past the last reserved annotation column, or 0 before the first (no
        annotation column is negative, since records are in column 1 or later)."""
        self._first_vertex: dict[int, Vertex] = {}
        self._last_vertex: dict[int, Vertex] = {}
        self._channel_probs: list[np.ndarray] = []
        self._channel_sites: list[Site] = []
        self._chain_links: dict[int, list[tuple[int, Site]]] = {}
        self._chain_sites: list[Site] = []
        self._num_error_bits = 0
        self.position: tuple[int, int, int] = (-1, 0, 0)
        """Instruction index and target range that the parser is at."""
        self._correlated_error_probs: list[float] = []
        self._chain_spiders: list[Vertex] = []
        self._chain_toggles: list[set[int]] = []
        self._chain_runs: dict[Vertex, _ChainRun] = {}

    @property
    def graph(self) -> Graph:
        """The live graph built so far, for inspection in tests and debugging.

        Changing it directly bypasses the builder's bookkeeping, so everything
        else should use the copies that ``build`` returns.
        """
        return self._graph

    @property
    def records(self) -> list[Vertex]:
        """The measurement record spiders, in record order (``rec[i]``)."""
        return list(self._records)

    @property
    def num_records(self) -> int:
        """The number of measurement records so far."""
        return len(self._records)

    @property
    def detectors(self) -> list[Vertex]:
        """The detector spiders, in order (``det[i]``)."""
        return list(self._detectors)

    @property
    def observables(self) -> list[Vertex]:
        """The observable spiders, sorted by index (``obs[k]``)."""
        return [self._observables[i] for i in sorted(self._observables)]

    @property
    def channel_probs(self) -> list[np.ndarray]:
        """Each noise channel's distribution over its error bits, in bit order."""
        self._check_finalized()
        return list(self._channel_probs)

    @property
    def channel_sites(self) -> list[Site]:
        """Each noise channel's place in the flattened circuit.

        A correlated-error chain is at its first link; ``chain_links`` has the
        others.
        """
        self._check_finalized()
        return list(self._channel_sites)

    @property
    def chain_links(self) -> dict[int, list[tuple[int, Site]]]:
        """The links of each correlated-error chain, by channel.

        A link is the channel outcome in which it alone fires, and its site.
        """
        self._check_finalized()
        return dict(self._chain_links)

    def _site(self) -> Site:
        """Return the site of a channel added at the parser's position."""
        return Site(*self.position, len(self._records))

    @property
    def num_error_bits(self) -> int:
        """The number of error bits, which are the error parameter IDs."""
        self._check_finalized()
        return self._num_error_bits

    def _check_finalized(self) -> None:
        """Raise if a correlated error still waits for its error bits."""
        if self._correlated_error_probs:
            raise RuntimeError(
                "a correlated error is pending; call finalize_correlated_error() first"
            )

    # -------------------------------------------------------------------------
    # Wires
    # -------------------------------------------------------------------------

    def _last_col(self, qubit: int) -> float:
        """Get the column of the last vertex for a qubit."""
        return self._graph.col(self._last_vertex[qubit])

    def _last_edge(self, qubit: int) -> tuple[Vertex, Vertex]:
        """Get the last edge for a qubit."""
        edges = self._graph.incident_edges(self._last_vertex[qubit])
        assert len(edges) == 1
        return edges[0]

    def _add_quantum_boundary(self, qubit: int, col: float | None = None) -> Vertex:
        """Add a dummy quantum boundary vertex at the end of a qubit's wire."""
        if col is None:
            col = self._last_col(qubit) + 1
        v = self._graph.add_vertex(
            VertexType.BOUNDARY, col=col, row=qubit, domain=Domain.QUANTUM
        )
        self._last_vertex[qubit] = v
        return v

    def _add_lane(self, qubit: int) -> Vertex:
        """Initialize a qubit lane: two quantum boundaries joined by a wire."""
        v1 = self._graph.add_vertex(
            VertexType.BOUNDARY, col=0, row=qubit, domain=Domain.QUANTUM
        )
        self._first_vertex[qubit] = v1
        self._graph.add_edge(v1, self._add_quantum_boundary(qubit, col=1))
        return v1

    def _ensure_lane(self, qubit: int) -> None:
        """Ensure qubit lane exists."""
        if qubit not in self._last_vertex:
            self._add_lane(qubit)

    def spider(
        self,
        qubit: int,
        vertex_type: VertexType,
        phase: Phase | Fraction | None = None,
        *,
        col: float | None = None,
    ) -> Vertex:
        """Turn the trailing boundary of a qubit's wire into a quantum spider.

        The spider keeps the boundary's quantum domain, moves to column ``col``
        if given, and a new quantum boundary is appended after it. Returns the
        spider.
        """
        self._ensure_lane(qubit)
        v1 = self._last_vertex[qubit]
        self._graph.set_vertex_type(v1, vertex_type)
        if col is not None:
            self._graph.set_col(v1, col)
        if phase is not None:
            self._graph.set_phase(v1, phase)
        v2 = self._add_quantum_boundary(qubit)
        self._graph.add_edge(v1, v2)
        return v1

    def hadamard(self, qubit: int) -> None:
        """Apply a Hadamard gate by toggling the wire's trailing edge."""
        self._ensure_lane(qubit)
        self._graph.toggle_edge(*self._last_edge(qubit))

    def advance(self, qubit: int) -> None:
        """Move the wire's end one column (the identity gate)."""
        self._ensure_lane(qubit)
        v = self._last_vertex[qubit]
        self._graph.set_col(v, self._last_col(qubit) + 1)

    def swap(self, qubit1: int, qubit2: int) -> None:
        """Swap two wires by exchanging their ends (and rows)."""
        self._ensure_lane(qubit1)
        self._ensure_lane(qubit2)

        v1 = self._last_vertex[qubit1]
        v2 = self._last_vertex[qubit2]
        self._last_vertex[qubit1] = v2
        self._last_vertex[qubit2] = v1

        # NOTE: both wire ends move to the later column first, so neither lands on
        # a position the other lane already uses.
        col = max(self._graph.col(v1), self._graph.col(v2))
        self._graph.set_col(v1, col)
        self._graph.set_col(v2, col)
        self._graph.set_row(v1, qubit2)
        self._graph.set_row(v2, qubit1)

    def tick(self) -> None:
        """Align all wire ends to the same column."""
        if len(self._last_vertex) == 0:
            return
        col = max(self._last_col(q) for q in self._last_vertex)
        for q in self._last_vertex:
            self._graph.set_col(self._last_vertex[q], col)

    def cx(
        self,
        control: int,
        target: int,
        classically_controlled: list[bool] | None = None,
    ) -> None:
        """Apply CNOT; ``classically_controlled`` marks record targets (``rec[-k]``)."""
        self._controlled(
            VertexType.X, EdgeType.SIMPLE, control, target, classically_controlled
        )

    def cz(
        self,
        control: int,
        target: int,
        classically_controlled: list[bool] | None = None,
    ) -> None:
        """Apply CZ; ``classically_controlled`` marks record targets (``rec[-k]``)."""
        if classically_controlled and classically_controlled[1]:
            if classically_controlled[0]:
                # NOTE: a CZ between two measurement records only phases classical
                # bits, so it does nothing (as in Stim).
                return
            # NOTE: CZ is symmetric, so the record becomes the control.
            classically_controlled = classically_controlled[::-1]
            control, target = target, control
        self._controlled(
            VertexType.Z, EdgeType.HADAMARD, control, target, classically_controlled
        )

    def _controlled(
        self,
        vertex_type: VertexType,
        edge_type: EdgeType,
        control: int,
        target: int,
        classically_controlled: list[bool] | None,
    ) -> None:
        """Join a Z spider on the control to a ``vertex_type`` spider on the target.

        A classical control is a measurement record, which is joined to the
        target spider directly; only the control may be a record.
        """
        m_vertex: Vertex | None = None
        if classically_controlled and any(classically_controlled):
            assert len(classically_controlled) == 2
            if classically_controlled[1]:
                raise ValueError("Measurement record editing is not supported.")
            m_vertex = self._records[control]
            control = int(self._graph.row(m_vertex))
        self._ensure_lane(control)
        self._ensure_lane(target)

        col = max(self._last_col(control), self._last_col(target))
        v1 = self.spider(control, VertexType.Z, col=col)
        if control == target:
            col += 1
        v2 = self.spider(target, vertex_type, col=col)
        self._graph.add_edge(v1 if m_vertex is None else m_vertex, v2, edge_type)
        self._graph.mul_sqrt2(1, Domain.QUANTUM)

    # -------------------------------------------------------------------------
    # Measurement and reset
    # -------------------------------------------------------------------------

    def measure(self, qubit: int, *, silent: bool = False) -> Vertex:
        """Measure a qubit in the Z basis and record it as ``rec[i]``.

        A silent measurement is not recorded; it is labelled ``m[i]``. Returns
        the measurement's classical spider.
        """
        self._ensure_lane(qubit)
        v1 = self._last_vertex[qubit]
        self._graph.set_vertex_type(v1, VertexType.Z)
        self._graph.merge_mirror_copies(v1)
        if not silent:
            self._graph.set_vertex_label(v1, f"rec[{len(self._records)}]")
            self._records.append(v1)
        else:
            self._graph.set_vertex_label(v1, f"m[{len(self._silent_records)}]")
            self._silent_records.append(v1)
        v2 = self._add_quantum_boundary(qubit)
        self._graph.add_edge(v1, v2)
        return v1

    def reset(self, qubit: int) -> None:
        """Reset a qubit to ``|0⟩``.

        If the qubit does not yet have a lane, create one in the reset state.
        Otherwise, silently measure the existing lane to trace out the previous
        state before reconnecting the qubit in the reset state.
        """
        if qubit not in self._last_vertex:
            self._graph.plug_basis(self._add_lane(qubit))
            return
        self.measure(qubit, silent=True)
        col = self._last_col(qubit)
        v1 = self._last_vertex[qubit]
        (v2,) = self._graph.neighbors(v1)
        self._graph.remove_edge(v1, v2)
        self._graph.plug_basis(v1)
        v3 = self._add_quantum_boundary(qubit, col + 1)
        self._graph.add_edge(v1, v3)

    # -------------------------------------------------------------------------
    # Noise
    # -------------------------------------------------------------------------

    def add_channel(self, probs: np.ndarray) -> int:
        """Record a noise channel and allocate its error bits.

        ``probs`` is the channel's distribution over its ``k`` error bits, so it
        has ``2^k`` entries. Returns the first bit; the channel owns bits
        ``first … first + k − 1``. Raises ``ValueError`` if the number of
        entries is not a power of two.
        """
        num_bits = channel_num_bits(probs)
        first = self._num_error_bits
        self._channel_probs.append(probs)
        self._channel_sites.append(self._site())
        self._num_error_bits += num_bits
        return first

    def correlated_error(
        self,
        qubits: list[int],
        types: list[Literal["X", "Y", "Z"]],
        p: float,
    ) -> None:
        """Add a correlated error term affecting multiple qubits with given Pauli types.

        The term is the next link of the pending chain. It flips one noise spider
        per Pauli component (X or Z on a qubit), reusing the chain's spider of
        that component while nothing else has acted on the wire since (see
        ``_chain_spider``). The spiders get their error bits in
        ``finalize_correlated_error``, which must run before the graph is built.
        Raises ``ValueError``, and changes nothing, if ``qubits`` and ``types``
        differ in length.
        """
        targets = list(zip(qubits, types, strict=True))
        term = len(self._correlated_error_probs)
        for qubit, type_ in targets:
            if type_ == "X" or type_ == "Y":
                self._chain_toggles[self._chain_spider(qubit, VertexType.X)] ^= {term}
            if type_ == "Z" or type_ == "Y":
                self._chain_toggles[self._chain_spider(qubit, VertexType.Z)] ^= {term}
        self._correlated_error_probs.append(p)
        self._chain_sites.append(self._site())

    def _chain_spider(self, qubit: int, vertex_type: VertexType) -> int:
        """Return the index of the pending chain's noise spider for a component.

        A chain shares a spider between its links while the wire still ends in
        the same boundary behind a plain edge: same-colour Pauli spiders there
        fuse, adding their phases, and an X and a Z one commute up to a sign,
        which cancels in the doubled diagram. NOTE: this relies on gates only
        changing a wire at its trailing boundary, which they replace (``spider``,
        ``measure``, ``reset``) or exchange (``swap``), or at its trailing edge,
        which ``hadamard`` toggles; and on vertex IDs never being reused.
        """
        self._ensure_lane(qubit)
        boundary = self._last_vertex[qubit]
        run = self._chain_runs.pop(boundary, None)
        if run is not None:
            assert self._graph.has_edge(run.newest, boundary)
            if self._graph.edge_type(run.newest, boundary) != EdgeType.SIMPLE:
                run = None
        if run is not None and vertex_type in run.spiders:
            self._chain_runs[boundary] = run
            return run.spiders[vertex_type]
        v = self.spider(qubit, vertex_type)
        index = len(self._chain_spiders)
        self._chain_spiders.append(v)
        self._chain_toggles.append(set())
        spiders = {} if run is None else run.spiders
        spiders[vertex_type] = index
        self._chain_runs[self._last_vertex[qubit]] = _ChainRun(v, spiders)
        return index

    def finalize_correlated_error(self) -> None:
        """Finalize the current correlated error channel.

        A chain of ``k`` links on ``c`` live noise spiders (those that some link
        flips) becomes a channel over ``min(c, k)`` error bits: one bit per
        spider if ``c < k``, so that link ``j`` sets the bits of the spiders it
        flips, and one bit per link otherwise, so that a spider's phase is the
        parity of the links that flip it. Clears the pending chain, also when it
        raises ``ValueError`` because the channel would have more than
        ``MAX_CORRELATED_ERROR_BITS`` bits.
        """
        probabilities = self._correlated_error_probs
        if not probabilities:
            return
        spiders, toggles = self._chain_spiders, self._chain_toggles
        sites = self._chain_sites
        self._chain_sites = []
        self._chain_spiders = []
        self._chain_toggles = []
        self._chain_runs = {}
        self._correlated_error_probs = []
        live = [i for i, links in enumerate(toggles) if links]
        k, c = len(probabilities), len(live)
        if min(c, k) > MAX_CORRELATED_ERROR_BITS:
            raise ValueError(
                f"an E/ELSE_CORRELATED_ERROR chain of {k} links on {c} Pauli "
                f"components needs 2^{min(c, k)} outcomes, more than the "
                f"2^{MAX_CORRELATED_ERROR_BITS} Tsim supports; independent E "
                "instructions approximate it to first order in p"
            )
        # NOTE: a chain that flips no spider, such as E(p) X0 X0, has no channel.
        if c == 0:
            return
        if c < k:
            masks = [0] * k
            for bit, i in enumerate(live):
                for term in toggles[i]:
                    masks[term] |= 1 << bit
            first = self.add_channel(chain_error_probs(masks, probabilities, c))
            for bit, i in enumerate(live):
                self._graph.set_phase(spiders[i], error_phase(first + bit))
        else:
            masks = [1 << term for term in range(k)]
            first = self.add_channel(correlated_error_probs(probabilities))
            for i in live:
                bits = frozenset(first + term for term in toggles[i])
                self._graph.set_phase(spiders[i], Phase(Fraction(0), bits))
        # NOTE: add_channel recorded the parser's position, which is past the chain.
        channel = len(self._channel_sites) - 1
        self._channel_sites[channel] = sites[0]
        self._chain_links[channel] = list(zip(masks, sites, strict=True))

    # -------------------------------------------------------------------------
    # Detectors and observables
    # -------------------------------------------------------------------------

    def add_detector(self, record_indices: list[int]) -> None:
        """Add a detector that XORs the given measurement records."""
        v0 = self._graph.add_vertex(
            VertexType.X,
            col=self._annotation_col(record_indices),
            row=ANNOTATION_ROW,
            domain=Domain.CLASSICAL,
            label=f"det[{len(self._detectors)}]",
        )
        for record_index in record_indices:
            self._xor_record(v0, record_index)
        self._detectors.append(v0)

    def include_observable(self, record_indices: list[int], index: int) -> None:
        """XOR the given measurement records into observable ``index``.

        The observable is created on first use, as in Stim's
        ``OBSERVABLE_INCLUDE``; with no records, that is all this does.
        """
        index = int(index)

        if index not in self._observables:
            v0 = self._graph.add_vertex(
                VertexType.X,
                col=self._annotation_col(record_indices),
                row=ANNOTATION_ROW,
                domain=Domain.CLASSICAL,
                label=f"obs[{index}]",
            )
            self._observables[index] = v0

        v0 = self._observables[index]
        for record_index in record_indices:
            self._xor_record(v0, record_index)

    def _annotation_col(self, record_indices: list[int]) -> float:
        """Reserve and return the column of a new detector or observable spider.

        It is the first free annotation column of ``c, c + 1, …``, where ``c`` is
        half a column before the earliest of the records. No records is valid Stim
        and represents a deterministic-zero annotation, which goes after every
        reserved column. The reserved columns are kept here rather than read off
        the graph, since annotation spiders never move.
        """
        if record_indices:
            col: float = (
                min(self._graph.col(self._records[i]) for i in record_indices) - 0.5
            )
        else:
            col = self._annotation_end
        # NOTE: following _annotation_next skips whole runs of reserved columns, and
        # pointing every column on the way past the new one keeps a round of many
        # detectors, which all start at the same column, linear. Stepping one column
        # at a time was quadratic: 2.7 s of cain_15to1_d9's 7.2 s compile.
        visited = [col]
        while col in self._annotation_next:
            col = self._annotation_next[col]
            visited.append(col)
        for c in visited:
            self._annotation_next[c] = col + 1
        self._annotation_end = max(self._annotation_end, col + 1)
        return col

    def _xor_record(self, annotation: Vertex, record_index: int) -> None:
        """Add measurement record ``record_index`` to the parity of ``annotation``.

        A record that is already in the parity cancels: its edge is removed rather
        than Hopf-cancelled by ``add_edge``, which would leave a scalar of 1/2 behind
        in graphs that drop the annotation.
        """
        record = self._records[record_index]
        if self._graph.has_edge(annotation, record):
            self._graph.remove_edge(annotation, record)
        else:
            self._graph.add_edge(annotation, record)

    # -------------------------------------------------------------------------
    # Building the graph
    # -------------------------------------------------------------------------

    def build(self, *, closed: bool, outputs: Outputs) -> Graph:
        """Return the circuit's graph with its wires closed or given ports.

        With ``closed=False``, qubit ``q``'s wire start, if it is still a
        boundary, gets input port ``-(q + 1)`` and its end gets output port
        ``q``. With ``closed=True``, wire starts that are still boundaries become
        ``|0⟩`` (a quantum X(0) spider) and wire ends are discarded. Helper lanes
        (negative indices, used by MPP, MPAD and heralded channels) are always
        discarded at the end.

        ``outputs`` picks the classical output boundaries, whose ports follow the
        qubit outputs (from 0 when closed):

        - ``"detectors"``: one per detector, then one per observable; the
          ``det[i]`` / ``obs[k]`` labels move to them.
        - ``"records"``: one per measurement record; the ``rec[i]`` labels move
          to them.
        - ``"none"``: no classical outputs.

        Detector and observable spiders are removed unless they are the outputs.
        In open graphs, measurement spiders that are not outputs keep their
        ``rec[i]`` / ``m[i]`` labels; closed graphs are meant to be reduced, so
        only their output boundaries carry labels, which survive reduction.

        An open graph's tensor is the circuit's channel together with the output
        bits; for bound error parameters, a closed graph's tensor is the joint
        distribution of its outputs. The builder is unchanged, so it can build
        again.
        """
        if outputs not in get_args(Outputs):
            raise ValueError(
                f"outputs must be one of {get_args(Outputs)}, got {outputs!r}"
            )
        self._check_finalized()
        g = self._graph.copy()
        self._align_wire_ends(g)
        if closed:
            for v in self._first_vertex.values():
                if g.vertex_type(v) == VertexType.BOUNDARY:
                    g.plug_basis(v)
            for v in self._last_vertex.values():
                g.discard(v)
            first_port = 0
        else:
            for q, v in self._first_vertex.items():
                if q >= 0 and g.vertex_type(v) == VertexType.BOUNDARY:
                    g.set_port(v, -(q + 1))
            for q, v in self._last_vertex.items():
                if q >= 0:
                    g.set_port(v, q)
                else:
                    g.discard(v)
            first_port = max((q for q in self._last_vertex if q >= 0), default=-1) + 1
        if outputs == "detectors":
            self._attach_detector_outputs(g, first_port)
        else:
            for v in [*self._detectors, *self.observables]:
                g.remove_vertex(v)
            if outputs == "records":
                self._attach_record_outputs(g, first_port)
        if closed:
            for v in [*self._records, *self._silent_records]:
                g.set_vertex_label(v, None)
        return g

    def _align_wire_ends(self, g: Graph) -> None:
        """Put every wire's last vertex in the same column (for drawing)."""
        if self._last_vertex:
            end = max(g.col(v) for v in self._last_vertex.values())
            for v in self._last_vertex.values():
                g.set_col(v, end)

    def _attach_detector_outputs(self, g: Graph, first_port: int) -> None:
        """Give every detector and observable spider a classical output boundary.

        Ports are ``first_port, first_port + 1, …``: detectors first, then
        observables in index order. Each spider is scaled so that, with its output
        leg, its tensor is exactly the parity of its measurement records. The
        spider's ``det[i]`` / ``obs[k]`` label moves to its boundary.
        """
        annotations = [(v, ANNOTATION_ROW - 1) for v in self._detectors]
        annotations += [(v, ANNOTATION_ROW - 1.5) for v in self.observables]
        for port, (v, row) in enumerate(annotations, start=first_port):
            # NOTE: an X spider with n legs is 2^(1 - n/2) times a parity check;
            # with its output leg, an annotation has degree + 1 legs.
            g.mul_sqrt2(g.degree(v) - 1)
            b = g.add_vertex(
                VertexType.BOUNDARY, col=g.col(v), row=row, domain=Domain.CLASSICAL
            )
            g.set_port(b, port)
            g.add_edge(v, b)
            _move_label(g, v, b)

    def _attach_record_outputs(self, g: Graph, first_port: int) -> None:
        """Give every measurement record a classical output boundary.

        Ports are ``first_port, first_port + 1, …`` in record order. The
        record's ``rec[i]`` label moves to its boundary.
        """
        for port, v in enumerate(self._records, start=first_port):
            # NOTE: half a row below its record, where no wire vertex sits.
            b = g.add_vertex(
                VertexType.BOUNDARY,
                col=g.col(v),
                row=g.row(v) + 0.5,
                domain=Domain.CLASSICAL,
            )
            g.set_port(b, port)
            g.add_edge(v, b)
            _move_label(g, v, b)
