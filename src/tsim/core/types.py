"""Core data types for the Tsim compilation and sampling pipeline.

This module defines immutable data structures that represent the different
stages of circuit compilation:

1. SamplingGraph: Result of parsing and reducing a circuit graph
2. CompiledComponent: A single compiled connected component
3. CompiledProgram: The full compiled circuit ready for sampling
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Literal

import equinox as eqx
import numpy as np
from jax import Array

if TYPE_CHECKING:
    from zxparam import Graph

    from tsim.compile.compile import CompiledScalarGraphs
    from tsim.core.params import ParamLayout
    from tsim.statevector.program import StatevectorComponent
    from tsim.utils.linalg import SparseGF2Matrix

SamplingStrategy = Literal["active_statevector", "cat5", "bss", "cutting"]
"""``"active_statevector"``, or a stabilizer-rank decomposition strategy."""

Device = Literal["auto", "cpu", "metal"]
"""Where ``"active_statevector"`` samples: ``"auto"`` picks a GPU when one can run it."""


@dataclass(frozen=True)
class SamplingGraph:
    """Result of the graph preparation phase for sampling.

    Contains all data structures needed for sampling. This represents a circuit
    that has been:
    1. Parsed from Stim format into a quantum/classical ZX graph (quantum
       wires, classical measurement records)
    2. Closed into a sampling graph with classical output boundaries
    3. Reduced via zxparam's full_reduce
    4. Had its error basis transformed (Gaussian elimination: e → f)

    Attributes:
        graph: The prepared quantum/classical ZX graph; its vertex parameters
            are error-basis bit IDs (``layout.basis(j)``).
        error_transform: Sparse binary matrix of shape (num_f, num_e) where entry
            [i, j] = 1 means f_i depends on e_j (i.e., f_i = XOR of e_j where
            matrix[i,j] = 1).
        channel_probs: List of probability arrays for error channels.
        num_outputs: Number of output vertices (measurements or detectors).
        num_detectors: Number of detector vertices.
        layout: Parameter IDs of the error, error-basis and output bits.
        sample_detectors: Whether outputs are detectors/observables rather than
            measurement records.

    """

    graph: Graph
    error_transform: SparseGF2Matrix
    channel_probs: list[np.ndarray]
    num_outputs: int
    num_detectors: int
    layout: ParamLayout
    sample_detectors: bool = True


class CompiledComponent(eqx.Module):
    """A single compiled connected component of a circuit.

    Each component is independent and can be sampled separately. The results
    are then combined according to output_indices.

    Attributes:
        output_indices: Which global output indices this component owns.
            Used to reassemble component outputs into the final result.
        f_selection: Indices into the global f_params array to select this
            component's required f-parameters. Shape: (num_f_for_component,)
        compiled_scalar_graphs: Compiled circuits for sampling. For sequential mode:
            - compiled_scalar_graphs[0]: Normalization (no outputs plugged)
            - compiled_scalar_graphs[i]: First i outputs plugged
            For joint mode:
            - compiled_scalar_graphs[0]: Normalization
            - compiled_scalar_graphs[1]: All outputs plugged

    """

    output_indices: tuple[int, ...] = eqx.field(static=True)
    f_selection: Array
    compiled_scalar_graphs: tuple[CompiledScalarGraphs, ...]

    norm_warning_threshold: ClassVar[float] = 1e-5
    """Largest normalization deviation that sampling tolerates without a warning."""


@dataclass(frozen=True)
class CompiledProgram:
    """A fully compiled circuit program ready for sampling.

    This is the result of compiling a SamplingGraph and contains everything
    needed to sample from the circuit.

    Attributes:
        components: The compiled components, sorted by number of outputs:
            stabilizer-rank ``CompiledComponent``s or ``StatevectorComponent``s.
        direct_f_indices: Precomputed f-parameter indices for direct components;
            -1 denotes a constant output whose value is its direct flip.
        direct_flips: Precomputed flip flags for direct components.
        output_order: Maps concatenated position to original output index.
            The first ``len(direct_f_indices)`` entries correspond to direct
            components; the remainder to compiled components.
        output_reindex: Precomputed ``argsort(output_order)`` permutation,
            or ``None`` when the outputs are already in order.
        num_outputs: Total number of outputs across all components.
        num_detectors: Number of detector outputs (for detector sampling).
        sample_detectors: Whether outputs are detectors/observables rather than
            measurement records.

    """

    components: tuple[CompiledComponent | StatevectorComponent, ...]
    direct_f_indices: np.ndarray
    direct_flips: np.ndarray
    output_order: np.ndarray
    output_reindex: np.ndarray | None
    num_outputs: int
    num_detectors: int
    sample_detectors: bool = True
