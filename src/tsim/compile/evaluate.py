"""Evaluation of compiled scalar graphs using exact arithmetic."""

import functools
import operator

import jax
import jax.numpy as jnp
from jax import Array

from tsim.compile.compile import CompiledScalarGraphs
from tsim.core.exact_scalar import ExactScalarArray


@jax.jit
def evaluate_scaled(
    circuit: CompiledScalarGraphs, param_vals: Array
) -> tuple[Array, Array]:
    """Evaluate compiled circuit, keeping the power of two out of the float.

    Each exact term family (``NodePhases``, ``PhaseTerms``, ``PiProducts``,
    ``PhasePairs``) computes its own contribution via ``.evaluate(param_vals)``.
    This function multiplies those together with the per-graph
    ``ScalarPrefactor`` and merges ``power2`` into the exponent of the exact
    product, so the powers of two cannot overflow or underflow separately. Any
    approximate floatfactor is multiplied in afterwards. The floating-point
    ``FloatTerms`` family (angles that are not multiples of π/4) is multiplied
    in only when the circuit has float terms.

    The result is ``value * 2**exponent`` per sample with an integer exponent.
    The marginal probability of a few hundred output bits is far below the
    smallest float32, and a sampler only needs ratios of such numbers.

    Args:
        circuit: Compiled circuit representation.
        param_vals: Bits of the compiled parameters (error-basis bits, then
            output bits), shape ``(batch_size, n_params)``.

    Returns:
        Tuple ``(value, exponent)``: a complex array and an int32 array, both of
        shape ``(batch_size,)``.

    """
    prefactor = circuit.prefactor
    if prefactor.power2.shape[0] == 0:
        batch_size = param_vals.shape[0]
        return (
            jnp.zeros(batch_size, dtype=jnp.complex64),
            jnp.zeros(batch_size, dtype=jnp.int32),
        )

    exact_prefactor = ExactScalarArray(prefactor.floatfactor, prefactor.power2)

    total = functools.reduce(
        operator.mul,
        [
            circuit.node_phases.evaluate(param_vals),
            circuit.phase_terms.evaluate(param_vals),
            circuit.pi_products.evaluate(param_vals),
            circuit.phase_pairs.evaluate(param_vals),
            exact_prefactor,
        ],
    )
    if not prefactor.has_approximate_floatfactors and not circuit.has_float_terms:
        return total.sum().to_scaled()

    values, powers = total.to_scaled()
    values = (
        values
        * circuit.float_terms.evaluate(param_vals)
        * prefactor.approximate_floatfactors
    )
    # NOTE: the largest power of a nonzero term is the common exponent; terms far
    # below it may vanish in the sum, as they would against that term anyway.
    nonzero = values != 0
    exponent = jnp.max(
        jnp.where(nonzero, powers, jnp.iinfo(jnp.int32).min), axis=-1, keepdims=True
    )
    exponent = jnp.where(jnp.any(nonzero, axis=-1, keepdims=True), exponent, 0)
    scale = jnp.pow(2.0, jnp.where(nonzero, powers - exponent, 0))
    return jnp.sum(values * scale, axis=-1), exponent[..., 0]


@jax.jit
def evaluate(circuit: CompiledScalarGraphs, param_vals: Array) -> Array:
    """Evaluate compiled circuit with batched parameter values.

    The floating-point value of :func:`evaluate_scaled`. It underflows to zero
    below the smallest float; use ``evaluate_scaled`` where that can happen.

    Args:
        circuit: Compiled circuit representation.
        param_vals: Bits of the compiled parameters (error-basis bits, then
            output bits), shape ``(batch_size, n_params)``.

    Returns:
        Complex array of shape ``(batch_size,)``: the summed scalars per sample.

    """
    value, exponent = evaluate_scaled(circuit, param_vals)
    return value * jnp.pow(2.0, exponent)
