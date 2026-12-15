"""compile_scalars: compiled evaluation equals zxparam's Scalar.evaluate."""

import itertools
import random
from fractions import Fraction

import jax.numpy as jnp
import numpy as np
import pytest
from zxparam import Dyadic, Scalar
from zxparam.phase import Bit
from zxparam.terms import NodeTerm, PhasePair, PhaseTerm, PiPair

from tsim.compile.compile import compile_scalars
from tsim.compile.evaluate import _sum_scaled, evaluate, evaluate_scaled

BITS: tuple[Bit, Bit] = (0, 1)
PARAM_IDS = [3, 7, 11]
EXACT = [Fraction(k, 4) for k in range(-8, 8)]
OTHER = [Fraction(1, 10), Fraction(3, 7), Fraction(-5, 6)]
SETS = [frozenset(), frozenset({3}), frozenset({7, 11}), frozenset({3, 7, 11})]


def _compiled(scalars: list[Scalar], param_ids: list[int]) -> np.ndarray:
    n = len(param_ids)
    rows = np.array(list(itertools.product(BITS, repeat=n)), dtype=np.uint8)
    rows = rows.reshape(2**n, n)
    return np.asarray(evaluate(compile_scalars(scalars, param_ids), jnp.asarray(rows)))


def _expected(scalars: list[Scalar], param_ids: list[int]) -> np.ndarray:
    return np.array(
        [
            sum(s.evaluate(dict(zip(param_ids, bits, strict=True))) for s in scalars)
            for bits in itertools.product(BITS, repeat=len(param_ids))
        ]
    )


def _assert_matches(scalars: list[Scalar], param_ids: list[int] = PARAM_IDS) -> None:
    got = _compiled(scalars, param_ids)
    want = _expected(scalars, param_ids)
    scale = max(1.0, float(np.abs(want).max()))
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4 * scale)


def _random_scalar(rng: random.Random, angles: list[Fraction]) -> Scalar:
    return Scalar(
        base=Dyadic(
            rng.randint(-3, 3) or 1,
            rng.randint(-2, 2),
            rng.randint(-2, 2),
            rng.randint(-2, 2),
            rng.randint(-3, 3),
        ),
        nodes=[
            NodeTerm(rng.choice(angles), rng.choice(SETS))
            for _ in range(rng.randint(0, 3))
        ],
        phases=[
            PhaseTerm(rng.choice(angles), rng.choice(SETS))
            for _ in range(rng.randint(0, 3))
        ],
        pi_pairs=[
            PiPair(rng.choice(SETS[1:]), rng.choice(SETS[1:]))
            for _ in range(rng.randint(0, 2))
        ],
        phase_pairs=[
            PhasePair(
                rng.choice(angles),
                rng.choice(angles),
                rng.choice(SETS),
                rng.choice(SETS),
            )
            for _ in range(rng.randint(0, 2))
        ],
        phase=rng.choice(angles),
    )


def test_empty_list_compiles_to_zero():
    compiled = compile_scalars([], [3])
    assert compiled.num_graphs == 0
    assert compiled.prefactor.floatfactor.shape == (0, 4)
    result = evaluate(compiled, jnp.ones((5, 1), dtype=jnp.uint8))
    np.testing.assert_array_equal(np.asarray(result), np.zeros(5, dtype=complex))


def test_zero_scalars_are_dropped():
    zero = Scalar(base=Dyadic.zero())
    assert compile_scalars([zero, Scalar.one()], []).num_graphs == 1


@pytest.mark.parametrize("seed", range(20))
def test_scalars_with_pi_over_four_angles_match(seed):
    rng = random.Random(seed)
    scalars = [_random_scalar(rng, EXACT) for _ in range(rng.randint(1, 4))]
    _assert_matches(scalars)
    assert not compile_scalars(scalars, PARAM_IDS).has_float_terms


@pytest.mark.parametrize("seed", range(20))
def test_scalars_with_other_angles_match(seed):
    rng = random.Random(1000 + seed)
    scalars = [_random_scalar(rng, EXACT + OTHER) for _ in range(rng.randint(1, 4))]
    _assert_matches(scalars)


def test_phase_terms_with_one_mask_are_combined():
    s = Scalar(
        base=Dyadic.one(),
        phases=[
            PhaseTerm(Fraction(1, 2), frozenset({3})),
            PhaseTerm(Fraction(1, 2), frozenset({3})),
        ],
    )
    compiled = compile_scalars([s], [3])
    assert compiled.phase_terms.coeffs.shape == (1, 1)
    assert int(compiled.phase_terms.coeffs[0, 0]) == 4
    _assert_matches([s], [3])


@pytest.mark.parametrize("phase", [Fraction(-1, 4), Fraction(9, 4), Fraction(5, 4)])
def test_pi_over_four_global_phases_stay_exact(phase):
    scalars = [Scalar(base=Dyadic.one(), phase=phase)]
    assert not compile_scalars(scalars, []).prefactor.has_approximate_floatfactors
    _assert_matches(scalars, [])


def test_a_parameter_without_a_column_raises():
    s = Scalar(base=Dyadic.one(), nodes=[NodeTerm(Fraction(0), frozenset({99}))])
    with pytest.raises(KeyError):
        compile_scalars([s], [3])


def test_coefficients_beyond_int32_raise():
    with pytest.raises(OverflowError):
        compile_scalars([Scalar(base=Dyadic(2**31 + 1, 0, 0, 0, 0))], [])


def test_power_of_two_is_merged_before_float_conversion():
    p = frozenset({3})
    s = Scalar(
        base=Dyadic(1, 0, 0, 0, -140),
        nodes=[NodeTerm(Fraction(0), p) for _ in range(140)],
        phases=[PhaseTerm(Fraction(1, 10), p)],
    )
    got = _compiled([s], [3])
    assert np.isfinite(got).all()
    _assert_matches([s], [3])


def test_parameter_free_phase_pairs_with_other_angles_stay_approximate():
    pair = PhasePair(Fraction(1, 3), Fraction(1, 5), frozenset(), frozenset())
    s = Scalar(base=Dyadic.one(), phase_pairs=[pair])
    assert compile_scalars([s], []).prefactor.has_approximate_floatfactors
    _assert_matches([s], [])


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("angles", [EXACT, EXACT + OTHER])
def test_scaled_evaluation_is_the_same_number(seed, angles):
    rng = random.Random(seed)
    scalars = [_random_scalar(rng, angles) for _ in range(rng.randint(1, 4))]
    compiled = compile_scalars(scalars, PARAM_IDS)
    rows = np.array(list(itertools.product(BITS, repeat=3)), dtype=np.uint8)

    value, exponent = evaluate_scaled(compiled, jnp.asarray(rows))
    got = np.asarray(value) * 2.0 ** np.asarray(exponent, dtype=float)
    want = np.asarray(evaluate(compiled, jnp.asarray(rows)))
    scale = max(1.0, float(np.abs(want).max()))
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5 * scale)


@pytest.mark.parametrize("seed", range(10))
def test_scaled_evaluation_with_float_terms_returns_a_value_of_order_one(seed):
    rng = random.Random(seed)
    scalars = [_random_scalar(rng, OTHER) for _ in range(rng.randint(1, 4))]
    compiled = compile_scalars(scalars, PARAM_IDS)
    assert compiled.has_float_terms
    rows = np.array(list(itertools.product(BITS, repeat=3)), dtype=np.uint8)

    value, exponent = evaluate_scaled(compiled, jnp.asarray(rows))
    value, exponent = np.asarray(value), np.asarray(exponent)
    size = np.maximum(np.abs(np.real(value)), np.abs(np.imag(value)))
    assert np.all((size == 0) | ((size >= 0.5) & (size < 1)))
    assert np.all(exponent[size == 0] == 0)


def test_terms_are_compared_by_size_not_by_their_power_alone():
    # two terms of 0.5 each: a small float factor on a large power, and a large
    # coefficient on a small power
    values = jnp.asarray([[2.0**-125, 2.0**30 + 1]], dtype=jnp.complex64)
    powers = jnp.asarray([[124, -31]], dtype=jnp.int32)

    value, exponent = _sum_scaled(values, powers)
    got = complex(np.asarray(value)[0]) * 2.0 ** int(np.asarray(exponent)[0])
    assert got == pytest.approx(1.0, rel=1e-6)


def test_scaled_evaluation_of_no_graphs_is_zero():
    value, exponent = evaluate_scaled(
        compile_scalars([], [3]), jnp.ones((5, 1), dtype=jnp.uint8)
    )
    np.testing.assert_array_equal(np.asarray(value), np.zeros(5, dtype=complex))
    np.testing.assert_array_equal(np.asarray(exponent), np.zeros(5, dtype=int))
