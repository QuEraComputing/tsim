"""SplitMix64 random numbers for numba kernels.

A kernel reads a stream at any index: draw ``n`` of the stream ``seed`` is the
output of ``splitmix64(seed + n * GOLDEN)``. Seeding each block of work with its
own 64-bit seed makes its numbers independent of how the blocks are scheduled
across threads.
"""

from collections.abc import Callable

import numpy as np
from numba import types
from numba.extending import intrinsic

from tsim.utils.kernels import jit, lower_to

GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_LN2_HI = 6.93147180369123816490e-01
_LN2_LO = 1.90821492927058770002e-10
_SQRT_HALF_BITS = np.uint64(0x3FE6A09E667F3BCD)


@jit
def splitmix64(state: np.uint64) -> tuple[np.uint64, np.uint64]:
    """Advance a SplitMix64 state; return it and the next 64-bit output.

    ``splitmix64(seed + n * GOLDEN)`` is the stream's ``n + 1``-th output, so a
    kernel can also read the stream at any index.
    """
    state += GOLDEN
    z = (state ^ (state >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return state, z ^ (z >> np.uint64(31))


def _float_bits(x: float) -> np.uint64:
    """Return the bits of the float ``x``."""
    return np.float64(x).view(np.uint64)


def _bits_float(bits: np.uint64) -> float:
    """Return the float whose bits are ``bits``."""
    return float(np.uint64(bits).view(np.float64))


def _divide(a: float, b: float) -> float:
    """Return ``a / b`` of two floats."""
    return a / b


def _bitcast(source, target) -> Callable:
    """Return a numba intrinsic that reinterprets a ``source`` value's bits as ``target``."""

    def typer(typingctx, x):
        def codegen(context, builder, signature, args):
            return builder.bitcast(args[0], context.get_value_type(target))

        return target(source), codegen

    return intrinsic(typer)


@intrinsic
def _divide_intrinsic(typingctx, a, b):
    """Return ``a / b`` of two floats, without numba's check for a zero divisor."""

    def codegen(context, builder, signature, args):
        return builder.fdiv(*args)

    return types.float64(types.float64, types.float64), codegen


# NOTE: kernels compile these functions to the intrinsics; tests run the kernels
# as Python (``py_func``) through the plain functions. Numba's division checks
# for a zero divisor, a branch that keeps LLVM from vectorizing a loop over log1m.
lower_to(_float_bits, _bitcast(types.float64, types.uint64))
lower_to(_bits_float, _bitcast(types.uint64, types.float64))
lower_to(_divide, _divide_intrinsic)


@jit(contract=True)
def log1m(x: float) -> float:
    """Return log(1 - x) for x in [0, 1), within a few ulp of ``np.log1p(-x)``.

    It is inlined, unlike libm's log1p, and has no branch, so loops over it
    vectorize. With 1 - x = 2^e m, m in [sqrt(1/2), sqrt(2)), log(1 - x) =
    e log 2 + 2 atanh(s) with s = (m - 1)/(m + 1), summed to s^21 (|s| < 0.172).
    When e = 0, s = -x/(2 - x) is taken from x itself, so a small x keeps its
    precision. For x = 1 it returns about -709, not -inf.
    """
    # NOTE: subtracting the bits of sqrt(1/2) from those of 1 - x leaves e in the
    # exponent field; adding them back to the 52 bits below gives m.
    offset = _float_bits(1.0 - x) - _SQRT_HALF_BITS
    e = np.int64(offset) >> np.int64(52)
    m = _bits_float((offset & np.uint64(0x000FFFFFFFFFFFFF)) + _SQRT_HALF_BITS)
    near = e == 0
    s = _divide(-x if near else m - 1.0, 2.0 - x if near else m + 1.0)
    z = s * s
    p = 1.0 / 21.0
    p = p * z + 1.0 / 19.0
    p = p * z + 1.0 / 17.0
    p = p * z + 1.0 / 15.0
    p = p * z + 1.0 / 13.0
    p = p * z + 1.0 / 11.0
    p = p * z + 1.0 / 9.0
    p = p * z + 1.0 / 7.0
    p = p * z + 1.0 / 5.0
    p = p * z + 1.0 / 3.0
    p = p * z + 1.0
    exponent = float(e)
    return exponent * _LN2_HI + (2.0 * s * p + exponent * _LN2_LO)


@jit(contract=True)
def fill_log1m(out: np.ndarray, seed: np.uint64, index: int) -> None:
    """Set ``out[i]`` to log(1 - u), u the uniform of draw ``index + i`` of the stream ``seed``.

    A uniform is its draw's 64 bits times 2^-64, so it has 64-bit resolution
    near 0: the geometric skip ``floor(log(1 - u) / log1p(-p))`` is 0 with
    probability p for p down to about 2^-64. Each draw is read at its index, so
    the loop vectorizes.
    """
    for i in range(len(out)):
        _, z = splitmix64(seed + np.uint64(index + i) * GOLDEN)
        out[i] = log1m(z * 2.0**-64)
