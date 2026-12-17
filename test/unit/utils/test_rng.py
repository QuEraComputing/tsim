import numba
import numpy as np
import pytest

from tsim.utils.rng import GOLDEN, fill_log1m, log1m, splitmix64


@numba.njit
def _worst_log1m_error(count, seed, scale):
    state = np.uint64(seed)
    worst = 0.0
    for _ in range(count):
        state, z = splitmix64(state)
        x = z * 2.0**-64 * scale
        if x >= 1.0:
            continue
        exact = np.log1p(-x)
        if exact != 0.0:
            worst = max(worst, abs(log1m(x) / exact - 1.0))
    return worst


@pytest.mark.parametrize("scale", [1.0, 1e-3, 1e-12, 1e-300])
def test_log1m_is_within_a_few_ulp_of_log1p(scale: float):
    # NOTE: 2 ulp on the development machine; the bound leaves room for other libms.
    assert _worst_log1m_error(200_000, 7, scale) <= 4 * np.finfo(np.float64).eps


def test_log1m_edges():
    assert log1m(0.0) == 0.0
    assert np.isfinite(log1m(1.0)) and log1m(1.0) < -700


@numba.njit
def _stream_log1m(count, seed, index):
    out = np.empty(count)
    state = seed + np.uint64(index) * GOLDEN
    for i in range(count):
        state, z = splitmix64(state)
        out[i] = log1m(z * 2.0**-64)
    return out


@pytest.mark.parametrize("count", [3, 300])
def test_fill_log1m_reads_the_stream_at_an_index(count: int):
    """Entry i is log1m of draw index + i of the stream, as splitmix64 reads it."""
    out = np.empty(count)
    fill_log1m(out, np.uint64(12345), 7)
    np.testing.assert_array_equal(out, _stream_log1m(count, np.uint64(12345), 7))


@pytest.mark.parametrize("p", [0.5, 1e-3])
def test_fill_log1m_skips_are_geometric(p: float):
    """No failure before the first success with probability p; mean (1 - p) / p."""
    count = 400_000
    logs = np.empty(count)
    fill_log1m(logs, np.uint64(11), 0)
    skips = np.floor(logs * (1.0 / np.log1p(-p)))
    assert abs(np.mean(skips == 0) - p) < 5 * np.sqrt(p * (1 - p) / count)
    mean, sigma = (1 - p) / p, np.sqrt(1 - p) / p
    assert abs(skips.mean() - mean) < 5 * sigma / np.sqrt(count)


def _python(kernel):
    """Return a numba kernel's Python function, which coverage can see."""
    return vars(kernel)["py_func"]


def test_the_kernels_run_as_python():
    """``log1m`` and ``fill_log1m`` as Python agree with their compiled forms."""
    # NOTE: the compiled forms may fuse multiplies and adds, so allow a few ulp.
    eps = 4 * np.finfo(np.float64).eps
    # NOTE: the uint64 scalars wrap as they do in numba.
    with np.errstate(over="ignore"):
        for x in [0.0, 1e-300, 1e-9, 0.1, 0.29, 0.5, 0.9, 1.0 - 2.0**-53, 1.0]:
            assert _python(log1m)(x) == pytest.approx(log1m(x), rel=eps, abs=0.0)
        out = np.empty(300)
        _python(fill_log1m)(out, np.uint64(12345), 7)
    expected = np.empty(300)
    fill_log1m(expected, np.uint64(12345), 7)
    np.testing.assert_allclose(out, expected, rtol=eps)
