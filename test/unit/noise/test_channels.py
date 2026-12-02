import numba
import numpy as np
import pytest
from numba.core import config as numba_config
from numpy.testing import assert_allclose

import tsim.noise.channels as channels_module
import tsim.utils.kernels as kernels
from tsim.noise.channels import (
    _BLOCK_SHOTS,
    Channel,
    ChannelSampler,
    _alias_tables,
    _fire_tables,
    _sample_block,
    absorb_subset_channels,
    channel_num_bits,
    correlated_error_probs,
    error_probs,
    expand_channel,
    fold_duplicate_channel_bits,
    heralded_pauli_channel_1_probs,
    merge_identical_channels,
    normalize_channels,
    pauli_channel_1_probs,
    pauli_channel_2_probs,
    reduce_null_bits,
    simplify_channels,
    unique_columns,
    xor_convolve,
)
from tsim.utils.linalg import SparseGF2Matrix
from tsim.utils.rng import GOLDEN


class TestProbabilityConstructors:
    """Tests for probability distribution constructors."""

    def test_error(self):
        """Test single-bit error probability distribution."""
        probs = error_probs(0.1)
        assert probs.shape == (2,)
        assert probs.dtype == np.float64
        assert_allclose(probs[0], 0.9, rtol=1e-10)
        assert_allclose(probs[1], 0.1, rtol=1e-10)
        assert_allclose(np.sum(probs), 1.0, rtol=1e-10)

    def test_pauli_channel_1(self):
        """Test single-qubit Pauli channel probability distribution."""
        # Pure X error
        probs = pauli_channel_1_probs(px=1.0, py=0.0, pz=0.0)
        assert probs.shape == (4,)
        assert probs.dtype == np.float64
        # Order: [I, Z, X, Y] mapped to bits [00, 01, 10, 11]
        assert_allclose(probs[2], 1.0, rtol=1e-10)  # index 2 (0b10): X

        # Pure Y error
        probs = pauli_channel_1_probs(px=0.0, py=1.0, pz=0.0)
        assert_allclose(probs[3], 1.0, rtol=1e-10)  # index 3 (0b11): Y

        # Pure Z error
        probs = pauli_channel_1_probs(px=0.0, py=0.0, pz=1.0)
        assert_allclose(probs[1], 1.0, rtol=1e-10)  # index 1 (0b01): Z

    def test_pauli_channel_2(self):
        """Test two-qubit Pauli channel."""
        # Test IX (X on second qubit) - all other Paulis have 0 probability
        probs = pauli_channel_2_probs(
            pix=1.0,
            piy=0,
            piz=0,
            pxi=0,
            pxx=0,
            pxy=0,
            pxz=0,
            pyi=0,
            pyx=0,
            pyy=0,
            pyz=0,
            pzi=0,
            pzx=0,
            pzy=0,
            pzz=0,
        )
        assert probs.shape == (16,)
        assert probs.dtype == np.float64
        assert_allclose(probs[8], 1.0, rtol=1e-10)  # index 8 (0b1000): IX
        assert_allclose(np.sum(probs), 1.0, rtol=1e-10)

    def test_heralded_pauli_channel_1(self):
        """Test heralded Pauli channel probability distribution."""
        probs = heralded_pauli_channel_1_probs(pi=0.01, px=0.02, py=0.03, pz=0.04)
        assert probs.shape == (8,)
        assert probs.dtype == np.float64
        # Little-endian bits: bit0=herald, bit1=Z error, bit2=X error.
        assert_allclose(probs[0], 0.9)  # index 0 (0b000): no fire
        assert_allclose(probs[1], 0.01)  # index 1 (0b001): herald + I
        assert_allclose(probs[3], 0.04)  # index 3 (0b011): herald + Z
        assert_allclose(probs[5], 0.02)  # index 5 (0b101): herald + X
        assert_allclose(probs[7], 0.03)  # index 7 (0b111): herald + Y
        assert_allclose(probs[2], 0.0)  # index 2 (0b010): impossible
        assert_allclose(probs[4], 0.0)  # index 4 (0b100): impossible
        assert_allclose(probs[6], 0.0)  # index 6 (0b110): impossible
        assert_allclose(np.sum(probs), 1.0, rtol=1e-10)

    def test_heralded_pauli_channel_1_pure_z(self):
        """Heralded channel that always fires with Z."""
        probs = heralded_pauli_channel_1_probs(pi=0.0, px=0.0, py=0.0, pz=1.0)
        assert_allclose(probs[3], 1.0)  # index 3 (0b011): herald + Z
        assert_allclose(np.sum(probs), 1.0, rtol=1e-10)


class TestCorrelatedErrorProbs:
    """Tests for correlated_error_probs probability constructor."""

    def test_single_error(self):
        """Single error with probability p."""
        probs = correlated_error_probs([0.3])
        assert probs.shape == (2,)
        assert_allclose(probs[0], 0.7)  # index 0 (0b0): no error
        assert_allclose(probs[1], 0.3)  # index 1 (0b1): error occurred
        assert_allclose(np.sum(probs), 1.0)

    def test_two_errors(self):
        """Chain of two errors."""
        probs = correlated_error_probs([0.2, 0.25])
        assert probs.shape == (4,)
        # P(00) = (1-0.2)*(1-0.25) = 0.8*0.75 = 0.6
        # P(01) = 0.2 (first error)
        # P(10) = (1-0.2)*0.25 = 0.8*0.25 = 0.2 (second error)
        # P(11) = 0 (mutually exclusive)
        assert_allclose(probs[0], 0.6)
        assert_allclose(probs[1], 0.2)
        assert_allclose(probs[2], 0.2)
        assert_allclose(probs[3], 0.0)
        assert_allclose(np.sum(probs), 1.0)

    def test_three_errors_uniform(self):
        """The example from Stim docs: 60% distributed uniformly among 3 errors."""
        # CORRELATED_ERROR(0.2) -> ELSE(0.25) -> ELSE(0.333...)
        # P1 = 0.2, P2 = 0.8*0.25 = 0.2, P3 = 0.8*0.75*0.333... = 0.2
        probs = correlated_error_probs([0.2, 0.25, 1 / 3])
        assert probs.shape == (8,)
        assert_allclose(probs[0], 0.4, rtol=1e-5)  # index 0 (0b000): no error
        assert_allclose(probs[1], 0.2, rtol=1e-5)  # index 1 (0b001): first
        assert_allclose(probs[2], 0.2, rtol=1e-5)  # index 2 (0b010): second
        assert_allclose(probs[4], 0.2, rtol=1e-5)  # index 4 (0b100): third
        # All multi-bit outcomes are 0
        assert_allclose(probs[3], 0.0)
        assert_allclose(probs[5], 0.0)
        assert_allclose(probs[6], 0.0)
        assert_allclose(probs[7], 0.0)
        assert_allclose(np.sum(probs), 1.0)

    def test_zero_probability(self):
        """Test with zero probability (always no error)."""
        probs = correlated_error_probs([0.0])
        assert_allclose(probs[0], 1.0)
        assert_allclose(probs[1], 0.0)

    def test_one_probability(self):
        """Test with probability 1 (always error)."""
        probs = correlated_error_probs([1.0])
        assert_allclose(probs[0], 0.0)
        assert_allclose(probs[1], 1.0)

    def test_chain_with_certain_first_error(self):
        """If first error is certain, subsequent errors have 0 probability."""
        probs = correlated_error_probs([1.0, 0.5, 0.5])
        assert probs.shape == (8,)
        assert_allclose(probs[0], 0.0)  # index 0 (0b000): no error
        assert_allclose(probs[1], 1.0)  # index 1 (0b001): first error
        assert_allclose(probs[2], 0.0)  # index 2 (0b010): second error
        assert_allclose(probs[4], 0.0)  # index 4 (0b100): third error


class TestChannelValidation:
    """Channel.__post_init__ rejects malformed probability distributions so
    they cannot reach the sampler and get silently dropped."""

    def test_rejects_negative_entry(self):
        with pytest.raises(ValueError):
            Channel(probs=np.array([1.2, -0.2]), unique_col_ids=(0,))

    def test_rejects_entry_above_one(self):
        with pytest.raises(ValueError):
            Channel(probs=np.array([-0.5, 1.5]), unique_col_ids=(0,))

    def test_rejects_sum_below_one(self):
        with pytest.raises(ValueError):
            Channel(probs=np.array([0.5, 0.4]), unique_col_ids=(0,))

    def test_rejects_sum_above_one(self):
        with pytest.raises(ValueError):
            Channel(probs=np.array([0.7, 0.7]), unique_col_ids=(0,))

    def test_rejects_helper_with_arguments_summing_above_one(self):
        # pauli_channel_1_probs(0.6, 0.6, 0.6) returns probs[0] = -0.8.
        # Wrapping in a Channel surfaces the negative entry as a clear error.
        with pytest.raises(ValueError):
            Channel(probs=pauli_channel_1_probs(0.6, 0.6, 0.6), unique_col_ids=(0, 1))

    def test_accepts_what_numpy_comparisons_accept(self):
        """The checks keep NumPy's semantics, tolerances, NaN and infinities too."""

        def accepted_by_numpy(probs: np.ndarray) -> bool:
            if np.any(probs < -1e-6) or np.any(probs > 1 + 1e-6):
                return False
            return bool(np.isclose(np.sum(probs), 1.0))

        edge_cases = [
            [1.0],
            [1 + 1e-6, -1e-6],
            [1 + 2e-6, -2e-6],
            [0.5, 0.5 + 1e-5],
            [0.5, 0.5 + 1.1e-5],
            [0.5, 0.5 - 1.1e-5],
            [np.nan, 1.0],
            [np.nan, -1.0],
            [np.inf, 0.0],
            [-np.inf, 1.0],
        ]
        cases = [np.array(case) for case in edge_cases]
        rng = np.random.default_rng(0)
        for _ in range(2000):
            probs = rng.dirichlet(np.ones(2 ** int(rng.integers(0, 5))))
            scale = rng.choice([0, 1e-7, 1e-6, 4e-6, 1e-5, 3e-5])
            cases.append(probs + scale * rng.standard_normal(len(probs)))
            # NOTE: sums at np.isclose's tolerance, where rounding decides.
            cases.append(probs * (1 + rng.uniform(-1.02e-5, 1.02e-5)))
        cases += [case.astype(np.float32) for case in cases]
        outcomes = []
        for probs in cases:
            try:
                Channel(
                    probs=probs, unique_col_ids=tuple(range(channel_num_bits(probs)))
                )
                accepted = True
            except ValueError:
                accepted = False
            assert accepted == accepted_by_numpy(probs), probs
            outcomes.append(accepted)
        assert 0 < sum(outcomes) < len(outcomes)

    def test_channel_sampler_rejects_invalid_channel(self):
        # ChannelSampler wraps probs in a Channel, so invalid distributions
        # get caught at construction time rather than silently dropped.
        bad_probs = np.array([1.2, -0.1, -0.05, -0.05])
        transform = np.array([[1, 0], [0, 1]], dtype=np.uint8)
        with pytest.raises(ValueError):
            ChannelSampler([bad_probs], transform, seed=42)

    def test_channel_sampler_accepts_what_channel_accepts(self):
        """ChannelSampler checks all channels at once, with Channel's verdicts."""
        rng = np.random.default_rng(1)
        cases = [np.array([1 + 1e-6, -1e-6]), np.array([np.nan, 1.0])]
        for _ in range(300):
            probs = rng.dirichlet(np.ones(2 ** int(rng.integers(0, 5))))
            scale = rng.choice([0, 1e-6, 4e-6, 3e-5])
            cases.append(probs + scale * rng.standard_normal(len(probs)))
            # NOTE: sums at np.isclose's tolerance, where rounding decides.
            cases.append(probs * (1 + rng.uniform(-1.02e-5, 1.02e-5)))
        cases += [case.astype(np.float32) for case in cases[::10]]
        for probs in cases:
            num_bits = channel_num_bits(probs)
            try:
                Channel(probs=probs, unique_col_ids=tuple(range(num_bits)))
                accepted = True
            except ValueError:
                accepted = False
            transform = np.eye(num_bits + 1, dtype=np.uint8)
            try:
                ChannelSampler([error_probs(0.1), probs], transform)
                assert accepted, probs
            except ValueError:
                assert not accepted, probs

    def test_channel_sampler_rejects_more_bits_than_columns(self):
        with pytest.raises(ValueError, match="2 error bits"):
            ChannelSampler([error_probs(0.1)] * 2, np.ones((1, 1), dtype=np.uint8))

    def test_channel_sampler_without_channels(self):
        sampler = ChannelSampler([], np.zeros((2, 0), dtype=np.uint8), seed=1)
        np.testing.assert_array_equal(sampler.sample(3), np.zeros((3, 2)))

    @pytest.mark.parametrize("size, num_bits", [(1, 0), (2, 1), (8, 3), (16, 4)])
    def test_channel_num_bits(self, size: int, num_bits: int):
        assert channel_num_bits(np.zeros(size)) == num_bits

    @pytest.mark.parametrize("size", [0, 3, 6])
    def test_channel_num_bits_rejects_non_power_of_two(self, size: int):
        with pytest.raises(ValueError, match="2\\^k outcomes"):
            channel_num_bits(np.zeros(size))


def _sample_channels(channels, matrix, n_samples, seed=42):
    """Sample from channels using the ChannelSampler infrastructure."""
    sampler = object.__new__(ChannelSampler)
    sampler.channels = channels
    sampler.signature_matrix = SparseGF2Matrix.from_dense(matrix)
    sampler._rng = np.random.default_rng(seed)
    sampler._tables = _fire_tables(channels, sampler.signature_matrix)
    return sampler.sample(n_samples)


def assert_sampling_matches(
    matrix: np.ndarray,
    channels_before: list[Channel],
    channels_after: list[Channel],
    n_samples: int = 500_000,
    seed: int = 42,
    rtol: float = 0.05,
):
    """Assert that sampling statistics match before and after simplification.

    Compares the mean of each output bit (f-variable) between the two channel sets.
    """
    bits1 = _sample_channels(channels_before, matrix, n_samples, seed=seed)
    freq1 = np.mean(bits1, axis=0)

    bits2 = _sample_channels(channels_after, matrix, n_samples, seed=seed + 1)
    freq2 = np.mean(bits2, axis=0)

    assert_allclose(
        freq1,
        freq2,
        rtol=rtol,
        err_msg=f"Sampling frequencies don't match: {freq1} vs {freq2}",
    )


class TestXorConvolve:
    """Tests for xor_convolve function."""

    def test_two_bernoulli(self):
        """Test XOR convolution of two Bernoulli distributions."""
        p, q = 0.1, 0.2
        probs_a = np.array([1 - p, p], dtype=np.float64)
        probs_b = np.array([1 - q, q], dtype=np.float64)

        result = xor_convolve(probs_a, probs_b)

        # Expected: P(XOR=1) = p(1-q) + q(1-p) = 0.1*0.8 + 0.2*0.9 = 0.26
        expected_p1 = p * (1 - q) + q * (1 - p)
        assert result.shape == (2,)
        assert_allclose(result[1], expected_p1, rtol=1e-5)
        assert_allclose(result[0], 1 - expected_p1, rtol=1e-5)

    def test_two_2bit_channels(self):
        """Test XOR convolution of two 2-bit distributions."""
        # Uniform distributions
        probs_a = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
        probs_b = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)

        result = xor_convolve(probs_a, probs_b)

        # XOR of two uniform distributions is still uniform
        assert_allclose(result, np.ones(4) / 4, rtol=1e-5)

    def test_identity_convolve(self):
        """Convolving with delta at 0 should return the same distribution."""
        probs = np.array([0.7, 0.1, 0.1, 0.1], dtype=np.float64)
        delta = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        result = xor_convolve(probs, delta)

        assert_allclose(result, probs, rtol=1e-5)


class TestMergeIdenticalChannels:
    """Tests for merge_identical_channels."""

    def test_merge_two_1bit_same_signature(self):
        """Two 1-bit channels with same signature should merge."""
        c1 = Channel(probs=error_probs(0.1), unique_col_ids=(0,))
        c2 = Channel(probs=error_probs(0.2), unique_col_ids=(0,))
        channels = [c1, c2]

        result = merge_identical_channels(channels)

        assert len(result) == 1
        assert result[0].unique_col_ids == (0,)
        # p_combined = 0.1*0.8 + 0.2*0.9 = 0.26
        assert_allclose(result[0].probs[1], 0.26, rtol=1e-5)

    def test_merge_two_2bit_same_signature(self):
        """Two 2-bit channels with same signature should merge."""
        c1 = Channel(
            probs=pauli_channel_1_probs(0.1 / 3, 0.1 / 3, 0.1 / 3),
            unique_col_ids=(0, 1),
        )
        c2 = Channel(
            probs=pauli_channel_1_probs(0.2 / 3, 0.2 / 3, 0.2 / 3),
            unique_col_ids=(0, 1),
        )
        channels = [c1, c2]

        result = merge_identical_channels(channels)

        assert len(result) == 1
        assert result[0].unique_col_ids == (0, 1)

    def test_no_merge_different_signatures(self):
        """Channels with different signatures should not merge."""
        c1 = Channel(probs=error_probs(0.1), unique_col_ids=(0,))
        c2 = Channel(probs=error_probs(0.2), unique_col_ids=(1,))
        channels = [c1, c2]

        result = merge_identical_channels(channels)

        assert len(result) == 2

    def test_sampling_matches_after_merge(self):
        """Sampling statistics should match before and after merging."""
        mat = np.array(
            [
                [1, 0, 0],
                [0, 1, 0],
                [1, 1, 0],
            ],
            dtype=np.uint8,
        )

        c1 = Channel(probs=error_probs(0.1), unique_col_ids=(0,))
        c2 = Channel(probs=error_probs(0.15), unique_col_ids=(0,))
        c3 = Channel(probs=error_probs(0.2), unique_col_ids=(1,))
        channels = [c1, c2, c3]

        merged = merge_identical_channels(channels)

        assert len(merged) == 2  # Two unique signature sets
        assert_sampling_matches(mat, channels, merged)


class TestExpandChannel:
    """Tests for expand_channel function."""

    def test_expand_1bit_to_2bit(self):
        """Expand a 1-bit channel to a 2-bit signature set."""
        c = Channel(probs=error_probs(0.3), unique_col_ids=(0,))

        expanded = expand_channel(c, (0, 1))

        expected = np.zeros(4, dtype=np.float64)
        expected[0b00] = 0.7
        expected[0b01] = 0.3
        assert expanded.unique_col_ids == (0, 1)
        assert expanded.num_bits == 2
        assert_allclose(expanded.probs, expected)

    def test_expand_1bit_to_2bit_different_position(self):
        """Expand 1-bit channel to 2-bit where source is in second position."""
        c = Channel(probs=error_probs(0.3), unique_col_ids=(5,))

        expanded = expand_channel(c, (3, 5))

        expected = np.zeros(4, dtype=np.float64)
        expected[0b00] = 0.7
        expected[0b10] = 0.3
        assert expanded.unique_col_ids == (3, 5)
        assert expanded.num_bits == 2
        assert_allclose(expanded.probs, expected)

    @pytest.mark.parametrize("unique_col_id", [3, 4, 5])
    def test_expand_1bit_to_3bit(self, unique_col_id):
        """Expand a 1-bit channel to a 3-bit signature set."""
        target_col_ids = (3, 4, 5)
        c = Channel(probs=error_probs(0.3), unique_col_ids=(unique_col_id,))

        expanded = expand_channel(c, target_col_ids)

        expected = np.zeros(8, dtype=np.float64)
        expected[0b000] = 0.7
        expected[1 << target_col_ids.index(unique_col_id)] = 0.3
        assert expanded.unique_col_ids == target_col_ids
        assert expanded.num_bits == 3
        assert_allclose(expanded.probs, expected)

    @pytest.mark.parametrize("unique_col_id", [3, 4, 5, 6, 7])
    def test_expand_1bit_to_5bit(self, unique_col_id):
        """Expand a 1-bit channel to a 5-bit signature set."""
        target_col_ids = (3, 4, 5, 6, 7)
        c = Channel(probs=error_probs(0.3), unique_col_ids=(unique_col_id,))

        expanded = expand_channel(c, target_col_ids)

        expected = np.zeros(32, dtype=np.float64)
        expected[0b00000] = 0.7
        expected[1 << target_col_ids.index(unique_col_id)] = 0.3
        assert expanded.unique_col_ids == target_col_ids
        assert expanded.num_bits == 5
        assert_allclose(expanded.probs, expected)

    @pytest.mark.parametrize("source_col_ids", [(0, 1), (0, 3), (1, 3), (2, 3)])
    def test_expand_2bit_to_4bit_preserves_source_bit_positions(self, source_col_ids):
        """Expand a 2-bit channel into non-adjacent target signature positions."""
        probs = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64)
        target_col_ids = (0, 1, 2, 3)
        c = Channel(probs=probs, unique_col_ids=source_col_ids)

        expanded = expand_channel(c, target_col_ids)

        expected = np.zeros(16, dtype=np.float64)
        expected[0b0000] = 0.1
        expected[1 << target_col_ids.index(source_col_ids[0])] = 0.2
        expected[1 << target_col_ids.index(source_col_ids[1])] = 0.3
        expected[
            (1 << target_col_ids.index(source_col_ids[0]))
            | (1 << target_col_ids.index(source_col_ids[1]))
        ] = 0.4
        assert expanded.unique_col_ids == target_col_ids
        assert expanded.num_bits == 4
        assert_allclose(expanded.probs, expected)

    def test_expand_duplicate_source_col_ids_cancel_mod_2(self):
        """Duplicate source column bits should combine by XOR, not OR."""
        # Bits 0 and 1 both map to target column 0. Outcomes 00 and 11 map to
        # target index 0b00, while 01 and 10 map to target index 0b01.
        probs = np.array([0.1, 0.2, 0.4, 0.3], dtype=np.float64)
        c = Channel(probs=probs, unique_col_ids=(0, 0))

        expanded = expand_channel(c, (0, 1))

        assert expanded.unique_col_ids == (0, 1)
        assert_allclose(expanded.probs, [0.4, 0.6, 0.0, 0.0])

    def test_expand_deterministic_duplicate_bits_cancel_to_identity(self):
        """A deterministic 11 outcome on duplicate columns should become 00."""
        c = Channel(
            probs=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
            unique_col_ids=(0, 0),
        )

        expanded = expand_channel(c, (0, 1))

        assert_allclose(expanded.probs, [1.0, 0.0, 0.0, 0.0])

    def test_expand_rejects_duplicate_target_col_ids(self):
        """Target signature sets must not contain duplicate column IDs."""
        c = Channel(probs=error_probs(0.3), unique_col_ids=(0,))

        with pytest.raises(ValueError, match="Target must not contain duplicates"):
            expand_channel(c, (0, 1, 1))

    def test_expand_rejects_unsorted_source_col_ids(self):
        """Source signature sets must be sorted."""
        c = Channel(
            probs=np.array([0.7, 0.1, 0.1, 0.1], dtype=np.float64),
            unique_col_ids=(1, 0),
        )

        with pytest.raises(ValueError, match="Source must be sorted"):
            expand_channel(c, (0, 1, 2))

    def test_expand_rejects_unsorted_target_col_ids(self):
        """Target signature sets must be sorted."""
        c = Channel(probs=error_probs(0.3), unique_col_ids=(0,))

        with pytest.raises(ValueError, match="Target must be sorted"):
            expand_channel(c, (1, 0))

    @pytest.mark.parametrize("target_col_ids", [(0,), (1, 2)])
    def test_expand_rejects_target_that_is_not_strict_superset(self, target_col_ids):
        """Target signature sets must strictly contain all source column IDs."""
        c = Channel(probs=error_probs(0.3), unique_col_ids=(0,))

        with pytest.raises(ValueError, match="Source must be strict subset"):
            expand_channel(c, target_col_ids)


class TestFoldDuplicateChannelBits:
    """Tests for fold_duplicate_channel_bits."""

    def test_fold_two_duplicate_bits_by_xor(self):
        """Duplicate bits with one column ID become one parity bit."""
        c = Channel(
            probs=np.array([0.1, 0.2, 0.4, 0.3], dtype=np.float64),
            unique_col_ids=(0, 0),
        )

        folded = fold_duplicate_channel_bits([c])

        assert len(folded) == 1
        assert folded[0].unique_col_ids == (0,)
        assert_allclose(folded[0].probs, [0.4, 0.6])

    def test_simplify_folds_duplicate_bits_before_absorption(self):
        """Subset absorption should only expand into duplicate-free targets."""
        channels = [
            Channel(
                probs=np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64),
                unique_col_ids=(0, 0),
            ),
            Channel(probs=error_probs(0.3), unique_col_ids=(0,)),
        ]

        simplified = simplify_channels(channels)

        assert len(simplified) == 1
        assert simplified[0].unique_col_ids == (0,)

    def test_no_duplicates_pass_through(self):
        """A channel with no duplicate col_ids should be returned unchanged."""
        probs = np.array([0.5, 0.2, 0.2, 0.1], dtype=np.float64)
        c = Channel(probs=probs, unique_col_ids=(0, 1))

        folded = fold_duplicate_channel_bits([c])

        assert len(folded) == 1
        assert folded[0].unique_col_ids == (0, 1)
        assert_allclose(folded[0].probs, probs)

    def test_empty_list_returns_empty(self):
        """An empty input list should return an empty list."""
        assert fold_duplicate_channel_bits([]) == []

    def test_fold_three_duplicate_bits_by_parity(self):
        """Three bits sharing one column ID should fold to one parity bit."""
        # col_ids (0, 0, 0): all three bits map to col 0. The fold collects the
        # mass of even-parity old indices into new[0] and odd-parity into new[1].
        probs = np.arange(1, 9, dtype=np.float64)
        probs /= probs.sum()
        c = Channel(probs=probs, unique_col_ids=(0, 0, 0))

        folded = fold_duplicate_channel_bits([c])

        assert len(folded) == 1
        assert folded[0].unique_col_ids == (0,)
        even_sum = probs[0] + probs[3] + probs[5] + probs[6]  # 000, 011, 101, 110
        odd_sum = probs[1] + probs[2] + probs[4] + probs[7]  # 001, 010, 100, 111
        assert_allclose(folded[0].probs, [even_sum, odd_sum])

    def test_fold_partial_duplicates(self):
        """Only-duplicate bits should fold; unique bits should be preserved."""
        # col_ids (0, 0, 1): bits 0 and 1 fold onto new pos 0,
        # bit 2 maps to new pos 1.
        probs = np.arange(1, 9, dtype=np.float64)
        probs /= probs.sum()
        c = Channel(probs=probs, unique_col_ids=(0, 0, 1))

        folded = fold_duplicate_channel_bits([c])

        assert len(folded) == 1
        assert folded[0].unique_col_ids == (0, 1)
        expected = np.zeros(4, dtype=np.float64)
        expected[0b00] = probs[0b000] + probs[0b011]
        expected[0b01] = probs[0b001] + probs[0b010]
        expected[0b10] = probs[0b100] + probs[0b111]
        expected[0b11] = probs[0b101] + probs[0b110]
        assert_allclose(folded[0].probs, expected)

    def test_fold_preserves_probability_mass(self):
        """Folded channel should still sum to 1."""
        probs = np.array([0.1, 0.2, 0.4, 0.3], dtype=np.float64)
        c = Channel(probs=probs, unique_col_ids=(0, 0))

        folded = fold_duplicate_channel_bits([c])

        assert_allclose(np.sum(folded[0].probs), 1.0)

    def test_fold_multiple_channels_mixed(self):
        """A list mixing folded and unchanged channels should process each in place."""
        c1 = Channel(
            probs=np.array([0.1, 0.2, 0.4, 0.3], dtype=np.float64),
            unique_col_ids=(0, 0),
        )
        c2 = Channel(probs=error_probs(0.25), unique_col_ids=(1,))
        c3 = Channel(
            probs=np.array([0.5, 0.1, 0.3, 0.1], dtype=np.float64),
            unique_col_ids=(2, 3),
        )

        folded = fold_duplicate_channel_bits([c1, c2, c3])

        assert len(folded) == 3
        assert folded[0].unique_col_ids == (0,)
        assert_allclose(folded[0].probs, [0.4, 0.6])
        assert folded[1].unique_col_ids == (1,)
        assert_allclose(folded[1].probs, c2.probs)
        assert folded[2].unique_col_ids == (2, 3)
        assert_allclose(folded[2].probs, c3.probs)

    def test_fold_preserves_sampling_statistics(self):
        """Sampling stats should match before and after folding duplicate bits."""
        mat = np.array([[1, 0], [0, 1]], dtype=np.uint8)
        probs = np.array([0.2, 0.1, 0.15, 0.05, 0.2, 0.1, 0.1, 0.1], dtype=np.float64)
        c = Channel(probs=probs, unique_col_ids=(0, 0, 1))

        folded = fold_duplicate_channel_bits([c])

        assert_sampling_matches(mat, [c], folded)


class TestNormalizeChannels:
    """Tests for normalize_channels."""

    def test_already_sorted_unchanged(self):
        """A channel with sorted col_ids should be unchanged."""
        c = Channel(
            probs=np.array([0.2, 0.3, 0.4, 0.1], dtype=np.float64),
            unique_col_ids=(0, 1),
        )
        result = normalize_channels([c])

        assert len(result) == 1
        assert result[0].unique_col_ids == (0, 1)
        assert_allclose(result[0].probs, c.probs)

    def test_2bit_reorder(self):
        """A 2-bit channel with reversed col_ids should be reordered."""
        # Little-endian indices: bit0 contributes 1, bit1 contributes 2.
        # With col_ids (1, 0): bit 0 -> col 1, bit 1 -> col 0
        probs = np.array([0.5, 0.2, 0.2, 0.1], dtype=np.float64)
        c = Channel(probs=probs, unique_col_ids=(1, 0))

        result = normalize_channels([c])

        assert len(result) == 1
        assert result[0].unique_col_ids == (0, 1)
        # After normalization to (0, 1): bit 0 -> col 0, bit 1 -> col 1
        # new[0] = old[0] (00 -> 00)
        # new[1] (0b01) = old[2] (0b10): col0=1 means old bit1=1
        # new[2] (0b10) = old[1] (0b01): col1=1 means old bit0=1
        # new[3] = old[3] (11 -> 11)
        expected = np.array([0.5, 0.2, 0.2, 0.1], dtype=np.float64)
        assert_allclose(result[0].probs, expected)

    def test_3bit_reorder(self):
        """A 3-bit channel with unsorted col_ids should be reordered correctly."""
        # With col_ids (2, 0, 1): bit 0 -> col 2, bit 1 -> col 0, bit 2 -> col 1.
        probs = np.array([0.4, 0.1, 0.15, 0.05, 0.1, 0.05, 0.1, 0.05], dtype=np.float64)
        c = Channel(probs=probs, unique_col_ids=(2, 0, 1))

        result = normalize_channels([c])

        assert len(result) == 1
        assert result[0].unique_col_ids == (0, 1, 2)
        # Verify probs sum to 1
        assert_allclose(np.sum(result[0].probs), 1.0)

    def test_preserves_sampling_statistics(self):
        """Normalization should preserve sampling statistics."""
        probs = np.array([0.6, 0.15, 0.15, 0.1], dtype=np.float64)
        c = Channel(probs=probs, unique_col_ids=(1, 0))

        normalized = normalize_channels([c])

        mat = np.eye(2, dtype=np.uint8)
        assert_sampling_matches(mat, [c], normalized)


class TestAbsorbSubsetChannels:
    """Tests for absorb_subset_channels."""

    def test_absorb_1bit_into_2bit(self):
        """A 1-bit channel should be absorbed into a 2-bit superset."""
        c1 = Channel(probs=error_probs(0.1), unique_col_ids=(0,))
        c2 = Channel(
            probs=pauli_channel_1_probs(0.1 / 3, 0.1 / 3, 0.1 / 3),
            unique_col_ids=(0, 1),
        )
        channels = [c1, c2]

        result = absorb_subset_channels(channels)

        assert len(result) == 1
        assert set(result[0].unique_col_ids) == {0, 1}

    def test_no_absorb_disjoint(self):
        """Disjoint channels should not be absorbed."""
        c1 = Channel(probs=error_probs(0.1), unique_col_ids=(0,))
        c2 = Channel(probs=error_probs(0.2), unique_col_ids=(1,))
        channels = [c1, c2]

        result = absorb_subset_channels(channels)

        assert len(result) == 2

    def test_no_absorb_partial_overlap(self):
        """Partially overlapping (not subset) channels should not be absorbed."""
        c1 = Channel(
            probs=pauli_channel_1_probs(0.1 / 3, 0.1 / 3, 0.1 / 3),
            unique_col_ids=(0, 1),
        )
        c2 = Channel(
            probs=pauli_channel_1_probs(0.2 / 3, 0.2 / 3, 0.2 / 3),
            unique_col_ids=(1, 2),
        )
        channels = [c1, c2]

        result = absorb_subset_channels(channels)

        assert len(result) == 2

    def test_sampling_matches_after_absorb(self):
        """Sampling statistics should match before and after absorption."""
        mat = np.array(
            [
                [1, 0, 0],
                [0, 1, 0],
                [1, 1, 0],
            ],
            dtype=np.uint8,
        )

        # c1 has signature (0,), c2 has signatures (0, 1)
        # c1 should be absorbed into c2
        c1 = Channel(probs=error_probs(0.1), unique_col_ids=(0,))
        c2 = Channel(
            probs=pauli_channel_1_probs(0.15 / 3, 0.15 / 3, 0.15 / 3),
            unique_col_ids=(0, 1),
        )
        channels = [c1, c2]

        absorbed = absorb_subset_channels(channels)

        assert len(absorbed) == 1
        assert_sampling_matches(mat, channels, absorbed)

    def test_absorb_duplicate_subset_channel_uses_xor_expansion(self):
        """A duplicate-signature subset should cancel when absorbed into a superset."""
        superset = Channel(
            probs=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            unique_col_ids=(0, 1),
        )
        duplicate_subset = Channel(
            probs=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
            unique_col_ids=(0, 0),
        )

        absorbed = absorb_subset_channels([superset, duplicate_subset])

        assert len(absorbed) == 1
        assert absorbed[0].unique_col_ids == (0, 1)
        assert_allclose(absorbed[0].probs, [1.0, 0.0, 0.0, 0.0])


def _absorb_by_comparing_every_pair(channels, max_bits):
    """The original quadratic ``absorb_subset_channels``, as a reference."""
    channels = sorted(channels, key=lambda c: -len(c.unique_col_ids))
    result, absorbed = [], set()
    for i, channel_i in enumerate(channels):
        if i in absorbed:
            continue
        set_i = set(channel_i.unique_col_ids)
        probs = channel_i.probs.copy()
        for j, channel_j in enumerate(channels):
            if j <= i or j in absorbed:
                continue
            if set(channel_j.unique_col_ids) < set_i and len(set_i) <= max_bits:
                expanded = expand_channel(channel_j, channel_i.unique_col_ids)
                probs = xor_convolve(probs, expanded.probs)
                absorbed.add(j)
        result.append(Channel(probs=probs, unique_col_ids=channel_i.unique_col_ids))
    return result


class TestAbsorbMatchesPairwiseComparison:
    """The indexed absorption gives the pairwise algorithm's channels bitwise."""

    @pytest.mark.parametrize("max_bits", [2, 4])
    @pytest.mark.parametrize("seed", range(5))
    def test_random_channels(self, seed, max_bits):
        rng = np.random.default_rng(seed)
        channels = []
        for _ in range(60):
            size = int(rng.integers(0, 6))
            col_ids = tuple(sorted(rng.choice(7, size=size, replace=False).tolist()))
            probs = rng.random(2**size)
            channels.append(Channel(probs=probs / probs.sum(), unique_col_ids=col_ids))
        got = absorb_subset_channels(channels, max_bits)
        expected = _absorb_by_comparing_every_pair(channels, max_bits)
        assert [c.unique_col_ids for c in got] == [c.unique_col_ids for c in expected]
        for a, b in zip(got, expected, strict=True):
            np.testing.assert_array_equal(a.probs, b.probs)


class TestUniqueColumns:
    """unique_columns returns exactly what np.unique(axis=1) returns."""

    @pytest.mark.parametrize("rows", [0, 1, 7, 8, 9, 15, 17, 64, 100])
    @pytest.mark.parametrize("cols", [0, 1, 5, 200])
    @pytest.mark.parametrize("density", [0.2, 0.6])
    def test_matches_numpy(self, rows, cols, density):
        rng = np.random.default_rng(rows * 1000 + cols)
        distinct = (rng.random((rows, max(1, cols // 3))) < density).astype(np.uint8)
        matrix = distinct[:, rng.integers(0, distinct.shape[1], cols)]
        signatures, got_inverse = unique_columns(SparseGF2Matrix.from_dense(matrix))
        expected_cols, expected_inverse = np.unique(matrix, axis=1, return_inverse=True)
        got_cols = SparseGF2Matrix(signatures, rows).toarray().T
        assert got_cols.shape == expected_cols.shape
        np.testing.assert_array_equal(got_cols, expected_cols)
        np.testing.assert_array_equal(got_inverse, np.ravel(expected_inverse))

    def test_accepts_float_matrices(self):
        matrix = np.array([[1.0, 0.0, 1.0], [0.0, 2.0, 0.0]])
        signatures, inverse = unique_columns(SparseGF2Matrix.from_dense(matrix))
        assert signatures == [(1,), (0,)]
        np.testing.assert_array_equal(inverse, [1, 0, 1])
        sampler = ChannelSampler([error_probs(1)], np.eye(1))
        np.testing.assert_array_equal(sampler.sample(3), np.ones((3, 1)))


class TestSimplifyChannels:
    """Tests for the full simplify_channels function."""

    def test_simplify_mixed_channels(self):
        """Test simplification with a mix of channel types."""
        mat = np.array(
            [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 1, 0],
                [1, 1, 1, 0],
            ],
            dtype=np.uint8,
        )

        # Create channels:
        # - Two 1-bit with same signature (should merge)
        # - One 1-bit that's subset of a 2-bit (should absorb)
        # - One 2-bit
        c1 = Channel(probs=error_probs(0.1), unique_col_ids=(0,))
        c2 = Channel(probs=error_probs(0.15), unique_col_ids=(0,))  # Same as c1
        c3 = Channel(probs=error_probs(0.2), unique_col_ids=(1,))  # Subset of c4
        c4 = Channel(
            probs=pauli_channel_1_probs(0.1 / 3, 0.1 / 3, 0.1 / 3),
            unique_col_ids=(1, 2),
        )

        channels = [c1, c2, c3, c4]

        simplified = simplify_channels(channels)

        # c1 and c2 merge into one, c3 absorbed into c4
        assert len(simplified) == 2
        assert_sampling_matches(mat, channels, simplified)

    def test_simplify_many_1bit_channels(self):
        """Test simplification of many 1-bit channels with same signature."""
        mat = np.array([[1], [1]], dtype=np.uint8)

        # 10 channels all with the same signature
        channels = [
            Channel(probs=error_probs(0.05), unique_col_ids=(0,)) for _ in range(10)
        ]

        simplified = simplify_channels(channels)

        assert len(simplified) == 1
        assert_sampling_matches(mat, channels, simplified, rtol=0.1)

    def test_simplify_preserves_independent_channels(self):
        """Channels with disjoint signatures should remain separate."""
        mat = np.array(
            [
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
            ],
            dtype=np.uint8,
        )

        c1 = Channel(probs=error_probs(0.1), unique_col_ids=(0,))
        c2 = Channel(probs=error_probs(0.2), unique_col_ids=(1,))
        c3 = Channel(probs=error_probs(0.3), unique_col_ids=(2,))
        channels = [c1, c2, c3]

        simplified = simplify_channels(channels)

        assert len(simplified) == 3
        assert_sampling_matches(mat, channels, simplified)


class TestSampleChannels:
    """Tests for channel sampling."""

    def test_single_channel(self):
        """Test that sampling produces correct frequencies for a single channel."""
        mat = np.array([[1]], dtype=np.uint8)
        c = Channel(probs=error_probs(0.3), unique_col_ids=(0,))

        bits = _sample_channels([c], mat, 100_000)
        freq = np.mean(bits[:, 0])

        assert_allclose(freq, 0.3, rtol=0.05)

    def test_xor_two_channels(self):
        """Test that sampling correctly XORs two independent channels."""
        mat = np.array([[1], [1]], dtype=np.uint8)

        c1 = Channel(probs=error_probs(0.2), unique_col_ids=(0,))
        c2 = Channel(probs=error_probs(0.3), unique_col_ids=(1,))

        bits = _sample_channels([c1, c2], mat, 100_000)
        freq = np.mean(bits[:, 0])

        # P(f0=1) = P(e0 XOR e1 = 1) = 0.2*0.7 + 0.3*0.8 = 0.14 + 0.24 = 0.38
        expected = 0.2 * 0.7 + 0.3 * 0.8
        assert_allclose(freq, expected, rtol=0.05)


class TestReduceNullBits:
    """Tests for reduce_null_bits function."""

    # Use 99 as the null column ID in tests
    NULL = 99

    # =========================================================================
    # 1-bit channels
    # =========================================================================

    def test_1bit_all_null_removed(self):
        """A 1-bit channel with only null col should be removed entirely."""
        c = Channel(probs=error_probs(0.3), unique_col_ids=(self.NULL,))
        channels = [c]

        result = reduce_null_bits(channels, null_col_id=self.NULL)

        assert len(result) == 0

    def test_1bit_no_null_unchanged(self):
        """A 1-bit channel with no null entries should be unchanged."""
        c = Channel(probs=error_probs(0.3), unique_col_ids=(0,))
        channels = [c]

        result = reduce_null_bits(channels, null_col_id=self.NULL)

        assert len(result) == 1
        assert result[0].unique_col_ids == (0,)
        assert_allclose(result[0].probs, c.probs, rtol=1e-5)

    # =========================================================================
    # 2-bit channels
    # =========================================================================

    def test_2bit_one_null_marginalize(self):
        """A 2-bit channel with one null should reduce to 1-bit."""
        # Little-endian probs: [P(00), P(bit0), P(bit1), P(bit0+bit1)].
        probs = np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float64)
        c = Channel(probs=probs, unique_col_ids=(0, self.NULL))
        channels = [c]

        result = reduce_null_bits(channels, null_col_id=self.NULL)

        assert len(result) == 1
        assert result[0].unique_col_ids == (0,)
        assert result[0].num_bits == 1
        # Marginalize over bit 1 (the null bit):
        # P(bit0=0) = P(00) + P(10) = 0.4 + 0.2 = 0.6
        # P(bit0=1) = P(01) + P(11) = 0.3 + 0.1 = 0.4
        assert_allclose(result[0].probs[0], 0.6, rtol=1e-5)
        assert_allclose(result[0].probs[1], 0.4, rtol=1e-5)

    def test_2bit_first_null_marginalize(self):
        """A 2-bit channel with null in first position should marginalize correctly."""
        # Little-endian probs: [P(00), P(bit0), P(bit1), P(bit0+bit1)].
        probs = np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float64)
        c = Channel(probs=probs, unique_col_ids=(self.NULL, 5))
        channels = [c]

        result = reduce_null_bits(channels, null_col_id=self.NULL)

        assert len(result) == 1
        assert result[0].unique_col_ids == (5,)
        assert result[0].num_bits == 1
        # Marginalize over bit 0 (the null bit):
        # P(bit1=0) = P(00) + P(01) = 0.4 + 0.3 = 0.7
        # P(bit1=1) = P(10) + P(11) = 0.2 + 0.1 = 0.3
        assert_allclose(result[0].probs[0], 0.7, rtol=1e-5)
        assert_allclose(result[0].probs[1], 0.3, rtol=1e-5)

    def test_2bit_all_null_removed(self):
        """A 2-bit channel with all null entries should be removed."""
        probs = np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float64)
        c = Channel(probs=probs, unique_col_ids=(self.NULL, self.NULL))
        channels = [c]

        result = reduce_null_bits(channels, null_col_id=self.NULL)

        assert len(result) == 0

    # =========================================================================
    # 3-bit channels
    # =========================================================================

    def test_3bit_one_null_marginalize(self):
        """A 3-bit channel with one null should reduce to 2-bit."""
        # 8 little-endian outcomes, where bit i contributes index 1 << i.
        probs = np.array([0.2, 0.1, 0.15, 0.05, 0.2, 0.1, 0.1, 0.1], dtype=np.float64)
        c = Channel(probs=probs, unique_col_ids=(0, self.NULL, 2))
        channels = [c]

        result = reduce_null_bits(channels, null_col_id=self.NULL)

        assert len(result) == 1
        assert result[0].unique_col_ids == (0, 2)
        assert result[0].num_bits == 2
        # Marginalize over bit 1 (the null bit, middle position):
        # new 00 (bit0=0, bit2=0): P(000) + P(010) = 0.2 + 0.15 = 0.35
        # new 01 (bit0=1, bit2=0): P(001) + P(011) = 0.1 + 0.05 = 0.15
        # new 10 (bit0=0, bit2=1): P(100) + P(110) = 0.2 + 0.1 = 0.3
        # new 11 (bit0=1, bit2=1): P(101) + P(111) = 0.1 + 0.1 = 0.2
        assert_allclose(result[0].probs[0], 0.35, rtol=1e-5)
        assert_allclose(result[0].probs[1], 0.15, rtol=1e-5)
        assert_allclose(result[0].probs[2], 0.3, rtol=1e-5)
        assert_allclose(result[0].probs[3], 0.2, rtol=1e-5)

    def test_3bit_two_null_marginalize(self):
        """A 3-bit channel with two null entries should reduce to 1-bit."""
        probs = np.array([0.2, 0.1, 0.15, 0.05, 0.2, 0.1, 0.1, 0.1], dtype=np.float64)
        c = Channel(probs=probs, unique_col_ids=(self.NULL, 1, self.NULL))
        channels = [c]

        result = reduce_null_bits(channels, null_col_id=self.NULL)

        assert len(result) == 1
        assert result[0].unique_col_ids == (1,)
        assert result[0].num_bits == 1
        # Only bit 1 survives. Marginalize over bits 0 and 2:
        # P(bit1=0) = P(000) + P(001) + P(100) + P(101) = 0.2 + 0.1 + 0.2 + 0.1 = 0.6
        # P(bit1=1) = P(010) + P(011) + P(110) + P(111) = 0.15 + 0.05 + 0.1 + 0.1 = 0.4
        assert_allclose(result[0].probs[0], 0.6, rtol=1e-5)
        assert_allclose(result[0].probs[1], 0.4, rtol=1e-5)

    def test_3bit_all_null_removed(self):
        """A 3-bit channel with all null entries should be removed."""
        probs = np.array([0.2, 0.1, 0.15, 0.05, 0.2, 0.1, 0.1, 0.1], dtype=np.float64)
        c = Channel(probs=probs, unique_col_ids=(self.NULL, self.NULL, self.NULL))
        channels = [c]

        result = reduce_null_bits(channels, null_col_id=self.NULL)

        assert len(result) == 0

    def test_probs_sum_to_one_after_marginalization(self):
        """Verify that probabilities sum to 1 after marginalization."""
        probs = np.array([0.1, 0.2, 0.15, 0.25, 0.05, 0.1, 0.1, 0.05], dtype=np.float64)
        c = Channel(probs=probs, unique_col_ids=(0, self.NULL, 2))
        channels = [c]

        result = reduce_null_bits(channels, null_col_id=self.NULL)

        assert_allclose(np.sum(result[0].probs), 1.0, rtol=1e-5)


class TestFireTables:
    """The sampling tables of channels, against dense products over GF(2)."""

    @pytest.mark.parametrize("p", [1e-15, 1e-16, 1e-300, np.nextafter(0.0, 1.0)])
    def test_positive_probabilities_are_preserved(self, p):
        channel = Channel(probs=error_probs(p), unique_col_ids=(0,))
        tables = _fire_tables([channel], SparseGF2Matrix([(0,)], 1))
        assert_allclose(tables.p_fire, [p], rtol=1e-15, atol=0)
        np.testing.assert_array_equal(tables.alias_prob, [1.0])

    @pytest.mark.parametrize("seed", range(6))
    def test_flips_match_dense_products(self, seed):
        rng = np.random.default_rng(seed)
        num_signatures, num_f = int(rng.integers(1, 20)), int(rng.integers(0, 40))
        density = rng.choice([0.05, 0.3, 0.8])
        signature_matrix = (rng.random((num_signatures, num_f)) < density).astype(
            np.uint8
        )
        channels = [Channel(probs=np.array([1.0, 0.0]), unique_col_ids=(0,))]
        for _ in range(60):
            num_bits = int(rng.integers(0, 6))
            # NOTE: repeated column IDs are allowed and cancel in pairs.
            col_ids = tuple(rng.integers(0, num_signatures, num_bits).tolist())
            probs = rng.random(2**num_bits) * (rng.random(2**num_bits) < 0.6)
            probs[0] += 1e-3
            channels.append(Channel(probs=probs / probs.sum(), unique_col_ids=col_ids))
        tables = _fire_tables(channels, SparseGF2Matrix.from_dense(signature_matrix))

        flip_start, flip_cols = [0], []
        for channel in channels:
            if np.clip(channel.probs[1:], 0, None).sum() == 0:
                continue
            for outcome in range(1, len(channel.probs)):
                bits = [(outcome >> i) & 1 for i in range(channel.num_bits)]
                flips = np.array(bits) @ signature_matrix[list(channel.unique_col_ids)]
                flip_cols.extend(np.flatnonzero(flips % 2).tolist())
                flip_start.append(len(flip_cols))
        np.testing.assert_array_equal(tables.flips.start, flip_start)
        np.testing.assert_array_equal(tables.flips.word, flip_cols)
        assert len(tables.outcome_start) == len(tables.p_fire) + 1
        assert tables.outcome_start[-1] == len(flip_start) - 1


def _assert_same_bits(got: np.ndarray, expected: np.ndarray) -> None:
    """Assert that two arrays have the same dtype, shape and bytes (so -0.0 != 0.0)."""
    got, expected = np.asarray(got), np.asarray(expected)
    assert got.dtype == expected.dtype
    assert got.shape == expected.shape
    assert got.tobytes() == expected.tobytes()


def _python_fire_tables(channels, signature_matrix):
    """The tables that Tsim built in Python loops before its kernels, for reference.

    Returns ``p_fire``, ``outcome_start``, ``flips.start``, ``flips.word``,
    ``alias_prob`` and ``alias_index``.
    """
    p_fire, cdf, flip_cols = [], [], []
    outcome_start, flip_start = [0], [0]
    for channel in channels:
        probs = channel.probs.astype(np.float64)
        conditional = np.cumsum(np.clip(probs[1:], 0, None))
        fire = min(float(conditional[-1]), 1.0) if len(conditional) else 0.0
        if fire == 0.0:
            continue
        p_fire.append(fire)
        cdf.extend(conditional / conditional[-1])
        outcome_start.append(len(cdf))
        supports = [frozenset(signature_matrix.rows[c]) for c in channel.unique_col_ids]
        flips = [frozenset()]
        for outcome in range(1, len(probs)):
            lowest = outcome & -outcome
            flips.append(flips[outcome ^ lowest] ^ supports[lowest.bit_length() - 1])
            flip_cols.extend(sorted(flips[outcome]))
            flip_start.append(len(flip_cols))
    starts = np.array(outcome_start, dtype=np.int64)
    cdf = np.array(cdf, dtype=np.float64)
    alias_prob = np.ones(len(cdf))
    alias_index = np.arange(len(cdf), dtype=np.int64)
    for c in range(len(starts) - 1):
        first, last = int(starts[c]), int(starts[c + 1])
        count = last - first
        if count == 1:
            continue
        scaled = np.diff(cdf[first:last], prepend=0.0) * count
        small = [i for i in range(count) if scaled[i] < 1.0]
        large = [i for i in range(count) if scaled[i] >= 1.0]
        while small and large:
            low, high = small.pop(), large.pop()
            alias_prob[first + low] = scaled[low]
            alias_index[first + low] = first + high
            scaled[high] -= 1.0 - scaled[low]
            (small if scaled[high] < 1.0 else large).append(high)
        for i in small + large:
            alias_prob[first + i] = 1.0
    return (
        np.array(p_fire, dtype=np.float64),
        starts,
        np.array(flip_start, dtype=np.int64),
        np.array(flip_cols, dtype=np.int64),
        alias_prob,
        alias_index,
    )


def _random_channels(rng, num_signatures: int, count: int) -> list[Channel]:
    """Channels of 0 to 4 bits: shared, zero, tiny, near-1 and signed-zero probabilities."""
    shared = [
        error_probs(1e-3),
        error_probs(0.5),
        pauli_channel_1_probs(1e-3 / 3, 1e-3 / 3, 1e-3 / 3),
        pauli_channel_2_probs(*([1e-3 / 15] * 15)),
        np.array([0.0, 0.25, 0.0, 0.75]),
    ]
    channels = []
    for _ in range(count):
        num_bits = int(rng.choice([0, 1, 1, 2, 3, 4]))
        kind = int(rng.integers(5))
        if num_bits == 0:
            probs = np.array([1.0])
        elif kind == 0:
            # NOTE: many channels of equal probability share their trials.
            probs = shared[int(rng.integers(len(shared)))]
            num_bits = channel_num_bits(probs)
        elif kind == 1:
            p = rng.choice([0.0, 1e-300, 1e-12, 0.3, 1 - 1e-12, 1.0])
            probs = np.zeros(2**num_bits)
            probs[int(rng.integers(1, 2**num_bits))] = p
            probs[0] = 1.0 - p
        else:
            probs = rng.random(2**num_bits) * (rng.random(2**num_bits) < 0.6)
            probs[0] += rng.choice([0.0, 1e-3, 10.0])
            probs = probs / probs.sum() if probs.sum() else np.eye(2**num_bits)[0]
            if kind == 3 and num_bits:
                # NOTE: negative zero and tiny negative entries are clipped to 0.
                i = int(rng.integers(1, 2**num_bits))
                probs[0] += probs[i]
                probs[i] = rng.choice([-0.0, -1e-17])
        # NOTE: repeated column IDs are allowed and cancel in pairs.
        col_ids = tuple(rng.integers(0, num_signatures, num_bits).tolist())
        channels.append(Channel(probs=probs, unique_col_ids=col_ids))
    return channels


@pytest.fixture(params=["numba", "python"])
def _table_kernels(request, monkeypatch):
    """Run the table kernels compiled, and as Python, which coverage sees."""
    if request.param == "python":
        for name in ("_cdf_tables", "_flip_tables", "_alias_tables"):
            kernel = vars(channels_module)[name]
            monkeypatch.setattr(channels_module, name, vars(kernel)["py_func"])


@pytest.mark.usefixtures("_table_kernels")
class TestTablesMatchPythonConstruction:
    """The kernels build the same bits as the Python loops that they replace.

    Equal tables give equal samples for a seed, so these tests pin the samples.
    """

    @pytest.mark.parametrize("seed", range(8))
    def test_fire_tables(self, seed):
        rng = np.random.default_rng(seed)
        num_signatures, num_f = int(rng.integers(1, 12)), int(rng.integers(0, 70))
        density = rng.choice([0.05, 0.3])
        rows = [
            tuple(np.flatnonzero(rng.random(num_f) < density).tolist())
            for _ in range(num_signatures)
        ]
        signature_matrix = SparseGF2Matrix(rows, num_f)
        channels = _random_channels(rng, num_signatures, int(rng.integers(100, 300)))
        tables = _fire_tables(channels, signature_matrix)
        got = (
            tables.p_fire,
            tables.outcome_start,
            tables.flips.start,
            tables.flips.word,
            tables.alias_prob,
            tables.alias_index,
        )
        for got_array, expected in zip(
            got, _python_fire_tables(channels, signature_matrix), strict=True
        ):
            _assert_same_bits(got_array, expected)
        # Many channels fire with equal probabilities, so groups are shared.
        assert len(tables.group_scale) < len(tables.p_fire)

    def test_no_channels(self):
        tables = _fire_tables([], SparseGF2Matrix([(0,)], 1))
        for got, expected in zip(
            (
                tables.p_fire,
                tables.outcome_start,
                tables.flips.start,
                tables.flips.word,
            ),
            _python_fire_tables([], SparseGF2Matrix([(0,)], 1))[:4],
            strict=True,
        ):
            _assert_same_bits(got, expected)

    @pytest.mark.parametrize("num_bits", range(5))
    def test_xor_convolve(self, num_bits):
        rng = np.random.default_rng(num_bits)
        for _ in range(50):
            a, b = (
                rng.random(2**num_bits) * (rng.random(2**num_bits) < 0.7)
                - (rng.random(2**num_bits) < 0.1) * 1e-17
                for _ in range(2)
            )
            expected = np.zeros(2**num_bits)
            for i in range(2**num_bits):
                for j in range(2**num_bits):
                    expected[i ^ j] += a[i] * b[j]
            _assert_same_bits(xor_convolve(a, b), expected)

    def test_expand_channel(self):
        rng = np.random.default_rng(1)
        for _ in range(100):
            target = tuple(sorted(rng.choice(10, int(rng.integers(1, 5)), False)))
            subset = rng.choice(target, int(rng.integers(0, len(target))), False)
            # NOTE: a repeated source column cancels in pairs.
            source = (
                tuple(sorted(rng.choice(subset, len(subset) + 1)))
                if len(subset)
                else ()
            )
            probs = rng.dirichlet(np.ones(2 ** len(source)))
            expected = np.zeros(2 ** len(target))
            for old in range(len(probs)):
                new = 0
                for position, col in enumerate(source):
                    if (old >> position) & 1:
                        new ^= 1 << target.index(col)
                expected[new] += probs[old]
            got = expand_channel(Channel(probs=probs, unique_col_ids=source), target)
            assert got.unique_col_ids == target
            _assert_same_bits(got.probs, expected)


class TestChannelSampler:
    """Tests for ChannelSampler with simplification."""

    # NOTE: 1 / log1p(-p) overflows for the smallest p, so its skips need a
    # finite scale.
    @pytest.mark.parametrize(
        "p", [0.0, 1e-14, 1e-15, 1e-16, 1e-18, 1e-300, np.nextafter(0.0, 1.0)]
    )
    @pytest.mark.parametrize("packed", [False, True])
    def test_small_error_probabilities_are_not_discarded(self, p, packed):
        """A zero first RNG draw fires any positive channel, in either output layout."""
        sampler = ChannelSampler(
            [error_probs(p)], np.ones((1, 1), dtype=np.uint8), seed=0
        )
        seeds = np.array([2**64 - int(GOLDEN)], dtype=np.uint64)
        if packed:
            samples = np.empty((4, 1), dtype=np.uint64)
            tables = sampler.word_tables(np.array([0]), np.array([0]))
            sampler.sample_words(samples, tables, seeds)
        else:
            samples = sampler.sample(4, seeds)
        np.testing.assert_array_equal(samples[:, 0], [int(p > 0), 0, 0, 0])

    def test_simple_xor_two_errors(self):
        """Test XOR of two independent error channels."""
        # Two 1-bit error channels, both affecting f0
        probs = [error_probs(0.2), error_probs(0.3)]
        transform = np.array([[1, 1]], dtype=np.uint8)  # f0 = e0 XOR e1

        sampler = ChannelSampler(probs, transform, seed=42)
        samples = sampler.sample(100_000)

        # P(f0=1) = P(e0 XOR e1 = 1) = 0.2*0.7 + 0.3*0.8 = 0.38
        freq = np.mean(np.asarray(samples[:, 0]))
        expected = 0.2 * 0.7 + 0.3 * 0.8
        assert_allclose(freq, expected, rtol=0.05)

    def test_independent_channels(self):
        """Test independent error channels affecting different f-vars."""
        probs = [error_probs(0.1), error_probs(0.2)]
        transform = np.array([[1, 0], [0, 1]], dtype=np.uint8)  # f0=e0, f1=e1

        sampler = ChannelSampler(probs, transform, seed=42)

        assert len(sampler.channels) == 2

        samples = sampler.sample(100_000)

        freq0 = np.mean(np.asarray(samples[:, 0]))
        freq1 = np.mean(np.asarray(samples[:, 1]))

        assert_allclose(freq0, 0.1, rtol=0.1)
        assert_allclose(freq1, 0.2, rtol=0.1)

    def test_channel_simplification(self):
        """Test that channels with same signature are merged."""
        # Three channels all affecting the same f-var
        probs = [error_probs(0.1), error_probs(0.1), error_probs(0.1)]
        transform = np.array([[1, 1, 1]], dtype=np.uint8)  # f0 = e0 XOR e1 XOR e2

        sampler = ChannelSampler(probs, transform, seed=42)

        # Should have simplified to fewer channels
        assert len(sampler.channels) == 1

        samples = sampler.sample(100_000)
        freq = np.mean(np.asarray(samples[:, 0]))

        # XOR of three Bernoulli(0.1)
        # P(odd number of 1s) = 3*0.1*0.9^2 + 0.1^3 = 0.244
        expected = 3 * 0.1 * 0.9**2 + 0.1**3
        assert_allclose(freq, expected, rtol=0.05)

    def test_two_bit_channel_joint_distribution_across_blocks(self):
        """Every outcome of a 2-bit channel has its probability, in every block."""
        probs = np.array([0.5, 0.2, 0.25, 0.05])
        transform = np.eye(2, dtype=np.uint8)
        sampler = ChannelSampler([probs], transform, seed=3)
        num_samples = 5 * _BLOCK_SHOTS + 123
        samples = sampler.sample(num_samples)
        outcome = samples[:, 0] + 2 * samples[:, 1]
        counts = np.bincount(outcome, minlength=4)
        sigma = np.sqrt(num_samples * probs * (1 - probs))
        assert np.all(np.abs(counts - num_samples * probs) <= 5 * sigma)

    def test_blocks_draw_independent_streams(self):
        """Every block of shots has its own random stream."""
        sampler = ChannelSampler(
            [error_probs(0.5)], np.ones((1, 1), dtype=np.uint8), seed=1
        )
        blocks = sampler.sample(3 * _BLOCK_SHOTS).reshape(3, _BLOCK_SHOTS)
        assert not np.array_equal(blocks[0], blocks[1])
        assert not np.array_equal(blocks[1], blocks[2])

    def test_identity_rounded_below_zero_still_fires_every_row(self):
        """``1 - probs[0]`` above 1 by a rounding error means a certain error."""
        probs = np.array([-1.25e-16, 0.33, 0.11, 0.56])
        sampler = ChannelSampler([probs], np.eye(2, dtype=np.uint8), seed=2)
        num_samples = 100_000
        rates = sampler.sample(num_samples).mean(axis=0)
        expected = np.array([0.33 + 0.56, 0.11 + 0.56])
        sigma = np.sqrt(expected * (1 - expected) / num_samples)
        assert np.all(np.abs(rates - expected) <= 5 * sigma)

    def test_certain_error_flips_every_row(self):
        """A channel that always fires reaches every row, last partial block too."""
        sampler = ChannelSampler(
            [error_probs(1.0)], np.ones((1, 1), dtype=np.uint8), seed=0
        )
        assert np.all(sampler.sample(2 * _BLOCK_SHOTS + 7) == 1)

    def test_seed_reproduces_samples(self):
        """Equal seeds give equal samples; consecutive calls differ."""
        probs = [error_probs(0.1), error_probs(0.2)]
        transform = np.array([[1, 0], [1, 1]], dtype=np.uint8)
        first = ChannelSampler(probs, transform, seed=5)
        second = ChannelSampler(probs, transform, seed=5)
        a, b = first.sample(10_000), second.sample(10_000)
        assert np.array_equal(a, b)
        assert not np.array_equal(first.sample(10_000), a)

    def test_zero_samples(self):
        """Sampling no shots returns an empty array with one column per f."""
        sampler = ChannelSampler(
            [error_probs(0.1)], np.ones((1, 1), dtype=np.uint8), seed=0
        )
        assert sampler.sample(0).shape == (0, 1)

    def test_empty_transform(self):
        """Test with no f-variables (empty transform)."""
        probs = [error_probs(0.1)]
        transform = np.zeros((0, 1), dtype=np.uint8)

        sampler = ChannelSampler(probs, transform, seed=42)
        samples = sampler.sample(100)

        assert samples.shape == (100, 0)

    def test_drawn_block_seeds_reproduce_samples(self):
        """sample(n) equals sample(n, block_seeds(n)), and seed draws split freely."""
        probs = [error_probs(0.1), error_probs(0.2)]
        transform = np.array([[1, 0], [1, 1]], dtype=np.uint8)
        num_samples = 3 * _BLOCK_SHOTS + 5
        expected = ChannelSampler(probs, transform, seed=8).sample(num_samples)
        drawn = ChannelSampler(probs, transform, seed=8)
        seeds = drawn.block_seeds(num_samples)
        assert np.array_equal(drawn.sample(num_samples, seeds), expected)

        whole = ChannelSampler(probs, transform, seed=9).block_seeds(5 * _BLOCK_SHOTS)
        split = ChannelSampler(probs, transform, seed=9)
        parts = [
            split.block_seeds(2 * _BLOCK_SHOTS),
            split.block_seeds(3 * _BLOCK_SHOTS),
        ]
        assert np.array_equal(np.concatenate(parts), whole)

    def test_wrong_number_of_block_seeds_raises(self):
        sampler = ChannelSampler(
            [error_probs(0.1)], np.ones((1, 1), dtype=np.uint8), seed=0
        )
        with pytest.raises(ValueError, match="block seeds"):
            sampler.sample(_BLOCK_SHOTS + 1, sampler.block_seeds(_BLOCK_SHOTS))

    def test_alias_tables_give_each_outcome_its_probability(self):
        """Each slot's own outcome and alias add up to the conditional outcome probabilities."""
        rng = np.random.default_rng(5)
        weights = [rng.random(n) for n in (1, 3, 7, 15)] + [np.array([1.0, 0.0, 2.0])]
        outcome_start = np.cumsum([0] + [len(w) for w in weights])
        cdf = np.concatenate([np.cumsum(w) / w.sum() for w in weights])
        alias_prob, alias_index = _alias_tables(outcome_start, cdf)
        for c, w in enumerate(weights):
            first, last = outcome_start[c], outcome_start[c + 1]
            count = last - first
            got = np.zeros(count)
            for slot in range(first, last):
                got[slot - first] += alias_prob[slot] / count
                got[alias_index[slot] - first] += (1 - alias_prob[slot]) / count
            assert_allclose(got, w / w.sum(), atol=1e-15)

    def test_word_tables_put_each_rows_parities_in_its_words(self):
        """A row's words are the XOR of its f-variables' columns, block by block."""
        probs = [
            pauli_channel_2_probs(*([0.01] * 15)),
            error_probs(0.2),
            error_probs(0.05),
        ]
        rng = np.random.default_rng(8)
        transform = rng.integers(0, 2, size=(70, 6), dtype=np.uint8)
        sampler = ChannelSampler(probs, transform, seed=6)
        num_f = sampler.signature_matrix.shape[1]
        num_samples = 2 * _BLOCK_SHOTS + 77
        seeds = sampler.block_seeds(num_samples)
        rows = sampler.sample(num_samples, seeds)
        # NOTE: 70 parities over two words, among them a few single f-variables.
        parities = rng.integers(0, 2, size=(70, num_f)).astype(bool)
        parities[: min(num_f, 8)] = np.eye(num_f, dtype=bool)[:8]
        bit, f_index = np.nonzero(parities)
        words = np.ones((num_samples, 2), dtype=np.uint64)
        sampler.sample_words(words, sampler.word_tables(f_index, bit), seeds)
        bits = np.unpackbits(words.view(np.uint8), axis=1, bitorder="little")
        expected = (rows @ parities.T.astype(np.uint8)) % 2
        assert np.array_equal(bits[:, :70], expected)
        assert not bits[:, 70:].any()

    def test_zero_probability_outcomes_never_occur(self):
        """An outcome of probability 0 is never drawn, from any alias slot."""
        probs = np.array([0.4, 0.0, 0.35, 0.25])
        sampler = ChannelSampler([probs], np.eye(2, dtype=np.uint8), seed=12)
        samples = sampler.sample(200_000)
        assert not np.any((samples[:, 0] == 1) & (samples[:, 1] == 0))
        assert_allclose(np.mean(samples[:, 1] & ~samples[:, 0]), 0.35, rtol=0.02)

    def test_sampled_blocks_clear_their_rows(self):
        """Sampling overwrites whatever the output array held before."""
        probs = [error_probs(0.1), error_probs(0.2)]
        transform = np.array([[1, 0], [1, 1]], dtype=np.uint8)
        num_samples = 2 * _BLOCK_SHOTS + 9
        sampler = ChannelSampler(probs, transform, seed=4)
        seeds = sampler.block_seeds(num_samples)
        expected = sampler.sample(num_samples, seeds)
        out = np.ones_like(expected)
        sampler.sample_words(out, sampler._tables.flips, seeds)
        assert np.array_equal(out, expected)


# NOTE: alias tables of 15, 3, 1, 1, 7 (3 of probability 0), 1 and 1 outcomes;
# three channels fire with probability 0.3, so their trials are one sequence.
_STREAM_CHANNELS = [
    pauli_channel_2_probs(*np.linspace(0.002, 0.04, 15)),
    np.array([0.7, 0.1, 0.15, 0.05]),
    error_probs(0.3),
    error_probs(0.3),
    heralded_pauli_channel_1_probs(0.01, 0.02, 0.0, 0.03),
    error_probs(1e-3),
    error_probs(1.0),
]
_STREAM_BITS = np.cumsum([0] + [channel_num_bits(p) for p in _STREAM_CHANNELS])
_STREAM_FIRE = np.array([1 - probs[0] for probs in _STREAM_CHANNELS])
# NOTE: numba's most threads, which it sets as a config attribute at import.
_LIMIT = numba_config.NUMBA_NUM_THREADS  # pyright: ignore[reportAttributeAccessIssue]


def _stream_sampler(seed: int) -> ChannelSampler:
    """Return a sampler of ``_STREAM_CHANNELS`` whose bits are their own f-variables."""
    num_bits = int(_STREAM_BITS[-1])
    return ChannelSampler(_STREAM_CHANNELS, np.eye(num_bits, dtype=np.uint8), seed=seed)


def _stream_outcomes(rows: np.ndarray) -> np.ndarray:
    """Return each row's outcome of each of ``_STREAM_CHANNELS``."""
    weights = np.zeros((rows.shape[-1], len(_STREAM_CHANNELS)), dtype=np.int64)
    for c in range(len(_STREAM_CHANNELS)):
        first, last = _STREAM_BITS[c], _STREAM_BITS[c + 1]
        weights[first:last, c] = 1 << np.arange(last - first)
    return rows.astype(np.int64) @ weights


def _stream_layout(sampler: ChannelSampler) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(f_index, bit)`` of rows of 33 words whose flips overflow.

    Each f-variable has a word of its own, and f-variable 6 (a channel of
    p = 0.3) also sets a bit in 20 more words, so that its outcome has more
    flips than any other.
    """
    num_f = sampler.signature_matrix.shape[1]
    wide = int(_STREAM_BITS[2])
    f_index = np.concatenate([np.arange(num_f), np.full(20, wide)])
    bit = np.concatenate([65 * np.arange(num_f), 64 * np.arange(num_f, num_f + 20) + 5])
    return f_index, bit


def _assert_binomial(counts, trials, probs):
    """Each count is within 5 sigma of its binomial mean, exact where p is 0 or 1."""
    probs = np.asarray(probs, dtype=np.float64)
    mean = trials * probs
    # NOTE: 3 more for the Poisson tails of small means.
    bound = 5 * np.sqrt(mean * (1 - probs)) + 3 * ((probs > 0) & (probs < 1))
    assert np.all(np.abs(counts - mean) <= bound), (counts, mean)


class TestTrialStreams:
    """Trial sequences of equal fire probability, and flips padded for the kernels."""

    def test_outcomes_have_their_probabilities_independently(self):
        """Every outcome has its probability, independently of other channels and rows."""
        num_rows = 200_000
        outcomes = _stream_outcomes(_stream_sampler(seed=1).sample(num_rows))
        for c, probs in enumerate(_STREAM_CHANNELS):
            counts = np.bincount(outcomes[:, c], minlength=len(probs))
            _assert_binomial(counts, num_rows, probs)
        fired = outcomes != 0
        first, second = np.triu_indices(len(_STREAM_CHANNELS), 1)
        both = (fired[:, first] & fired[:, second]).sum(axis=0)
        _assert_binomial(both, num_rows, _STREAM_FIRE[first] * _STREAM_FIRE[second])
        # NOTE: rows 2i and 2i + 1, in the same block.
        again = (fired[0::2] & fired[1::2]).sum(axis=0)
        _assert_binomial(again, num_rows // 2, _STREAM_FIRE**2)

    @pytest.mark.parametrize("num_rows", [1, 2, 3, 5])
    def test_small_blocks_give_every_row_its_probabilities(self, num_rows):
        """A block of fewer rows than a power of two drops the trials past its rows."""
        sampler = _stream_sampler(seed=2)
        calls = 12_000
        # NOTE: rows past the block's own hold a sentinel, which must survive.
        out = np.full((num_rows + 8, int(_STREAM_BITS[-1])), 7, dtype=np.uint8)
        rows = []
        for _ in range(calls):
            sampler.sample_words(out[:num_rows], sampler._tables.flips)
            rows.append(out[:num_rows].copy())
        assert np.all(out[num_rows:] == 7)
        outcomes = _stream_outcomes(np.stack(rows))
        for row in range(num_rows):
            fired = (outcomes[:, row] != 0).sum(axis=0)
            _assert_binomial(fired, calls, _STREAM_FIRE)
        for c, probs in enumerate(_STREAM_CHANNELS):
            counts = np.bincount(outcomes[..., c].ravel(), minlength=len(probs))
            _assert_binomial(counts, calls * num_rows, probs)

    def test_outcomes_do_not_depend_on_the_skips_before_them(self):
        """A fault right after another picks its outcome as any fault does."""
        probs = np.array([0.5, 0.3, 0.15, 0.05])
        sampler = ChannelSampler([probs], np.eye(2, dtype=np.uint8), seed=5)
        samples = sampler.sample(400_000)
        outcome = samples[:, 0] + 2 * samples[:, 1]
        # NOTE: a skip of 0 before a fault, within one block.
        after_fault = outcome[1:][
            (outcome[:-1] != 0) & (np.arange(1, len(outcome)) % _BLOCK_SHOTS != 0)
        ]
        after_fault = after_fault[after_fault != 0]
        counts = np.bincount(after_fault, minlength=4)[1:]
        _assert_binomial(counts, len(after_fault), probs[1:] / probs[1:].sum())

    def test_blocks_draw_their_own_outcomes(self):
        """Every block picks its faults' outcomes from a stream of its own seed."""
        probs = np.array([0.0, 1 / 3, 1 / 3, 1 / 3])
        sampler = ChannelSampler([probs], np.eye(2, dtype=np.uint8), seed=6)
        blocks = sampler.sample(3 * _BLOCK_SHOTS).reshape(3, _BLOCK_SHOTS, 2)
        assert not np.array_equal(blocks[0], blocks[1])
        assert not np.array_equal(blocks[1], blocks[2])

    @pytest.mark.parametrize("dense", [True, False])
    def test_words_hold_the_faults_of_the_rows(self, dense):
        """Dense rows, padded flips and overflow flips XOR in the faults of ``sample``."""
        sampler = _stream_sampler(seed=3)
        if dense:
            num_f = sampler.signature_matrix.shape[1]
            f_index, bit = np.arange(num_f), 7 * np.arange(num_f)
        else:
            f_index, bit = _stream_layout(sampler)
        tables = sampler.word_tables(f_index, bit)
        assert tables.padded.dense == dense
        assert dense or len(tables.padded.over_word) > 0
        num_rows = 2 * _BLOCK_SHOTS + 77
        seeds = sampler.block_seeds(num_rows)
        rows = sampler.sample(num_rows, seeds)
        words = np.ones((num_rows, int(bit.max()) // 64 + 1), dtype=np.uint64)
        sampler.sample_words(words, tables, seeds)
        bits = np.unpackbits(words.view(np.uint8), axis=1, bitorder="little")
        expected = np.zeros_like(bits)
        expected[:, bit] = rows[:, f_index]
        np.testing.assert_array_equal(bits, expected)

    def test_samples_depend_on_neither_threads_nor_parts(self, monkeypatch):
        """Blocks sampled in parallel, or in calls of whole blocks, give the serial rows."""
        if _LIMIT < 2:
            pytest.skip("needs 2 numba threads")
        sampler = _stream_sampler(seed=4)
        tables = sampler.word_tables(*_stream_layout(sampler))
        num_rows = 5 * _BLOCK_SHOTS + 77
        num_words = 33
        seeds = sampler.block_seeds(num_rows)
        constant = np.zeros(num_words, dtype=np.uint64)
        constant[0] = 1
        # NOTE: the bit of f-variable 1.
        screen = np.zeros(num_words, dtype=np.uint64)
        screen[1] = 2

        def sample(threads):
            numba.set_num_threads(threads)
            words = np.empty((num_rows, num_words), dtype=np.uint64)
            sampler.sample_words(words, tables, seeds)
            screened = np.empty_like(words)
            keep, kept = sampler.sample_screened_words(
                screened, tables, seeds, constant, screen
            )
            return words, screened, keep, kept

        original = numba.get_num_threads()
        # NOTE: every call runs the parallel kernels when numba has threads.
        monkeypatch.setattr(kernels, "PARALLEL_WORK", 1)
        try:
            serial = sample(1)
            parallel = sample(min(4, _LIMIT))
        finally:
            numba.set_num_threads(original)
        for got, expected in zip(parallel, serial, strict=True):
            np.testing.assert_array_equal(got, expected)
        words, screened, keep, kept = serial
        np.testing.assert_array_equal(screened, words ^ constant)
        np.testing.assert_array_equal(keep, (screened & screen == 0).all(axis=1))
        blocks = np.arange(num_rows) // _BLOCK_SHOTS
        np.testing.assert_array_equal(kept, np.bincount(blocks, weights=keep))
        parts = np.empty_like(words)
        for start, stop in [(0, 2 * _BLOCK_SHOTS), (2 * _BLOCK_SHOTS, num_rows)]:
            part_seeds = seeds[start // _BLOCK_SHOTS : -(-stop // _BLOCK_SHOTS)]
            sampler.sample_words(parts[start:stop], tables, part_seeds)
        np.testing.assert_array_equal(parts, words)

    @pytest.mark.parametrize("layout", ["bytes", "dense", "overflow"])
    def test_the_block_kernel_runs_as_python(self, layout):
        """``_sample_block`` as Python, which coverage sees, gives the compiled rows."""
        sampler = _stream_sampler(seed=4)
        num_f = sampler.signature_matrix.shape[1]
        flips = {
            "bytes": lambda: sampler._tables.flips,
            "dense": lambda: sampler.word_tables(
                np.arange(num_f), 3 * np.arange(num_f)
            ),
            "overflow": lambda: sampler.word_tables(*_stream_layout(sampler)),
        }[layout]()
        assert flips.padded.dense == (layout == "dense")
        width = int(flips.word.max()) + 1
        tables = sampler._kernel_tables(flips)
        # NOTE: 300 rows, not a power of two, so some trials fall past the rows.
        compiled = np.full((300, width), 5, dtype=flips.mask.dtype)
        python = compiled.copy()
        _sample_block(compiled, np.uint64(9), *tables)
        # NOTE: the uint64 scalars wrap as they do in numba.
        with np.errstate(over="ignore"):
            vars(_sample_block)["py_func"](python, np.uint64(9), *tables)
        assert compiled.any()
        np.testing.assert_array_equal(python, compiled)


@pytest.mark.parametrize("sparse", [False, True])
def test_channel_sampler_drops_bits_with_all_zero_columns(sparse):
    # NOTE: e0 and e2 flip nothing, so only the 2-bit channel's second bit is left.
    probs = [np.array([0.4, 0.1, 0.3, 0.2]), error_probs(0.3)]
    transform = np.array([[0, 1, 0]], dtype=np.uint8)
    if sparse:
        transform = SparseGF2Matrix.from_dense(transform)
    sampler = ChannelSampler(probs, transform, seed=5)
    assert [channel.unique_col_ids for channel in sampler.channels] == [(1,)]
    assert_allclose(sampler.sample(100_000)[:, 0].mean(), 0.3 + 0.2, rtol=0.05)
