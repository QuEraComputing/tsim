"""Pauli noise channels and error sampling infrastructure."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import cache, cached_property
from itertools import combinations, pairwise
from typing import NamedTuple

import numba
import numpy as np
from numba import types
from numba.extending import intrinsic

from tsim.utils.kernels import jit, kernel, lower_to
from tsim.utils.linalg import SparseGF2Matrix
from tsim.utils.rng import GOLDEN, fill_log1m, splitmix64

# NOTE: shots are sampled in blocks of this many rows, in parallel, each block
# from its own seed; a block's rows stay in cache while every channel visits
# them.
_BLOCK_SHOTS = 4096
# NOTE: the logarithms behind the geometric skips are drawn this many at a
# time, in a loop that vectorizes.
_DRAWS = 256
# NOTE: flips within this many words of a row are applied as a dense row of
# masks, in a loop that vectorizes.
_DENSE_WORDS = 8
# NOTE: XOR-ed into a block's seed for the stream of its faults' outcomes.
_OUTCOME_SALT = np.uint64(0xD1B54A32D192ED03)
# A channel's probabilities lie in [0, 1] and sum to 1 up to these tolerances.
_RANGE_TOL = 1e-6
_SUM_TOL = 1e-8 + 1e-5


@dataclass
class Channel:
    """A probability distribution over error outcomes.

    Outcome indices: bit position ``i`` corresponds
    to ``1 << i`` in ``probs``. For example, in a 2-bit channel, index 1
    (0b01) is bit pattern ``bit0=1, bit1=0`` and index 2 (0b10) is
    ``bit0=0, bit1=1``.

    Attributes:
        probs: Shape ``(2**k,)`` probability array, sums to 1, dtype float64.
        unique_col_ids: Tuple of column IDs. Entry ``i`` is the transform-column
            signature affected by channel bit ``i``.

    """

    probs: np.ndarray
    unique_col_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        """Validate channel probabilities."""
        # NOTE: NumPy's overhead dominates for a channel's few outcomes, so the
        # range is checked in plain Python and the sum without np.isclose, with
        # its tolerance.
        values = self.probs.tolist()
        low, high = min(values, default=0.0), max(values, default=0.0)
        if low < -_RANGE_TOL or high > 1.0 + _RANGE_TOL:
            raise ValueError(f"Probabilities must lie in [0, 1], but got: {self.probs}")
        if not abs(float(self.probs.sum()) - 1.0) <= _SUM_TOL:
            raise ValueError(
                f"Probabilities must sum to 1, but got: {self.probs} "
                f"(sum {np.sum(self.probs)})"
            )

    @property
    def num_bits(self) -> int:
        """Number of bits in the channel (k where probs has shape 2^k)."""
        return channel_num_bits(self.probs)


def _derived(probs: np.ndarray, unique_col_ids: tuple[int, ...]) -> Channel:
    """Return a channel computed from valid channels, without validating it again."""
    # NOTE: simplification builds a channel for nearly every input channel, and
    # the check costs more than the step that made the channel.
    channel = object.__new__(Channel)
    channel.probs = probs
    channel.unique_col_ids = unique_col_ids
    return channel


def _all_valid(channel_probs: list[np.ndarray]) -> bool:
    """Return whether every channel clearly passes ``Channel``'s checks, checked at once.

    Every channel has at least one outcome. ``Channel`` adds a channel's
    probabilities in another order, so a sum within a margin of the tolerance,
    or of probabilities that are not float64, is left to ``Channel`` to judge.
    """
    if not all(probs.dtype == np.float64 for probs in channel_probs):
        return False
    if not channel_probs:
        return True
    flat = np.concatenate(channel_probs)
    if not (flat.min() >= -_RANGE_TOL and flat.max() <= 1.0 + _RANGE_TOL):
        return False
    starts = np.cumsum([0, *(len(probs) for probs in channel_probs[:-1])])
    sums = np.add.reduceat(flat, starts)
    # NOTE: the margin is far larger than the difference that the order of
    # summation makes to float64 sums of a channel's outcomes.
    return bool(np.all(np.abs(sums - 1.0) <= _SUM_TOL - 1e-9))


def channel_num_bits(probs: np.ndarray) -> int:
    """Return the number of bits ``k`` of a channel with ``2^k`` outcomes.

    Raises:
        ValueError: If the number of outcomes is not a power of two.

    """
    num_bits = len(probs).bit_length() - 1
    if num_bits < 0 or len(probs) != 1 << num_bits:
        raise ValueError(f"a channel has 2^k outcomes, but got {len(probs)}")
    return num_bits


def error_probs(p: float) -> np.ndarray:
    """Single-bit error channel.

    Returns ``[P(bit0=0), P(bit0=1)]``.
    """
    return np.array([1 - p, p], dtype=np.float64)


def heralded_pauli_channel_1_probs(
    pi: float, px: float, py: float, pz: float
) -> np.ndarray:
    """Heralded single-qubit Pauli channel. Returns shape (8,).

    Bit layout:
    - bit 0: herald bit, written to the measurement record
    - bit 1: Z error component
    - bit 2: X error component

    The non-zero outcomes are:
    - index 0 (0b000): no herald, no Pauli error
    - index 1 (0b001): herald + I
    - index 3 (0b011): herald + Z
    - index 5 (0b101): herald + X
    - index 7 (0b111): herald + Y, represented as X+Z
    """
    probs = np.zeros(8, dtype=np.float64)
    probs[0] = 1 - pi - px - py - pz
    probs[1] = pi
    probs[3] = pz
    probs[5] = px
    probs[7] = py
    return probs


def pauli_channel_1_probs(px: float, py: float, pz: float) -> np.ndarray:
    """Single-qubit Pauli channel. Returns shape (4,).

    Bit layout:
    - bit 0: Z error component
    - bit 1: X error component

    The outcomes are:
    - index 0 (0b00): I
    - index 1 (0b01): Z
    - index 2 (0b10): X
    - index 3 (0b11): Y
    """
    return np.array([1 - px - py - pz, pz, px, py], dtype=np.float64)


def pauli_channel_2_probs(
    pix: float,
    piy: float,
    piz: float,
    pxi: float,
    pxx: float,
    pxy: float,
    pxz: float,
    pyi: float,
    pyx: float,
    pyy: float,
    pyz: float,
    pzi: float,
    pzx: float,
    pzy: float,
    pzz: float,
) -> np.ndarray:
    """Two-qubit Pauli channel. Returns shape (16,).

    Bit layout:
    - bit 0: Z error component on ``qubit_i``
    - bit 1: X error component on ``qubit_i``
    - bit 2: Z error component on ``qubit_j``
    - bit 3: X error component on ``qubit_j``

    With that layout, index ``z_i + 2*x_i + 4*z_j + 8*x_j`` stores the
    probability for the corresponding two-qubit Pauli outcome. The arguments
    follow Stim's naming convention: ``pix`` is I on ``qubit_i`` and X on
    ``qubit_j``, ``pzi`` is Z on ``qubit_i`` and I on ``qubit_j``, etc.
    """
    remainder = (
        1
        - pix
        - piy
        - piz
        - pxi
        - pxx
        - pxy
        - pxz
        - pyi
        - pyx
        - pyy
        - pyz
        - pzi
        - pzx
        - pzy
        - pzz
    )
    probs = np.array(
        [
            remainder,  # index 0 (0b0000): II
            pzi,  # index 1 (0b0001): ZI
            pxi,  # index 2 (0b0010): XI
            pyi,  # index 3 (0b0011): YI
            piz,  # index 4 (0b0100): IZ
            pzz,  # index 5 (0b0101): ZZ
            pxz,  # index 6 (0b0110): XZ
            pyz,  # index 7 (0b0111): YZ
            pix,  # index 8 (0b1000): IX
            pzx,  # index 9 (0b1001): ZX
            pxx,  # index 10 (0b1010): XX
            pyx,  # index 11 (0b1011): YX
            piy,  # index 12 (0b1100): IY
            pzy,  # index 13 (0b1101): ZY
            pxy,  # index 14 (0b1110): XY
            pyy,  # index 15 (0b1111): YY
        ],
        dtype=np.float64,
    )
    return probs


def correlated_error_probs(probabilities: list[float]) -> np.ndarray:
    """Build probability distribution for correlated error chain.

    Given conditional probabilities [p1, p2, ..., pk] from a chain of
    CORRELATED_ERROR(p1) ELSE_CORRELATED_ERROR(p2) ... ELSE_CORRELATED_ERROR(pk),
    computes the joint probability distribution over 2^k outcomes.

    Since errors are mutually exclusive, only outcomes with at most one bit set
    have non-zero probability.
    - ``probs[0]`` is the probability that no branch fires.
    - ``probs[1 << i]`` is the probability that branch ``i`` fires after all
      previous branches did not fire.

    Args:
        probabilities: List of conditional probabilities [p1, p2, ..., pk]

    Returns:
        Array of shape (2^k,) with probabilities for each outcome.

    """
    k = len(probabilities)
    return chain_error_probs([1 << i for i in range(k)], probabilities, k)


def chain_error_probs(
    masks: list[int], probabilities: list[float], num_bits: int
) -> np.ndarray:
    """Build the distribution of a correlated error chain whose links set given bits.

    Link ``j`` fires, after all previous links did not, with probability
    ``p_j · ∏_{i<j} (1 − p_i)``, and then sets the bits of ``masks[j]``. Links
    with equal masks add up, and ``probs[0]`` also holds the probability that no
    link fires.

    Args:
        masks: Bit pattern of each link, below ``2^num_bits``.
        probabilities: Conditional probability of each link.
        num_bits: Number of bits of the channel.

    Returns:
        Array of shape ``(2^num_bits,)`` with probabilities for each outcome.

    """
    probs = np.zeros(2**num_bits, dtype=np.float64)
    no_error_so_far = 1.0
    for mask, p in zip(masks, probabilities, strict=True):
        probs[mask] += no_error_so_far * p
        no_error_so_far *= 1 - p
    probs[0] += no_error_so_far
    return probs


def xor_convolve(probs_a: np.ndarray, probs_b: np.ndarray) -> np.ndarray:
    """XOR convolution of two probability distributions.

    Computes P(A XOR B = o) = sum_{a ^ b = o} P(A=a) * P(B=b)

    Args:
        probs_a: Shape (2^k,) probabilities for channel A
        probs_b: Shape (2^k,) probabilities for channel B (same size as A)

    Returns:
        Shape (2^k,) probabilities for the combined channel

    """
    n = len(probs_a)
    if len(probs_b) != n:
        raise ValueError("Both channels must have same number of outcomes")

    # NOTE: The convolution could be done in O(n*log(n)) using Walsh-Hadamard transform.
    # But since probability arrays are usually limited to <=16 entries, this is not
    # worth the complexity. On both paths, each outcome o adds its terms
    # P(A=a) * P(B=a^o) to 0 in order of a, as a double loop over a and b does:
    # in plain Python for few outcomes, where NumPy's overhead dominates, and
    # otherwise row by row over the products gathered by ``_xor_gather``. Both
    # multiply in float64, float32 inputs too (Tsim's channels are float64).
    if n <= 8:
        b_probs = probs_b.tolist()
        result = [0.0] * n
        for a, p in enumerate(probs_a.tolist()):
            for b, q in enumerate(b_probs):
                result[a ^ b] += p * q
        return np.array(result, dtype=np.float64)
    products = np.multiply.outer(
        np.asarray(probs_a, dtype=np.float64), np.asarray(probs_b, dtype=np.float64)
    )
    return np.add.reduce(products[_xor_gather(n)], axis=0, initial=0.0)


@cache
def _xor_gather(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return indices that gather ``products[a, a ^ o]`` into row ``a``, column ``o``."""
    index = np.arange(n)
    return index[:, None], index[:, None] ^ index[None, :]


def reduce_null_bits(
    channels: list[Channel], null_col_id: int | None = None
) -> list[Channel]:
    """Remove bits corresponding to the null column (all-zero column).

    If a channel has bits mapped to null_col_id (representing an all-zero
    column in the transform matrix), those bits don't affect any f-variable
    and can be marginalized out by summing over them.

    Args:
        channels: List of channels
        null_col_id: Column ID representing the all-zero column, or None if
            there is no all-zero column.

    Returns:
        List of channels with null bits marginalized out. Channels with all
        null entries are removed entirely (they have no effect on outputs).

    """
    if null_col_id is None:
        # No null column, nothing to reduce
        return channels

    result: list[Channel] = []

    for channel in channels:
        # NOTE: most channels have no null bit and are kept as they are; one
        # without bits goes on, to be removed.
        if channel.unique_col_ids and null_col_id not in channel.unique_col_ids:
            result.append(channel)
            continue
        n = channel.num_bits
        non_null_positions = [
            i
            for i, col_id in enumerate(channel.unique_col_ids)
            if col_id != null_col_id
        ]

        if len(non_null_positions) == 0:
            # All entries are null, channel has no effect - remove it
            continue

        # Marginalize out null bits by summing their tensor axes. The Fortran
        # order reshape makes axis i correspond to little-endian bit i.
        new_col_ids = tuple(channel.unique_col_ids[i] for i in non_null_positions)
        new_num_bits = len(non_null_positions)
        sum_axes = tuple(i for i in range(n) if i not in non_null_positions)
        probs_tensor = channel.probs.reshape((2,) * n, order="F")
        new_probs = probs_tensor.sum(axis=sum_axes).reshape(2**new_num_bits, order="F")

        result.append(_derived(new_probs, new_col_ids))

    return result


def normalize_channels(channels: list[Channel]) -> list[Channel]:
    """Normalize channels by sorting unique_col_ids, permuting probs accordingly.

    This ensures channels affecting the same set of columns have identical
    ``unique_col_ids`` tuples, enabling ``merge_identical_channels`` to group
    them. The probability tensor is transposed using the same axis permutation
    so little-endian outcome bits continue to refer to the matching column IDs.

    Args:
        channels: List of channels

    Returns:
        List of channels with sorted unique_col_ids

    """
    result: list[Channel] = []

    for channel in channels:
        col_ids = channel.unique_col_ids
        if all(a <= b for a, b in pairwise(col_ids)):
            # NOTE: sorted already, as most are; the transpose would copy it.
            result.append(channel)
            continue
        n = len(col_ids)
        axis_perm = sorted(range(n), key=col_ids.__getitem__)
        probs_tensor = channel.probs.reshape((2,) * n, order="F")
        new_probs = probs_tensor.transpose(axis_perm).reshape(2**n, order="F")

        result.append(_derived(new_probs, tuple(col_ids[i] for i in axis_perm)))

    return result


def fold_duplicate_channel_bits(channels: list[Channel]) -> list[Channel]:
    """Canonicalize channels by XOR-folding duplicate column IDs.

    If two bits in the same channel have identical column signatures, sampling
    both bits only affects the reduced error basis through their parity. This
    replaces those duplicate bits with one bit whose probability is the sum of
    all old outcomes with the same XOR-folded value.

    Args:
        channels: List of channels with sorted unique_col_ids

    Returns:
        List of channels whose unique_col_ids contain no duplicates

    """
    result: list[Channel] = []

    for channel in channels:
        old_col_ids = channel.unique_col_ids
        new_col_ids = tuple(dict.fromkeys(old_col_ids))

        if len(new_col_ids) == len(old_col_ids):
            result.append(channel)
            continue

        col_to_new_pos = {col: pos for pos, col in enumerate(new_col_ids)}
        new_probs = np.zeros(2 ** len(new_col_ids), dtype=np.float64)

        for old_idx in range(len(channel.probs)):
            new_idx = 0
            for old_pos, col in enumerate(old_col_ids):
                if (old_idx >> old_pos) & 1:
                    new_idx ^= 1 << col_to_new_pos[col]
            new_probs[new_idx] += channel.probs[old_idx]

        result.append(_derived(new_probs, new_col_ids))

    return result


def expand_channel(channel: Channel, target_col_ids: tuple[int, ...]) -> Channel:
    """Expand a channel's distribution to a larger signature set.

    The channel's existing column IDs must be a strict subset of
    ``target_col_ids`` when considered as sets, and both tuples must be sorted.
    New target bit positions are treated as always zero.

    Duplicate source column IDs are allowed. When multiple source bits map to
    the same target bit, their contribution is XORed, matching GF(2)
    composition. Duplicate target column IDs are not allowed; channels with
    duplicate IDs should be canonicalized before subset absorption.

    Args:
        channel: Channel to expand (must have sorted unique_col_ids)
        target_col_ids: Target signature set (must be sorted superset)

    Returns:
        New channel with expanded distribution

    """
    source_col_ids = channel.unique_col_ids
    if source_col_ids != tuple(sorted(source_col_ids)):
        raise ValueError("Source must be sorted")
    if target_col_ids != tuple(sorted(target_col_ids)):
        raise ValueError("Target must be sorted")
    if len(set(target_col_ids)) != len(target_col_ids):
        raise ValueError("Target must not contain duplicates")
    if not set(source_col_ids) < set(target_col_ids):
        raise ValueError("Source must be strict subset")

    # Map source columns to their positions in target
    source_to_target = {s: target_col_ids.index(s) for s in source_col_ids}
    n_target = len(target_col_ids)
    new_probs = np.zeros(2**n_target, dtype=np.float64)

    # Map each old bit pattern to the expanded pattern.
    # Use XOR so duplicate source columns cancel mod 2.
    new_idx = np.zeros(len(channel.probs), dtype=np.int64)
    old_idx = np.arange(len(channel.probs))
    for src_pos, src_col in enumerate(source_col_ids):
        new_idx ^= ((old_idx >> src_pos) & 1) << source_to_target[src_col]
    # NOTE: add.at adds in index order, as a loop over the old patterns would.
    np.add.at(new_probs, new_idx, channel.probs)

    return _derived(new_probs, target_col_ids)


def merge_identical_channels(channels: list[Channel]) -> list[Channel]:
    """Merge all channels with identical signature sets.

    Groups channels by their unique_col_ids and convolves all channels
    in each group into a single channel.

    Args:
        channels: List of channels

    Returns:
        List with at most one channel per unique signature set

    """
    groups: dict[tuple[int, ...], list[Channel]] = defaultdict(list)

    for channel in channels:
        key = channel.unique_col_ids
        groups[key].append(channel)

    result: list[Channel] = []

    for col_ids, group in groups.items():
        if len(group) == 1:
            result.append(group[0])
        else:
            # Convolve all channels in the group
            combined_probs = group[0].probs.copy()
            for channel in group[1:]:
                combined_probs = xor_convolve(combined_probs, channel.probs)
            result.append(_derived(combined_probs, col_ids))

    return result


def absorb_subset_channels(channels: list[Channel], max_bits: int = 4) -> list[Channel]:
    """Absorb channels whose signatures are subsets of others.

    If channel A's signatures are a strict subset of channel B's signatures,
    and |B| <= max_bits, then A is absorbed into B.

    Args:
        channels: List of channels
        max_bits: Maximum number of bits allowed per channel

    Returns:
        List in which no channel is a strict subset of another of at most
        ``max_bits`` signatures

    """
    # NOTE: largest first, so that every channel is absorbed into the first
    # channel that contains it.
    channels = sorted(channels, key=lambda c: -len(c.unique_col_ids))

    # NOTE: a channel of at most max_bits signatures has few strict subsets, so
    # they are looked up instead of compared with every other channel.
    # Keyed by sorted signatures, as combinations of sorted signatures come out.
    by_signatures: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for j, channel in enumerate(channels):
        by_signatures[tuple(sorted(set(channel.unique_col_ids)))].append(j)

    result: list[Channel] = []
    absorbed: set[int] = set()

    for i, channel_i in enumerate(channels):
        if i in absorbed:
            continue

        signatures = sorted(set(channel_i.unique_col_ids))
        current_probs = channel_i.probs.copy()
        current_col_ids = channel_i.unique_col_ids

        if len(signatures) <= max_bits:
            subsets = (
                subset
                for size in range(len(signatures))
                for subset in combinations(signatures, size)
            )
            subset_channels = sorted(
                j
                for subset in subsets
                for j in by_signatures.get(subset, ())
                if j > i and j not in absorbed
            )
            for j in subset_channels:
                # Expand channel_j to match channel_i's signatures and convolve
                expanded_j = expand_channel(channels[j], current_col_ids)
                current_probs = xor_convolve(current_probs, expanded_j.probs)
                absorbed.add(j)

        result.append(_derived(current_probs, current_col_ids))

    return result


def simplify_channels(
    channels: list[Channel], max_bits: int = 4, null_col_id: int | None = None
) -> list[Channel]:
    """Simplify channels by removing null columns, folding, merging identical and absorbing subsets.

    Args:
        channels: List of channels to simplify
        max_bits: Maximum number of bits allowed per channel
        null_col_id: Column ID representing the all-zero column, or None if
            there is no all-zero column.

    Returns:
        Simplified list of channels

    """
    channels = reduce_null_bits(channels, null_col_id)
    channels = normalize_channels(channels)
    channels = fold_duplicate_channel_bits(channels)
    channels = merge_identical_channels(channels)
    channels = absorb_subset_channels(channels, max_bits)
    return channels


def unique_columns(
    matrix: SparseGF2Matrix,
) -> tuple[list[tuple[int, ...]], np.ndarray]:
    """Return the distinct columns of ``matrix`` and the index of each column among them.

    The distinct columns are sorted row-index tuples, in the order of
    ``np.unique(dense, axis=1)``: lexicographic, row 0 first.
    """
    # NOTE: each column is keyed by the bytes of its row indices r, encoded as
    # big-endian 2^32 - 1 - r: comparing keys then compares the negated row
    # indices, a proper prefix first, so sorting the keys gives the dense order.
    # Python then touches each column once, as a bytes slice.
    num_rows, num_cols = matrix.shape
    lengths = np.fromiter((len(row) for row in matrix.rows), np.int64, num_rows)
    flat_cols = np.fromiter(
        (c for row in matrix.rows for c in row), np.int64, int(lengths.sum())
    )
    flat_rows = np.repeat(np.arange(num_rows, dtype=np.int64), lengths)
    # The row indices of column c, in increasing order, are
    # column_rows[start[c] : end[c]].
    column_rows = flat_rows[np.argsort(flat_cols, kind="stable")]
    end = np.cumsum(np.bincount(flat_cols, minlength=num_cols)).tolist()
    start = [0, *end][:-1]
    keys = (np.uint32(0xFFFFFFFF) - column_rows.astype(np.uint32)).astype(">u4")
    buffer = keys.tobytes()
    column_keys = [buffer[4 * s : 4 * e] for s, e in zip(start, end, strict=True)]
    # A column of each key.
    column_of = dict(zip(column_keys, range(num_cols), strict=True))
    distinct = sorted(column_of)
    rank = {key: k for k, key in enumerate(distinct)}
    column_ids = np.fromiter((rank[key] for key in column_keys), np.int64, num_cols)
    rows = column_rows.tolist()
    signatures = [
        tuple(rows[start[column_of[key]] : end[column_of[key]]]) for key in distinct
    ]
    return signatures, column_ids


class ChannelSampler:
    """Samples from multiple error channels and transforms to a reduced basis.

    This class combines multiple error channels (each producing error bits e0, e1, ...)
    and applies a linear transformation over GF(2) to convert samples from the original
    "e" basis to a reduced "f" basis using geometric-skip sampling optimized for
    low-noise regimes.

    ``f_i = error_transform_ij * e_j mod 2``. Within each channel,
    probability-array bit 0 corresponds to the first produced error bit, bit 1
    to the second, and so on.

    Channels are automatically simplified by:
    1. Removing bits e_i that do not affect any f-variable (i.e. all-zero columns in error_transform)
    2. Folding duplicate column IDs, i.e. channels whose column signatures contain duplicate IDs.
    3. Merging channels with identical column signatures, i.e. channels whose corresponding
        columns in error_transform are identical.
    4. Absorbing channels whose signatures are subsets of others, i.e. channels whose corresponding
        columns in error_transform are a strict subset of another channel's columns.

    Example:
        >>> probs = [error_probs(0.1), error_probs(0.2)]  # two 1-bit channels
        >>> transform = np.array([[1, 1]])  # f0 = e0 XOR e1
        >>> sampler = ChannelSampler(probs, transform)
        >>> samples = sampler.sample(1000)  # shape (1000, 1)

    """

    def __init__(
        self,
        channel_probs: list[np.ndarray],
        error_transform: np.ndarray | SparseGF2Matrix,
        seed: int | np.random.SeedSequence | None = None,
    ):
        """Initialize the sampler with channel probabilities and a basis transformation.

        Args:
            channel_probs: List of probability arrays. Channel i has shape (2^k_i,)
                and produces k_i error bits starting at index sum(k_0:k_{i-1}).
                For example, if channels have shapes [(4,), (2,), (4,)], they
                produce variables [e0,e1], [e2], [e3,e4].
            error_transform: Binary matrix of shape (num_f, num_e) where entry [i, j] = 1
                means f_i depends on e_j. For example, if row 0 is [0, 1, 0, 1],
                then f0 = e1 XOR e3. Dense (nonzero entries count as 1) or a
                ``SparseGF2Matrix``, as ``prepare_graph`` returns.
            seed: Random seed for sampling, a non-negative int or a
                ``np.random.SeedSequence``. If None, a random seed is generated.

        """
        if not isinstance(error_transform, SparseGF2Matrix):
            error_transform = SparseGF2Matrix.from_dense(error_transform)
        signatures, inverse = unique_columns(error_transform)
        null_col_id = 0 if signatures and not signatures[0] else None

        # Create Channel objects with unique_col_ids from inverse mapping
        num_bits = [channel_num_bits(probs) for probs in channel_probs]
        column_ids = inverse.tolist()
        if sum(num_bits) > len(column_ids):
            raise ValueError(
                f"the channels have {sum(num_bits)} error bits, but error_transform "
                f"has {len(column_ids)} columns"
            )
        # NOTE: when a channel is invalid, Channel raises its error.
        make = _derived if _all_valid(channel_probs) else Channel
        channels: list[Channel] = []
        e_offset = 0
        for probs, bits in zip(channel_probs, num_bits, strict=True):
            channels.append(make(probs, tuple(column_ids[e_offset : e_offset + bits])))
            e_offset += bits

        self.channels = simplify_channels(channels, null_col_id=null_col_id)
        self.signature_matrix = SparseGF2Matrix(signatures, error_transform.shape[0])

        self._rng = np.random.default_rng(seed)
        self._tables = _fire_tables(self.channels, self.signature_matrix)

    def block_seeds(self, num_samples: int) -> np.ndarray:
        """Draw the seeds of the blocks of the next ``num_samples`` samples."""
        num_blocks = -(-num_samples // _BLOCK_SHOTS)
        return self._rng.integers(0, 2**64, size=num_blocks, dtype=np.uint64)

    def sample(
        self, num_samples: int = 1, seeds: np.ndarray | None = None
    ) -> np.ndarray:
        """Sample from all error channels and transform to new error basis.

        Uses geometric-skip sampling, optimized for low-noise regimes where
        P(non-identity) << 1 per channel. Blocks of shots are sampled in
        parallel, each from its own seed, so the samples depend on the seed and
        ``num_samples`` but not on the number of threads.

        Args:
            num_samples: Number of samples to draw.
            seeds: The blocks' seeds from ``block_seeds(num_samples)``; drawn
                here if ``None``.

        Returns:
            NumPy array of shape (num_samples, num_f) with uint8 values indicating
            which f-variables are set for each sample.

        """
        num_f = self.signature_matrix.shape[1]
        result = np.empty((num_samples, num_f), dtype=np.uint8)
        self.sample_words(result, self._tables.flips, seeds)
        return result

    def word_tables(
        self, f_index: np.ndarray, bit: np.ndarray, *, bits: int = 64
    ) -> WordTables:
        """Return the fault outcomes' flips on rows of words of ``bits`` bits.

        F-variable ``f_index[j]`` flips bit ``bit[j]`` of a row (bit ``b`` is bit
        ``b % bits`` of word ``b // bits``), so a row holds the XOR of its set
        f-variables' bits. The pairs must be distinct. Rows are of uint64 words
        for ``bits=64`` and of a uint8 per bit for ``bits=1``.
        """
        flips = self._tables.flips
        num_f = self.signature_matrix.shape[1]
        order = np.argsort(f_index, kind="stable")
        targets = np.asarray(bit, dtype=np.int64)[order]
        column_start = np.searchsorted(np.asarray(f_index)[order], np.arange(num_f + 1))
        # NOTE: each outcome's flipped f-variables expand into their bits; a bit
        # that an even number of them flip cancels.
        first = column_start[flips.word]
        count = column_start[flips.word + 1] - first
        entry = np.arange(count.sum()) + np.repeat(
            first - np.cumsum(count) + count, count
        )
        num_outcomes = len(flips.start) - 1
        outcome = np.repeat(
            np.repeat(np.arange(num_outcomes), np.diff(flips.start)), count
        )
        span = int(targets.max(initial=0)) + 1
        flat, parity = np.unique(outcome * span + targets[entry], return_counts=True)
        flat = flat[parity % 2 == 1]
        outcome, flipped = flat // span, flat % span
        word = flipped // bits
        runs = np.flatnonzero(
            np.diff(outcome, prepend=-1).astype(bool)
            | np.diff(word, prepend=-1).astype(bool)
        )
        ones = np.left_shift(np.uint64(1), (flipped % bits).astype(np.uint64))
        mask = np.bitwise_or.reduceat(ones, runs) if len(runs) else ones
        start = np.searchsorted(outcome[runs], np.arange(num_outcomes + 1))
        if bits == 1:
            mask = mask.astype(np.uint8)
        return WordTables(start.astype(np.int64), word[runs].astype(np.int64), mask)

    def sample_words(
        self, out: np.ndarray, flips: WordTables, seeds: np.ndarray | None = None
    ) -> None:
        """Write ``len(out)`` rows of noise into ``out``, as ``flips`` sets their words.

        Row ``r`` is drawn as ``sample`` draws row ``r``: block by block from
        ``seeds``, so every layout of the rows holds the same faults.
        """
        num_samples = len(out)
        if seeds is None:
            seeds = self.block_seeds(num_samples)
        num_blocks = -(-num_samples // _BLOCK_SHOTS)
        if len(seeds) != num_blocks:
            raise ValueError(
                f"{num_samples} samples need {num_blocks} block seeds, got {len(seeds)}"
            )
        _sample_blocks(
            num_samples * len(self._tables.p_fire),
            out,
            seeds,
            *self._kernel_tables(flips),
        )

    def sample_screened_words(
        self,
        out: np.ndarray,
        flips: WordTables,
        seeds: np.ndarray,
        constant: np.ndarray,
        screen: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """``sample_words``, then XOR ``constant`` into each row and screen it.

        Returns whether each row has no ``screen`` bit, and the number of such
        rows in each block of ``_BLOCK_SHOTS``. ``constant`` and ``screen`` cover
        every word of a row.
        """
        num_samples = len(out)
        num_blocks = -(-num_samples // _BLOCK_SHOTS)
        if len(seeds) != num_blocks:
            raise ValueError(
                f"{num_samples} samples need {num_blocks} block seeds, got {len(seeds)}"
            )
        if not (len(constant) == len(screen) == out.shape[1]):
            raise ValueError("constant and screen must cover every word of a row")
        keep = np.empty(num_samples, dtype=np.bool_)
        kept = np.empty(num_blocks, dtype=np.int64)
        _sample_screened_blocks(
            num_samples * len(self._tables.p_fire),
            out,
            seeds,
            *self._kernel_tables(flips),
            constant,
            screen,
            keep,
            kept,
        )
        return keep, kept

    def _kernel_tables(self, flips: WordTables) -> tuple:
        """Return the arguments of ``_sample_block`` after the rows and the seed."""
        t = self._tables
        return (
            t.group_start,
            t.group_channel,
            t.group_scale,
            t.outcome_start,
            t.alias_prob,
            t.alias_index,
            *flips.padded,
        )


@dataclass(frozen=True, eq=False)
class WordTables:
    """The words each fault outcome XORs into a row.

    Outcome ``k`` XORs ``mask[j]`` into word ``word[j]`` of its row, for ``j`` in
    ``start[k] … start[k+1] - 1``.
    """

    start: np.ndarray
    word: np.ndarray
    mask: np.ndarray

    @cached_property
    def padded(self) -> _PaddedFlips:
        """Return the flips as the CPU sampler's kernels apply them."""
        return _padded_flips(self)


class _FireTables(NamedTuple):
    """Geometric-skip sampling tables of the channels that can fire.

    Channel ``c`` fires with probability ``p_fire[c]``. Its non-identity
    outcomes are ``outcome_start[c] … outcome_start[c+1] - 1``, and outcome
    ``k`` flips the f-variables ``flips.word[flips.start[k] : flips.start[k+1]]``:
    ``flips`` writes rows of one uint8 per f-variable.

    The samplers pick outcomes with Walker alias tables: among a channel's ``n``
    outcomes from ``first``, slot ``i`` is outcome ``first + i`` with probability
    ``alias_prob[first + i]`` and otherwise ``alias_index[first + i]``.

    The channels of equal fire probability form a group: group ``g`` is the
    channels ``group_channel[group_start[g] : group_start[g+1]]``, whose trials
    the samplers draw as one sequence of geometric skips
    ``floor(log(1 - u) * group_scale[g])``, with ``group_scale[g] = 1 / log1p(-p)``
    clamped to a finite value.
    """

    p_fire: np.ndarray
    outcome_start: np.ndarray
    flips: WordTables
    alias_prob: np.ndarray
    alias_index: np.ndarray
    group_start: np.ndarray
    group_channel: np.ndarray
    group_scale: np.ndarray


def _fire_tables(
    channels: list[Channel], signature_matrix: SparseGF2Matrix
) -> _FireTables:
    """Return the sampling tables of ``channels``.

    A channel fires with the total probability of its non-identity outcomes,
    clipped to [0, 1]: ``1 - probs[0]`` can exceed 1 by a rounding error, and it
    loses precision for small probabilities.

    Args:
        channels: The noise channels.
        signature_matrix: Matrix of shape (num_signatures, num_f) whose row
            ``col_id`` lists the f-variables that column ID flips.

    """
    # NOTE: the tables are built by kernels over the channels laid end to end,
    # since a Python loop over each channel's outcomes dominated large compiles.
    num_bits = np.array([len(c.unique_col_ids) for c in channels], dtype=np.int64)
    col_start = np.zeros(len(channels) + 1, dtype=np.int64)
    np.cumsum(num_bits, out=col_start[1:])
    probs_start = np.zeros(len(channels) + 1, dtype=np.int64)
    np.cumsum(np.left_shift(1, num_bits), out=probs_start[1:])
    flat_probs = (
        np.concatenate([c.probs for c in channels]).astype(np.float64)
        if channels
        else np.zeros(0)
    )
    col_ids = np.fromiter(
        (col for c in channels for col in c.unique_col_ids),
        dtype=np.int64,
        count=int(col_start[-1]),
    )
    rows = signature_matrix.rows
    support_start = np.zeros(len(rows) + 1, dtype=np.int64)
    np.cumsum([len(row) for row in rows], out=support_start[1:])
    supports = np.fromiter(
        (f for row in rows for f in row), dtype=np.int64, count=int(support_start[-1])
    )
    p_fire, outcome_start, cdf, fired = _cdf_tables(probs_start, flat_probs)
    flip_start, flip_cols = _flip_tables(
        fired,
        col_start,
        col_ids,
        support_start,
        supports,
        signature_matrix.shape[1],
    )
    alias_prob, alias_index = _alias_tables(outcome_start, cdf)
    group_p, group = np.unique(p_fire, return_inverse=True)
    group_start = np.zeros(len(group_p) + 1, dtype=np.int64)
    np.cumsum(np.bincount(group, minlength=len(group_p)), out=group_start[1:])
    with np.errstate(divide="ignore", over="ignore"):
        scale = 1.0 / np.log1p(-group_p)
    # NOTE: 1 / log1p(-p) overflows for p below about 1e-308; a finite scale makes
    # a logarithm of 0 a skip of 0, not NaN. For p = 1 it is -0, and every trial
    # fires.
    scale = np.maximum(scale, np.finfo(np.float64).min)
    return _FireTables(
        p_fire=p_fire,
        outcome_start=outcome_start,
        flips=WordTables(
            flip_start, flip_cols, np.ones(len(flip_cols), dtype=np.uint8)
        ),
        alias_prob=alias_prob,
        alias_index=alias_index,
        group_start=group_start,
        group_channel=np.argsort(group, kind="stable").astype(np.int64),
        group_scale=scale,
    )


@jit
def _cdf_tables(probs_start, probs):
    """Return the tables of the channels that can fire, and the channels' indices.

    Channel ``c`` has the outcome probabilities ``probs[probs_start[c] :
    probs_start[c + 1]]``. Returns ``p_fire``, ``outcome_start`` and the
    conditional CDF of each channel's non-identity outcomes, laid end to end,
    for the channels that can fire, and those channels' indices.
    """
    num_channels = len(probs_start) - 1
    p_fire = np.empty(num_channels, dtype=np.float64)
    outcome_start = np.zeros(num_channels + 1, dtype=np.int64)
    cdf = np.empty(len(probs), dtype=np.float64)
    fired = np.empty(num_channels, dtype=np.int64)
    kept = 0
    size = 0
    for c in range(num_channels):
        first, last = probs_start[c], probs_start[c + 1]
        # NOTE: max keeps a -0.0 that np.clip would make 0.0, but adding it to
        # 0.0 gives 0.0, so the sums are np.cumsum(np.clip(probs, 0, None)) bit
        # for bit, and so are the tables built from them.
        total = 0.0
        for k in range(first + 1, last):
            total += max(probs[k], 0.0)
            cdf[size + k - first - 1] = total
        if total == 0.0:
            continue
        for k in range(size, size + last - first - 1):
            cdf[k] /= total
        size += last - first - 1
        p_fire[kept] = min(total, 1.0)
        fired[kept] = c
        kept += 1
        outcome_start[kept] = size
    return (
        p_fire[:kept].copy(),
        outcome_start[: kept + 1].copy(),
        cdf[:size].copy(),
        fired[:kept].copy(),
    )


@jit
def _flip_tables(channels, col_start, col_ids, support_start, supports, num_f):
    """Return ``WordTables.start`` and ``word`` of the outcomes of ``channels``.

    Channel ``c`` has the bits of column IDs ``col_ids[col_start[c] :
    col_start[c + 1]]``, and column ID ``i`` flips the f-variables
    ``supports[support_start[i] : support_start[i + 1]]``. An outcome flips the
    f-variables that an odd number of its bits flip, in increasing order.
    """
    parity = np.zeros(num_f, dtype=np.bool_)
    seen = np.full(num_f, -1, dtype=np.int64)
    touched = np.empty(num_f, dtype=np.int64)
    num_outcomes = 0
    for c in channels:
        num_outcomes += (1 << (col_start[c + 1] - col_start[c])) - 1
    flip_start = np.zeros(num_outcomes + 1, dtype=np.int64)
    flip_cols = np.empty(16, dtype=np.int64)
    size = 0
    outcome = 0
    for c in channels:
        first = col_start[c]
        bits = col_start[c + 1] - first
        for pattern in range(1, 1 << bits):
            count = 0
            for b in range(bits):
                if (pattern >> b) & 1:
                    col = col_ids[first + b]
                    for j in range(support_start[col], support_start[col + 1]):
                        f = supports[j]
                        if seen[f] != outcome:
                            seen[f] = outcome
                            touched[count] = f
                            count += 1
                        parity[f] = not parity[f]
            if size + count > len(flip_cols):
                grown = np.empty(2 * (size + count), dtype=np.int64)
                grown[:size] = flip_cols[:size]
                flip_cols = grown
            for f in np.sort(touched[:count]):
                if parity[f]:
                    flip_cols[size] = f
                    size += 1
                parity[f] = False
            outcome += 1
            flip_start[outcome] = size
    return flip_start, flip_cols[:size].copy()


@jit
def _alias_tables(outcome_start, cdf):
    """Return Vose's alias tables of every channel's conditional outcomes.

    ``small`` and ``large`` are stacks of slots, filled and emptied in the order
    that lists with ``append`` and ``pop`` would be.
    """
    alias_prob = np.ones(len(cdf))
    alias_index = np.arange(len(cdf))
    small = np.empty(len(cdf), dtype=np.int64)
    large = np.empty(len(cdf), dtype=np.int64)
    scaled = np.empty(len(cdf), dtype=np.float64)
    for c in range(len(outcome_start) - 1):
        first, last = outcome_start[c], outcome_start[c + 1]
        count = last - first
        if count == 1:
            continue
        previous = 0.0
        for i in range(count):
            scaled[i] = (cdf[first + i] - previous) * count
            previous = cdf[first + i]
        num_small = 0
        num_large = 0
        for i in range(count):
            if scaled[i] < 1.0:
                small[num_small] = i
                num_small += 1
        for i in range(count):
            if scaled[i] >= 1.0:
                large[num_large] = i
                num_large += 1
        while num_small and num_large:
            num_small -= 1
            num_large -= 1
            low, high = small[num_small], large[num_large]
            alias_prob[first + low] = scaled[low]
            alias_index[first + low] = first + high
            scaled[high] -= 1.0 - scaled[low]
            if scaled[high] < 1.0:
                small[num_small] = high
                num_small += 1
            else:
                large[num_large] = high
                num_large += 1
        # NOTE: the slots left over have probability 1 up to rounding.
        for i in range(num_small):
            alias_prob[first + small[i]] = 1.0
        for i in range(num_large):
            alias_prob[first + large[i]] = 1.0
    return alias_prob, alias_index


class _PaddedFlips(NamedTuple):
    """Each fault outcome's flips, padded to one count for the kernels.

    Outcome ``k`` XORs ``mask[k, j]`` into word ``word[k, j]`` of its row (word
    ``j`` if ``dense``) for every ``j``, then ``over_mask[i]`` into word
    ``over_word[i]`` for ``i`` in ``over_start[k] … over_start[k+1] - 1``.
    Padding masks are 0. The first loop has the same length for every fault,
    so the CPU predicts its end, unlike that of a loop over an outcome's flips.
    """

    word: np.ndarray
    mask: np.ndarray
    over_start: np.ndarray
    over_word: np.ndarray
    over_mask: np.ndarray
    dense: bool


def _padded_flips(flips: WordTables) -> _PaddedFlips:
    """Return ``flips`` padded to one count for every outcome.

    Flips within the first ``_DENSE_WORDS`` words of a row become a dense row of
    masks per outcome. Otherwise every outcome gets the median number of flips,
    and the flips past it go to the overflow list.
    """
    count = np.diff(flips.start)
    outcome = np.repeat(np.arange(len(count)), count)
    width = int(flips.word.max(initial=-1)) + 1
    if width <= _DENSE_WORDS:
        dense = np.zeros((len(count), width), dtype=flips.mask.dtype)
        np.bitwise_xor.at(dense, (outcome, flips.word), flips.mask)
        return _PaddedFlips(
            np.zeros((len(count), 0), dtype=np.int64),
            dense,
            np.zeros(len(count) + 1, dtype=np.int64),
            flips.word[:0],
            flips.mask[:0],
            True,
        )
    # NOTE: the median, not a count that nearly every outcome fits: padding
    # lengthens every fault's loop and the tables, which cost more than the
    # overflow loop. On tsim-bench's distillation_15to1_T_d9 (rows of 232
    # words), padding to the 99% quantile (14 flips; the median is 4) sampled
    # at 0.73 times the rate of a plain loop over each outcome's flips, the
    # median at 1.16 times.
    pad = int(np.ceil(np.median(count)))
    rank = np.arange(len(flips.word)) - np.repeat(flips.start[:-1], count)
    padded = rank < pad
    word = np.zeros((len(count), pad), dtype=np.int64)
    mask = np.zeros((len(count), pad), dtype=flips.mask.dtype)
    word[outcome[padded], rank[padded]] = flips.word[padded]
    mask[outcome[padded], rank[padded]] = flips.mask[padded]
    over_start = np.zeros(len(count) + 1, dtype=np.int64)
    np.cumsum(np.maximum(count - pad, 0), out=over_start[1:])
    return _PaddedFlips(
        word, mask, over_start, flips.word[~padded], flips.mask[~padded], False
    )


@intrinsic
def _select_intrinsic(typingctx, condition, if_true, if_false):
    """Return ``if_true if condition else if_false``, as a conditional move.

    LLVM turns a select with a loaded operand into a branch on x86, which is
    often mispredicted when random draws decide it. Marked unpredictable, the
    select stays a conditional move.
    """
    if if_true != if_false or not isinstance(condition, types.Boolean):
        return None

    def codegen(context, builder, signature, args):
        value = builder.select(*args)
        value.set_metadata("unpredictable", builder.module.add_metadata([]))
        return value

    return if_true(condition, if_true, if_false), codegen


def _select(condition: bool, if_true: int, if_false: int) -> int:
    """Return ``if_true if condition else if_false``; kernels compile it to a conditional move."""
    return if_true if condition else if_false


lower_to(_select, _select_intrinsic)


@jit
def _sample_block(
    out,
    seed,
    group_start,
    group_channel,
    group_scale,
    outcome_start,
    alias_prob,
    alias_index,
    word,
    mask,
    over_start,
    over_word,
    over_mask,
    dense,
):
    """Clear the rows of ``out``, then XOR in every channel's faults.

    The channels of a group make one sequence of trials, channel major: with
    ``rows`` the number of rows rounded up to a power of two, trial ``t`` is the
    group's channel ``t // rows`` on row ``t % rows``, and trials past the last
    row are dropped. Geometric skips find the trials that fire, from logarithms
    that ``fill_log1m`` draws from the stream ``seed``. The block's fault ``i``
    picks its outcome from the alias tables with draw ``i`` of the stream
    ``seed ^ _OUTCOME_SALT`` and XORs the outcome's flips (``_PaddedFlips``)
    into its row.
    """
    num_rows = out.shape[0]
    out[:] = 0
    log_rows = 0
    while (1 << log_rows) < num_rows:
        log_rows += 1
    logs = np.empty(_DRAWS)
    drawn, used = 0, _DRAWS
    outcome_seed = seed ^ _OUTCOME_SALT
    faults = 0
    for g in range(len(group_scale)):
        scale = group_scale[g]
        first_channel = group_start[g]
        trials = float((group_start[g + 1] - first_channel) << log_rows)
        trial = -1.0
        while True:
            if used == _DRAWS:
                fill_log1m(logs, seed, drawn)
                drawn += _DRAWS
                used = 0
            trial += 1.0 + np.floor(logs[used] * scale)
            used += 1
            if trial >= trials:
                break
            t = int(trial)
            row = t & ((1 << log_rows) - 1)
            if row >= num_rows:
                continue
            c = group_channel[first_channel + (t >> log_rows)]
            first = outcome_start[c]
            _, z = splitmix64(outcome_seed + np.uint64(faults) * GOLDEN)
            faults += 1
            # NOTE: a signed conversion: an unsigned one takes a branch on x86.
            x = np.int64(z >> np.uint64(11)) * (
                2.0**-53 * (outcome_start[c + 1] - first)
            )
            slot = int(x)
            k = first + slot
            k = _select(x - slot < alias_prob[k], k, alias_index[k])
            if dense:
                for j in range(mask.shape[1]):
                    out[row, j] ^= mask[k, j]
            else:
                for j in range(mask.shape[1]):
                    out[row, word[k, j]] ^= mask[k, j]
                for j in range(over_start[k], over_start[k + 1]):
                    out[row, over_word[j]] ^= over_mask[j]


@kernel
def _sample_blocks(
    out,
    seeds,
    group_start,
    group_channel,
    group_scale,
    outcome_start,
    alias_prob,
    alias_index,
    word,
    mask,
    over_start,
    over_word,
    over_mask,
    dense,
):
    """Sample block ``b`` of ``_BLOCK_SHOTS`` rows from the seed ``seeds[b]``."""
    for b in numba.prange(len(seeds)):
        rows = out[b * _BLOCK_SHOTS : (b + 1) * _BLOCK_SHOTS]
        _sample_block(
            rows,
            seeds[b],
            group_start,
            group_channel,
            group_scale,
            outcome_start,
            alias_prob,
            alias_index,
            word,
            mask,
            over_start,
            over_word,
            over_mask,
            dense,
        )


@jit
def _screen_rows(rows, constant, screen, keep):
    """XOR ``constant`` into each row and flag in ``keep`` the rows without a ``screen`` bit.

    ``constant`` and ``screen`` cover every word of a row. Returns the number of
    rows kept.
    """
    num_rows, width = rows.shape
    kept = 0
    if width == 1:
        # NOTE: a loop over one word would keep LLVM from vectorizing.
        c, m = constant[0], screen[0]
        for s in range(num_rows):
            value = rows[s, 0] ^ c
            rows[s, 0] = value
            keep[s] = (value & m) == 0
            kept += keep[s]
        return kept
    for s in range(num_rows):
        hit = np.uint64(0)
        for w in range(width):
            rows[s, w] ^= constant[w]
            hit |= rows[s, w] & screen[w]
        keep[s] = hit == 0
        kept += keep[s]
    return kept


@kernel
def _sample_screened_blocks(
    out,
    seeds,
    group_start,
    group_channel,
    group_scale,
    outcome_start,
    alias_prob,
    alias_index,
    word,
    mask,
    over_start,
    over_word,
    over_mask,
    dense,
    constant,
    screen,
    keep,
    kept,
):
    """``_sample_blocks``, then each block's rows are screened by ``_screen_rows``."""
    for b in numba.prange(len(seeds)):
        rows = out[b * _BLOCK_SHOTS : (b + 1) * _BLOCK_SHOTS]
        _sample_block(
            rows,
            seeds[b],
            group_start,
            group_channel,
            group_scale,
            outcome_start,
            alias_prob,
            alias_index,
            word,
            mask,
            over_start,
            over_word,
            over_mask,
            dense,
        )
        kept[b] = _screen_rows(
            rows, constant, screen, keep[b * _BLOCK_SHOTS : (b + 1) * _BLOCK_SHOTS]
        )
