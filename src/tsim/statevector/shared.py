"""Trajectory-sharing executor for statevector components, on the CPU with numba.

A shot reaches a component's amplitudes only through its rotation signs, which
read parities of its f-bits (the component's *key*) and the outcomes of earlier
measurements. A postselected output prunes a shot through its f-part and its
outcomes. The noise sampler writes each shot's key and output f-parts into the
shot's words (``tsim.statevector.shots``), so this executor never sees f-bits.

Lanes. The shots of a chunk with equal keys and equal f-parts of the
postselected outputs share a lane: its amplitudes and its *lane symbols*, the key
bits, then those f-parts, then the branch bits of the lane's outcomes.
``lane_program`` rewrites the rotation signs, the pruning tests and the outputs'
branch parts over lane symbols.

Outcomes. At a measurement every live shot compares its own random number, drawn
from a counter-based stream by its index and the action, with its lane's chance
of outcome 1. A lane splits into one lane per outcome its shots drew. A shot's
outcomes so depend only on the seed, its index and its key: not on the other
shots, the chunk, the threads or whether lanes are shared at all.

Pruning. After the action that sets a postselected output's last branch bit (or
before the first action, for an output of f-bits only) the lanes in which it reads
1 die. Their shots leave ``alive`` and are not sampled further: they are
discarded, so their outputs are left unfinished.

Outputs. Each shot XORs the branch part of its outputs, from its last lane, and
its own fair coins: the dormant measurements that no sign and no postselected
output reads, drawn per shot.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple, cast

import numba
import numpy as np
from numba import types
from numba.extending import intrinsic

from tsim.statevector.program import (
    MEASURE,
    MEASURE_DIAG,
    MEASURE_DORMANT,
    ROTATE,
    ROTATE_DIAG,
    StatevectorComponent,
)
from tsim.utils.kernels import jit, kernel
from tsim.utils.linalg import find_basis
from tsim.utils.rng import GOLDEN, splitmix64

_TINY = 1e-30
_I_POWERS = (1, 1j, -1, -1j)
# NOTE: the largest uint64 a float64 below 2^64 converts to.
_MAX_THRESHOLD = np.uint64(0xFFFF_FFFF_FFFF_F800)


class LaneProgram(NamedTuple):
    """A component's tape over lane symbols, for one postselection mask.

    Lane symbols are ``lane_words`` uint64 words: the key's words, then the shot
    words that hold postselected outputs, masked to them (so they hold their
    f-parts), then the branch bits of the measurements that split lanes.

    Attributes:
        width: Number of qubits of a lane's amplitudes.
        kind: Kernel of each action, ``(A,)``.
        extent: Each action's active qubits: it touches the first
            ``2^extent`` amplitudes of a lane, ``(A,)``.
        x_mask: X part of each action's Pauli, ``(A,)``.
        z_mask: Z part of each action's Pauli, ``(A,)``.
        pivot: Qubit that each measurement frees, ``(A,)``.
        cos: Each rotation's ``cos θ``, ``(A,)``.
        key_start: First word of the component's key in the shot words.
        key_words: Number of words of the key.
        ps_word: The shot words that hold postselected outputs, ``(W,)``.
        ps_mask: The postselected outputs' bits in them, ``(W,)``.
        lane_words: Number of words of lane symbols.
        splits: Whether each action is a measurement that splits lanes, ``(A,)``.
        branch: Lane bit that each action sets, -1 for none, ``(A,)``.
        sign_row: Lane bits of each rotation's sign, ``(A, lane_words)``.
        sign_const: Constant of each rotation's sign, ``(A,)``.
        prune_first: Postselected outputs of f-bits only, ``(O,)``.
        pruned: Actions after which postselected outputs are tested, ``(A,)``.
        prune_outputs: The outputs tested after each action, ``(A, O)``.
        prune_row: Lane bits of each postselected output, ``(O, lane_words)``: its
            f-part bit, which holds its constant and reference bit, and its branches.
        out_words: The shot words that hold the component's outputs, ``(W,)``.
        output_word: Each output's word in ``out_words``, ``(O,)``.
        output_bit: Each output's bit in its word, ``(O,)``.
        branch_row: Lane bits of each output's branch part, ``(O, lane_words)``.
        ready: Action that sets each output's last branch bit, -1 for none, ``(O,)``.
        coin_pattern: Output bits that each fair coin flips in ``out_words``,
            ``(C, W)``.
        i_power: ``i^|x∧z|`` of each action's Pauli ``X^x Z^z``, ``(A,)``.
        factor: Each action's diagonal rotation factors ``cos θ ∓ i sin θ``,
            ``(A, 2)``.
        coupling: Each action's rotation coupling ``-i sin θ i^|x∧z|``, ``(A,)``.

    """

    width: int
    kind: np.ndarray
    extent: np.ndarray
    x_mask: np.ndarray
    z_mask: np.ndarray
    pivot: np.ndarray
    cos: np.ndarray
    key_start: int
    key_words: int
    ps_word: np.ndarray
    ps_mask: np.ndarray
    lane_words: int
    splits: np.ndarray
    branch: np.ndarray
    sign_row: np.ndarray
    sign_const: np.ndarray
    prune_first: np.ndarray
    pruned: np.ndarray
    prune_outputs: np.ndarray
    prune_row: np.ndarray
    out_words: np.ndarray
    output_word: np.ndarray
    output_bit: np.ndarray
    branch_row: np.ndarray
    ready: np.ndarray
    coin_pattern: np.ndarray
    i_power: np.ndarray
    factor: np.ndarray
    coupling: np.ndarray


class ExpectationProgram(NamedTuple):
    """Observable expectation tracking tables for one component's lane program.

    Attributes:
        obs_col: Expectation column of each observable output, ``(M,)``.
        obs_shot_word: Shot word of each observable output, ``(M,)``.
        obs_bit: Bit of each observable output in its shot word, ``(M,)``.
        obs_watch: Watched slot of each observable output (-2 for 0, -1 for
            ``±1``), ``(M,)``.
        watch_slot: Watched slot of each action, -1 if unwatched, ``(A,)``.
        num_watched: Number of watched measurement actions.

    """

    obs_col: np.ndarray
    obs_shot_word: np.ndarray
    obs_bit: np.ndarray
    obs_watch: np.ndarray
    watch_slot: np.ndarray
    num_watched: int


class KeyBasis(NamedTuple):
    """A component's key: parities of its f-bits that its rotation signs read.

    Attributes:
        rows: Key bit ``k`` is the parity of the component f-bits in ``rows[k]``,
            shape ``(K, num_f)``.
        sign_coords: Each action's sign f-part in key bits, ``(A, K)``: the sign
            reads the parity of the key bits it marks.

    """

    rows: np.ndarray
    sign_coords: np.ndarray


def pack_bits(bits: np.ndarray, num_words: int) -> np.ndarray:
    """Return booleans as uint64 words: bit i is bit i % 64 of word i // 64."""
    padded = np.zeros((*bits.shape[:-1], 64 * num_words), dtype=bool)
    padded[..., : bits.shape[-1]] = bits
    return np.packbits(padded, axis=-1, bitorder="little").view("<u8").astype(np.uint64)


def _pack_rows(bits: np.ndarray) -> list[int]:
    """Return each row of ``bits`` as a little-endian integer bitmask."""
    if bits.shape[1] == 0 or not bits.any():
        return [0] * len(bits)
    packed = np.packbits(bits, axis=1, bitorder="little")
    return [int.from_bytes(row.tobytes(), "little") for row in packed]


def key_basis(component: StatevectorComponent) -> KeyBasis:
    """Return a basis of the f-parts of the component's rotation signs."""
    tape = component.tape
    num_f = len(tape.f_selection)
    signs = tape.sign_row[:, :num_f]
    rotation = np.isin(tape.kind, (ROTATE_DIAG, ROTATE))
    signs = signs & rotation[:, None]
    nonzero = signs.any(axis=1)
    if not nonzero.any():
        return KeyBasis(np.zeros((0, num_f), bool), np.zeros((len(signs), 0), bool))
    rows, _ = find_basis(signs[nonzero].astype(np.uint8))
    rows = np.asarray(rows, dtype=bool)
    # NOTE: the basis rows come first, so each sign's coordinates are its transform.
    _, transform = find_basis(np.vstack([rows, signs]).astype(np.uint8))
    coords = np.asarray(transform, dtype=bool)[len(rows) :]
    return KeyBasis(rows, coords)


def lane_program(
    component: StatevectorComponent,
    key: KeyBasis,
    key_start: int,
    postselected: np.ndarray,
) -> LaneProgram:
    """Return the component's tape over lane symbols.

    Args:
        component: The compiled component.
        key: Its key basis.
        key_start: First word of the key in the shot words.
        postselected: Whether each output slot is postselected, ``(O,)``.

    """
    tape = component.tape
    num_actions = len(tape.kind)
    num_outputs = component.num_outputs
    kind, branch = tape.kind, tape.branch
    symbol_bits = component.num_symbols
    sign_bits, output_bits = tape.sign_row, tape.output_row
    postselected = np.asarray(postselected, dtype=bool)

    setter = np.full(symbol_bits, -1, dtype=np.int64)
    setter[branch[branch >= 0]] = np.flatnonzero(branch >= 0)
    ready = np.max(np.where(output_bits, setter[None, :], -1), axis=1, initial=-1)

    # NOTE: a dormant measurement splits lanes when a sign or a postselected output
    # reads its branch; otherwise it is a fair coin per shot.
    rotation = np.isin(kind, (ROTATE_DIAG, ROTATE))
    read = np.asarray(sign_bits[rotation].any(axis=0)) | np.asarray(
        output_bits[postselected].any(axis=0)
    )
    dormant = kind == MEASURE_DORMANT
    lane_dormant = dormant & read[branch]
    splits = np.isin(kind, (MEASURE_DIAG, MEASURE)) | lane_dormant
    coin = dormant & ~lane_dormant

    num_key = len(key.rows)
    key_words = -(-num_key // 64)
    output_index = np.asarray(component.output_indices, dtype=np.int64)
    ps_word, ps_index = np.unique(output_index[postselected] >> 6, return_inverse=True)
    ps_mask = np.zeros(len(ps_word), dtype=np.uint64)
    np.bitwise_or.at(
        ps_mask,
        ps_index,
        np.uint64(1) << (output_index[postselected] & 63).astype(np.uint64),
    )
    first_branch = 64 * (key_words + len(ps_word))
    lane_words = max(1, -(-(first_branch + int(splits.sum())) // 64))
    # NOTE: the lane bit of each symbol: f-bits have none, lane-splitting branches do.
    lane_bit = np.full(symbol_bits, -1, dtype=np.int64)
    lane_bit[branch[splits]] = first_branch + np.arange(int(splits.sum()))

    def branch_part(rows: np.ndarray) -> np.ndarray:
        """Lane bits of the lane-splitting branches in symbol rows."""
        out = np.zeros((len(rows), 64 * lane_words), dtype=bool)
        carried = lane_bit >= 0
        for i, row in enumerate(rows):
            out[i, lane_bit[row & carried]] = True
        return out

    signs = branch_part(sign_bits)
    signs[:, :num_key] = key.sign_coords
    signs[~rotation] = False
    prunes = branch_part(output_bits)
    slots = np.flatnonzero(postselected)
    prunes[slots, 64 * (key_words + ps_index) + (output_index[slots] & 63)] = True
    prunes[~postselected] = False

    prune_outputs = np.zeros((num_actions, num_outputs), dtype=bool)
    slots = np.flatnonzero(postselected & (ready >= 0))
    prune_outputs[ready[slots], slots] = True
    pruned = np.asarray(prune_outputs.any(axis=1))

    out_words, output_word = np.unique(output_index >> 6, return_inverse=True)
    local_bit = 64 * output_word + (output_index & 63)
    coin_symbols = branch[coin]
    coin_pattern = np.zeros((len(coin_symbols), 64 * len(out_words)), dtype=bool)
    for j, symbol in enumerate(coin_symbols):
        coin_pattern[j, local_bit[output_bits[:, symbol]]] = True

    quarter_turns = [
        int(x & z).bit_count() & 3
        for x, z in zip(tape.x_mask, tape.z_mask, strict=True)
    ]
    i_power = np.array([_I_POWERS[q] for q in quarter_turns], dtype=np.complex128)
    cos, sin = tape.cos, tape.sin
    coupling = -1j * sin * i_power
    # NOTE: _rotate_range mixes pairs with a real or an imaginary coupling alone.
    assert np.all((coupling.real == 0) | (coupling.imag == 0))
    lane_branch = np.where(splits, lane_bit[np.maximum(branch, 0)], -1)
    return LaneProgram(
        width=component.width,
        kind=tape.kind,
        extent=tape.extent,
        x_mask=tape.x_mask,
        z_mask=tape.z_mask,
        pivot=tape.pivot,
        cos=cos,
        key_start=key_start,
        key_words=key_words,
        ps_word=ps_word.astype(np.int64),
        ps_mask=ps_mask,
        lane_words=lane_words,
        splits=splits,
        branch=lane_branch.astype(np.int64),
        sign_row=pack_bits(signs, lane_words),
        sign_const=tape.sign_const.astype(np.int64),
        prune_first=postselected & (ready < 0),
        pruned=pruned,
        prune_outputs=prune_outputs,
        prune_row=pack_bits(prunes, lane_words),
        out_words=out_words.astype(np.int64),
        output_word=output_word.astype(np.int64),
        output_bit=output_index & 63,
        branch_row=pack_bits(branch_part(output_bits), lane_words),
        ready=ready.astype(np.int64),
        coin_pattern=pack_bits(coin_pattern, len(out_words)),
        i_power=i_power,
        factor=np.stack([cos - 1j * sin, cos + 1j * sin], axis=1),
        coupling=coupling,
    )


def expectation_program(
    component: StatevectorComponent,
    observables_from: int,
) -> ExpectationProgram | None:
    """Return observable expectation tables for ``component``, or ``None`` if it has no observables."""
    output_index = np.asarray(component.output_indices, dtype=np.int64)
    obs_slots = np.flatnonzero(output_index >= observables_from)
    if len(obs_slots) == 0:
        return None
    tape = component.tape
    kind = tape.kind
    num_actions = len(kind)
    num_symbols = tape.sign_row.shape[1]
    branch = tape.branch.astype(np.int64)
    sign_bits = tape.sign_row
    output_bits = tape.output_row
    rotation = (kind == ROTATE_DIAG) | (kind == ROTATE)
    dormant = kind == MEASURE_DORMANT
    setter = np.full(num_symbols, -1, dtype=np.int64)
    measurements = np.flatnonzero(branch >= 0)
    setter[branch[measurements]] = measurements

    det_slots = np.flatnonzero(output_index < observables_from)
    obs_col = (output_index[obs_slots] - observables_from).astype(np.int64)
    obs_shot_word = (output_index[obs_slots] >> 6).astype(np.int64)
    obs_bit = (output_index[obs_slots] & 63).astype(np.int64)
    obs_watch = np.full(len(obs_slots), -1, dtype=np.int64)
    watch_slot = np.full(num_actions, -1, dtype=np.int64)
    num_watched = 0

    read_by_rot = np.asarray(sign_bits[rotation].any(axis=0))
    pure_coins = branch[dormant]
    if len(pure_coins):
        pure_coins = pure_coins[~read_by_rot[pure_coins]]
    q_setter = setter.copy()
    q_setter[pure_coins] = -1
    q_cols = np.flatnonzero(q_setter >= 0)
    q_cols = q_cols[np.argsort(q_setter[q_cols])]
    q_actions = q_setter[q_cols]
    det_c = _pack_rows(output_bits[det_slots][:, pure_coins])
    det_q = _pack_rows(output_bits[det_slots][:, q_cols])
    pivots: dict[int, tuple[int, int]] = {}
    zero_q_union = 0
    for c_mask, q_mask in zip(det_c, det_q, strict=True):
        while c_mask:
            piv = (c_mask & -c_mask).bit_length() - 1
            if piv not in pivots:
                pivots[piv] = (c_mask, q_mask)
                break
            pc, pq = pivots[piv]
            c_mask ^= pc
            q_mask ^= pq
        else:
            zero_q_union |= q_mask
    max_det_ready_zero = (
        int(q_actions[zero_q_union.bit_length() - 1]) if zero_q_union else -1
    )
    obs_c = _pack_rows(output_bits[obs_slots][:, pure_coins])
    obs_q = _pack_rows(output_bits[obs_slots][:, q_cols])
    for k_idx, (c_mask, q_mask) in enumerate(zip(obs_c, obs_q, strict=True)):
        while c_mask:
            piv = (c_mask & -c_mask).bit_length() - 1
            if piv not in pivots:
                obs_watch[k_idx] = -2
                break
            pc, pq = pivots[piv]
            c_mask ^= pc
            q_mask ^= pq
        else:
            r = int(q_actions[q_mask.bit_length() - 1]) if q_mask else -1
            if r < 0 or r <= max_det_ready_zero:
                obs_watch[k_idx] = -1
            elif int(kind[r]) == MEASURE_DORMANT:
                obs_watch[k_idx] = -2
            else:
                if watch_slot[r] < 0:
                    watch_slot[r] = num_watched
                    num_watched += 1
                obs_watch[k_idx] = watch_slot[r]

    return ExpectationProgram(
        obs_col=obs_col,
        obs_shot_word=obs_shot_word,
        obs_bit=obs_bit,
        obs_watch=obs_watch,
        watch_slot=watch_slot,
        num_watched=num_watched,
    )


def max_lane_words(component: StatevectorComponent, key: KeyBasis) -> int:
    """Return the most words of lane symbols that ``lane_program`` gives a component.

    That is under any mask: the key's words, every word of its outputs, and a bit
    per measurement.
    """
    tape = component.tape
    output_words = np.unique(np.asarray(component.output_indices, dtype=np.int64) >> 6)
    measurements = int(
        np.isin(tape.kind, (MEASURE_DIAG, MEASURE, MEASURE_DORMANT)).sum()
    )
    bits = 64 * (-(-len(key.rows) // 64) + len(output_words)) + measurements
    return max(1, -(-bits // 64))


def lane_bytes(component: StatevectorComponent, key: KeyBasis) -> int:
    """Return the peak memory of one lane of ``run_lanes``.

    That is three rows of amplitudes (the old and the new array while lanes grow),
    two rows of lane symbols (its own, and its output pattern while it is
    pruned) and 64 bytes of per-lane scratch.
    """
    amplitudes = 3 * 2**component.width * np.dtype(np.complex128).itemsize
    return amplitudes + 2 * 8 * max_lane_words(component, key) + 64


def common_prefix(program: LaneProgram) -> tuple[int, np.ndarray]:
    """Return the leading actions that run alike on every lane, and the amplitudes after.

    They end at the first rotation whose sign reads a lane symbol or the first
    measurement that splits lanes; measurements that do not split change no
    amplitude.
    """
    amps = np.zeros((1, 1 << program.width), dtype=np.complex128)
    amps[0, 0] = 1
    for a, kind in enumerate(program.kind):
        if kind not in (ROTATE_DIAG, ROTATE):
            if program.splits[a]:
                return a, amps[0]
            continue
        if program.sign_row[a].any():
            return a, amps[0]
        span = 1 << int(program.extent[a])
        diagonal = kind == ROTATE_DIAG
        _rotate_range(
            amps,
            0,
            span if diagonal else span >> 1,
            span,
            np.array([program.sign_const[a]], dtype=np.int64),
            diagonal,
            np.int64(program.x_mask[a]),
            np.int64(program.z_mask[a]),
            program.cos[a],
            program.factor[a],
            program.coupling[a],
        )
    return len(program.kind), amps[0]


@intrinsic
def _ctpop(typingctx, value):
    def codegen(context, builder, signature, args):
        return builder.ctpop(args[0])

    return types.uint64(types.uint64), codegen


# NOTE: the cast only tells type checkers how the kernels call it.
_popcount = cast(Callable[[np.uint64], np.uint64], _ctpop)


@jit
def _parity(value):
    """Return the parity of the bits of a uint64."""
    return np.int64(_popcount(value) & np.uint64(1))


@jit
def _insert_zero(value, bit):
    """Return ``value`` with a 0 bit inserted at the position of the power of 2 ``bit``."""
    return (value & -bit) << 1 | (value & (bit - 1))


@jit
def _row_parity(symbols, row, mask):
    """Return the parity of ``symbols[row] & mask``."""
    acc = np.uint64(0)
    for w in range(len(mask)):
        acc ^= symbols[row, w] & mask[w]
    return _parity(acc)


@jit
def _copy_lane(amps, target, source, span):
    """Copy the first ``span`` amplitudes of lane ``source`` to lane ``target``."""
    for i in range(span):
        amps[target, i] = amps[source, i]


@jit
def _clear(amps, lanes, lo, hi):
    """Set amplitudes ``lo … hi-1`` of the first ``lanes`` lanes to 0."""
    for lane in range(lanes):
        for i in range(lo, hi):
            amps[lane, i] = 0


@jit
def _grown(array, rows, used):
    """Return ``array`` with ``rows`` rows, keeping the first ``used``."""
    out = np.zeros((rows, array.shape[1]), dtype=array.dtype)
    out[:used] = array[:used]
    return out


@jit
def _rotate_range(amps, lo, hi, span, flip, diagonal, x, z, cos, factor, coupling):
    """Rotate the units ``lo … hi-1`` of the lanes' first ``span`` amplitudes.

    A diagonal rotation's units are the amplitudes i, which it multiplies by
    ``factor[sign ^ parity(i & z)]``. The others' are the pairs of amplitudes i
    and ``j = i ^ x``, which they mix with ``cos`` and ``±coupling``. A lane's
    units follow the previous lane's.
    """
    if diagonal:
        for lane in range(lo // span, -(-hi // span)):
            for i in range(max(lo - lane * span, 0), min(hi - lane * span, span)):
                amps[lane, i] *= factor[flip[lane] ^ _parity(np.uint64(i & z))]
        return
    # NOTE: parity(j & z) is parity(i & z) ^ parity(x & z), and the coupling is
    # real or imaginary, so a pair takes one parity and real products.
    values = amps.view(np.float64)
    pairs = span >> 1
    low = x & -x
    imaginary = coupling.real == 0
    strength = coupling.imag if imaginary else coupling.real
    partner = -1.0 if _parity(np.uint64(x & z)) else 1.0
    for lane in range(lo // pairs, -(-hi // pairs)):
        row = values[lane]
        lane_strength = -strength if flip[lane] else strength
        for t in range(max(lo - lane * pairs, 0), min(hi - lane * pairs, pairs)):
            i = _insert_zero(t, low)
            j = i ^ x
            si = -lane_strength if _parity(np.uint64(i & z)) else lane_strength
            sj = partner * si
            pr, pi, qr, qi = row[2 * i], row[2 * i + 1], row[2 * j], row[2 * j + 1]
            if imaginary:
                row[2 * i], row[2 * i + 1] = cos * pr - sj * qi, cos * pi + sj * qr
                row[2 * j], row[2 * j + 1] = cos * qr - si * pi, cos * qi + si * pr
            else:
                row[2 * i], row[2 * i + 1] = cos * pr + sj * qr, cos * pi + sj * qi
                row[2 * j], row[2 * j + 1] = cos * qr + si * pr, cos * qi + si * pi


@jit
def _weights_range(amps, lo, hi, span, x, z, i_power, w0, w1):
    """Add the outcome weights of measuring ``X^x Z^z`` in lanes ``lo … hi-1``."""
    for lane in range(lo, hi):
        zero, one = w0[lane], w1[lane]
        for i in range(span):
            a = amps[lane, i]
            if x == 0:
                if _parity(np.uint64(i & z)):
                    one += a.real**2 + a.imag**2
                else:
                    zero += a.real**2 + a.imag**2
                continue
            b = i_power * amps[lane, i ^ x]
            if _parity(np.uint64((i ^ x) & z)):
                b = -b
            plus, minus = a + b, a - b
            zero += (plus.real**2 + plus.imag**2) / 4
            one += (minus.real**2 + minus.imag**2) / 4
        w0[lane], w1[lane] = zero, one


@jit
def _project_range(amps, lo, hi, span, x, z, pivot, i_power, outcome, weight):
    """Project lanes ``lo … hi-1`` onto their outcome and free the pivot.

    The pivot-1 half of the amplitudes becomes 0: the planner moved the measured
    Pauli onto the pivot, so the pivot ends in ``|0⟩``. The pivot is a bit of
    ``x`` when ``x`` is nonzero, else of ``z``: the loop pairs each pivot-0
    amplitude i with ``i ^ x``, which must then lie in the pivot-1 half.
    """
    bit = 1 << pivot
    for lane in range(lo, hi):
        if x == 0:
            scale = 1 / np.sqrt(max(weight[lane], _TINY))
        else:
            scale = 1 / np.sqrt(max(2 * weight[lane], _TINY))
        for t in range(span >> 1):
            i = _insert_zero(t, bit)
            if x == 0:
                j = i | bit
                keep = _parity(np.uint64(i & z)) == outcome[lane]
                amps[lane, i] = (amps[lane, i] if keep else amps[lane, j]) * scale
            else:
                j = i ^ x
                b = i_power * amps[lane, j]
                if _parity(np.uint64(j & z)):
                    b = -b
                if outcome[lane]:
                    b = -b
                amps[lane, i] = (amps[lane, i] + b) * scale
            amps[lane, j] = 0


@jit
def _chunks(work, units, parallel_work, threads):
    """Return how many chunks a loop over ``units`` runs in: 1 below ``parallel_work``."""
    return 1 if work < parallel_work else max(1, min(units, 4 * threads))


@jit
def _poison(amps, size, span):
    """Fill every amplitude the executor must not read with NaN (for tests)."""
    amps[:size, span:] = np.nan
    amps[size:] = np.nan


@jit
def _threshold(p1):
    """Return the uint64 below which a draw is outcome 1, for ``0 < p1 < 1``.

    A uniform 64-bit draw is below it with probability ``p1`` to within 2^-64.
    """
    scaled = p1 * 18446744073709551616.0
    return np.uint64(scaled) if scaled < 1.8446744073709550e19 else _MAX_THRESHOLD


@jit
def _cut(w0, w1):
    """Return ``(certain, threshold)`` for a measurement of outcome weights w0, w1.

    ``certain`` is the outcome if it is certain, else -1, and then a uniform 64-bit
    draw below ``threshold`` is outcome 1. The threshold comes from the rarer
    outcome's chance, so that a rare 0 keeps its chance as a rare 1 does: when
    ``w0`` is the smaller, the draws from ``2^64 - _threshold(p0)`` up are 0.
    """
    total = w0 + w1
    if not total > _TINY:
        return 0, np.uint64(0)
    if w1 <= w0:
        rare = _threshold(w1 / total) if w1 > 0.0 else np.uint64(0)
        return (0 if rare == 0 else -1), rare
    rare = _threshold(w0 / total) if w0 > 0.0 else np.uint64(0)
    return (1 if rare == 0 else -1), np.uint64(0) - rare


@jit
def _draw(seed, shot, slots, slot):
    """Return shot ``shot``'s random number in draw slot ``slot`` of the stream ``seed``."""
    index = np.uint64(shot) * np.uint64(slots) + np.uint64(slot)
    _, value = splitmix64(seed + index * GOLDEN)
    return value


# NOTE: _lane_key runs once per shot and takes only the LaneProgram fields it
# reads. Called from a kernel loaded from numba's disk cache it is not inlined,
# and passing the whole LaneProgram (~200 machine words) by value made
# trajectory sharing 5-8x slower on x86.
@jit
def _lane_key(words, shot, key_start, key_words, ps_word, ps_mask, out):
    """Write a shot's first lane symbols, its key and postselected f-parts, to ``out``."""
    for w in range(key_words):
        out[w] = words[shot, key_start + w]
    for j in range(len(ps_word)):
        out[key_words + j] = words[shot, ps_word[j]] & ps_mask[j]
    for w in range(key_words + len(ps_word), len(out)):
        out[w] = 0


@jit
def _hash(row):
    value = np.uint64(0x9E3779B97F4A7C15)
    for w in range(len(row)):
        value = (value ^ row[w]) * np.uint64(0xBF58476D1CE4E5B9)
        value ^= value >> np.uint64(31)
    return value


@jit
def _group(words, live, n, program, share):
    """Return the first lanes of the live shots: ``(symbols, row of each shot, lanes)``.

    With ``share``, shots with equal first lane symbols (``_lane_key``) share a
    lane, found in an open-addressing hash table; otherwise each has its own.
    """
    key_start, key_words = program.key_start, program.key_words
    ps_word, ps_mask = program.ps_word, program.ps_mask
    symbols = np.zeros((max(16, n), program.lane_words), dtype=np.uint64)
    row = np.empty(n, dtype=np.int64)
    if not share:
        for i in range(n):
            _lane_key(
                words, live[i], key_start, key_words, ps_word, ps_mask, symbols[i]
            )
            row[i] = i
        return symbols, row, n
    size = 16
    while size < 2 * n:
        size <<= 1
    table = np.full(size, -1, dtype=np.int64)
    candidate = np.zeros(program.lane_words, dtype=np.uint64)
    count = 0
    for i in range(n):
        _lane_key(words, live[i], key_start, key_words, ps_word, ps_mask, candidate)
        slot = _hash(candidate) & np.uint64(size - 1)
        while True:
            lane = table[slot]
            if lane < 0:
                table[slot] = count
                symbols[count] = candidate
                lane = count
                count += 1
                break
            same = True
            for w in range(program.lane_words):
                same &= symbols[lane, w] == candidate[w]
            if same:
                break
            slot = (slot + np.uint64(1)) & np.uint64(size - 1)
        row[i] = lane
    return symbols, row, count


@jit
def _lane_pattern(symbols, r, branch_row, output_word, output_bit, num_words):
    """Return the branch parts of the outputs of lane ``r``, on the output words."""
    pattern = np.zeros(num_words, dtype=np.uint64)
    for o in range(len(output_bit)):
        if _row_parity(symbols, r, branch_row[o]):
            pattern[output_word[o]] ^= np.uint64(1) << np.uint64(output_bit[o])
    return pattern


@jit
def _prune(
    amps,
    symbols,
    size,
    span,
    live,
    row,
    n,
    code_row,
    alive,
    prune_row,
    tests,
    watched_ev=None,
):
    """Drop the lanes in which a tested output reads 1, and their shots.

    Those shots leave ``live`` and ``alive``. The other lanes move down in
    order, and ``code_row`` maps codes to their new rows. Returns
    ``(size, n, pruned lanes)``.
    """
    dies = np.zeros(size, dtype=np.bool_)
    pruned = 0
    for r in range(size):
        for o in range(len(tests)):
            if tests[o] and _row_parity(symbols, r, prune_row[o]):
                dies[r] = True
                pruned += 1
                break
    if pruned == 0:
        return size, n, 0
    m = 0
    for i in range(n):
        shot, r = live[i], code_row[row[i]]
        if dies[r]:
            alive[shot] = False
            continue
        live[m], row[m] = shot, row[i]
        m += 1
    new_row = np.empty(size, dtype=np.int64)
    kept = 0
    for r in range(size):
        if dies[r]:
            new_row[r] = -1
            continue
        if kept != r:
            _copy_lane(amps, kept, r, span)
            symbols[kept] = symbols[r]
            if watched_ev is not None:
                for w in range(watched_ev.shape[1]):
                    watched_ev[kept, w] = watched_ev[r, w]
        new_row[r] = kept
        kept += 1
    for code in range(len(code_row)):
        if code_row[code] >= 0:
            code_row[code] = new_row[code_row[code]]
    return kept, m, pruned


@kernel
def _run_lanes(
    words,
    alive,
    first_shot,
    seed,
    share,
    program,
    poison,
    parallel_work,
    threads,
    exp_program,
    ev,
):
    shots = words.shape[0]
    num_actions = len(program.kind)
    out_words = program.out_words
    num_coins = program.coin_pattern.shape[0]
    # NOTE: a shot's draw slots are one per action, then its coins, 64 per slot.
    slots = num_actions + (num_coins + 63) // 64

    live = np.empty(shots, dtype=np.int64)
    n = 0
    for s in range(shots):
        if alive[s]:
            live[n] = s
            n += 1
    if n == 0:
        return 0.0, 0, 0, 0, 0
    symbols, row, size = _group(words, live, n, program, share)
    if exp_program is not None:
        num_watched = exp_program.num_watched
        watched_ev = np.zeros((n if num_watched else 1, num_watched), dtype=np.float64)
    else:
        num_watched = 0
        watched_ev = None
    groups, peak = size, size
    amps = np.zeros((max(1, size), 1 << program.width), dtype=np.complex128)
    for r in range(size):
        amps[r, 0] = 1
    # NOTE: each live shot holds a code, and ``code_row`` maps codes to rows: a
    # split rewrites the map in a step per lane, and a pruning in a step per code.
    code_row = np.arange(max(size, 1), dtype=np.int64)
    dead = 0
    region = 0
    deviation = 0.0
    if size and program.prune_first.any():
        size, n, dead = _prune(
            amps,
            symbols,
            size,
            1,
            live,
            row,
            n,
            code_row,
            alive,
            program.prune_row,
            program.prune_first,
            watched_ev,
        )

    for a in range(num_actions):
        if size == 0:
            break
        if poison:
            _poison(amps, size, 1 << region)
        shift = program.extent[a]
        span = 1 << shift
        if shift > region:
            _clear(amps, size, 1 << region, span)
        region = shift
        kind = program.kind[a]
        x, z = np.int64(program.x_mask[a]), np.int64(program.z_mask[a])
        if kind in (ROTATE_DIAG, ROTATE):
            flip = np.empty(size, dtype=np.int64)
            for r in range(size):
                flip[r] = _row_parity(symbols, r, program.sign_row[a]) ^ (
                    program.sign_const[a]
                )
            diagonal = kind == ROTATE_DIAG
            cos, factor, coupling = (
                program.cos[a],
                program.factor[a],
                program.coupling[a],
            )
            units = size * span if diagonal else size * (span >> 1)
            chunks = _chunks(size * span, units, parallel_work, threads)
            if chunks == 1:
                _rotate_range(
                    amps, 0, units, span, flip, diagonal, x, z, cos, factor, coupling
                )
            else:
                for c in numba.prange(chunks):
                    lo, hi = units * c // chunks, units * (c + 1) // chunks
                    _rotate_range(
                        amps, lo, hi, span, flip, diagonal, x, z, cos, factor, coupling
                    )
            continue
        if not program.splits[a]:
            continue
        dormant = kind == MEASURE_DORMANT
        half = 0.5 if dormant else 0.0
        w0 = np.full(size, half)
        w1 = np.full(size, half)
        i_power = program.i_power[a]
        if not dormant:
            chunks = _chunks(size * span, size, parallel_work, threads)
            if chunks == 1:
                _weights_range(amps, 0, size, span, x, z, i_power, w0, w1)
            else:
                for c in numba.prange(chunks):
                    lo, hi = size * c // chunks, size * (c + 1) // chunks
                    _weights_range(amps, lo, hi, span, x, z, i_power, w0, w1)
        if exp_program is not None:
            watch = exp_program.watch_slot[a] if num_watched else -1
            lane_ev = np.empty(size if watch >= 0 else 0, dtype=np.float64)
            if watch >= 0:
                for r in range(size):
                    total = w0[r] + w1[r]
                    lane_ev[r] = (w0[r] - w1[r]) / total if total > _TINY else 0.0
        else:
            watch = -1
            lane_ev = None
        # NOTE: each lane's outcome if certain (0 or 1), else -1 and its threshold.
        certain = np.empty(size, dtype=np.int64)
        threshold = np.zeros(size, dtype=np.uint64)
        any_random = False
        for r in range(size):
            total = w0[r] + w1[r]
            if not dormant:
                d = abs(total - 1)
                # NOTE: written so that a NaN deviation sticks.
                if d > deviation or d != d:
                    deviation = d
            certain[r], threshold[r] = _cut(w0[r], w1[r])
            if certain[r] < 0:
                any_random = True
        outcome = np.empty(2 * size, dtype=np.bool_)
        new = size
        if any_random:
            seen = np.zeros(2 * size, dtype=np.bool_)
            for i in range(n):
                shot, r = live[i], code_row[row[i]]
                c = certain[r]
                if c < 0:
                    u = _draw(seed, first_shot + shot, slots, a)
                    c = np.int64(u < threshold[r])
                row[i] = 2 * r + c
                seen[2 * r + c] = True
            for r in range(size):
                if seen[2 * r] and seen[2 * r + 1]:
                    new += 1
            if new > amps.shape[0]:
                # NOTE: a lane holds a live shot, so there are at most ``n``.
                amps = _grown(amps, min(max(new, 2 * amps.shape[0]), n), size)
            code_row = np.empty(2 * size, dtype=np.int64)
            weight = np.empty(new)
            child = size
            for r in range(size):
                code_row[2 * r] = code_row[2 * r + 1] = r
                if seen[2 * r] and seen[2 * r + 1]:
                    _copy_lane(amps, child, r, span)
                    symbols[child] = symbols[r]
                    if watched_ev is not None:
                        for w in range(num_watched):
                            watched_ev[child, w] = watched_ev[r, w]
                    code_row[2 * r + 1] = child
                    outcome[child], weight[child] = True, w1[r]
                    if watched_ev is not None and lane_ev is not None and watch >= 0:
                        watched_ev[child, watch] = -lane_ev[r]
                    child += 1
                one = seen[2 * r + 1] and not seen[2 * r]
                outcome[r], weight[r] = one, w1[r] if one else w0[r]
                if watched_ev is not None and lane_ev is not None and watch >= 0:
                    watched_ev[r, watch] = -lane_ev[r] if one else lane_ev[r]
        else:
            weight = np.empty(size)
            for r in range(size):
                outcome[r] = certain[r] == 1
                weight[r] = w1[r] if outcome[r] else w0[r]
                if watched_ev is not None and lane_ev is not None and watch >= 0:
                    watched_ev[r, watch] = -lane_ev[r] if outcome[r] else lane_ev[r]
        size = new
        peak = max(peak, size)
        if not dormant:
            pivot = program.pivot[a]
            chunks = _chunks(size * span, size, parallel_work, threads)
            if chunks == 1:
                _project_range(
                    amps, 0, size, span, x, z, pivot, i_power, outcome, weight
                )
            else:
                for c in numba.prange(chunks):
                    lo, hi = size * c // chunks, size * (c + 1) // chunks
                    _project_range(
                        amps, lo, hi, span, x, z, pivot, i_power, outcome, weight
                    )
        bit = program.branch[a]
        if bit >= 0:
            for r in range(size):
                if outcome[r]:
                    symbols[r, bit >> 6] |= np.uint64(1) << np.uint64(bit & 63)
        if program.pruned[a]:
            size, n, pruned = _prune(
                amps,
                symbols,
                size,
                1 << region,
                live,
                row,
                n,
                code_row,
                alive,
                program.prune_row,
                program.prune_outputs[a],
                watched_ev,
            )
            dead += pruned

    pattern = np.zeros((size, len(out_words)), dtype=np.uint64)
    for r in range(size):
        pattern[r] = _lane_pattern(
            symbols,
            r,
            program.branch_row,
            program.output_word,
            program.output_bit,
            len(out_words),
        )
    # NOTE: inline rather than a call: this loop runs once per live shot, and a
    # call costs about 1.7x on one thread when lanes are shared.
    for i in range(n):
        shot, e = live[i], code_row[row[i]]
        for w in range(len(out_words)):
            words[shot, out_words[w]] ^= pattern[e, w]
        coins = np.uint64(0)
        for j in range(num_coins):
            if j % 64 == 0:
                coins = _draw(seed, first_shot + shot, slots, num_actions + j // 64)
            if (coins >> np.uint64(j % 64)) & np.uint64(1):
                for w in range(len(out_words)):
                    words[shot, out_words[w]] ^= program.coin_pattern[j, w]
        if exp_program is not None and ev is not None and watched_ev is not None:
            for k in range(len(exp_program.obs_col)):
                col = exp_program.obs_col[k]
                mode = exp_program.obs_watch[k]
                if mode == -2:
                    ev[shot, col] = 0.0
                else:
                    bit = (
                        words[shot, exp_program.obs_shot_word[k]]
                        >> np.uint64(exp_program.obs_bit[k])
                    ) & np.uint64(1)
                    sign = -1.0 if bit else 1.0
                    ev[shot, col] = sign if mode < 0 else sign * watched_ev[e, mode]
    return deviation, groups, peak, size, dead


def run_lanes(
    work: int,
    words: np.ndarray,
    alive: np.ndarray,
    first_shot: int,
    seed: np.uint64,
    share: bool,
    program: LaneProgram,
    poison: bool,
    parallel_work: int,
    threads: int,
    exp_program: ExpectationProgram | None = None,
    ev: np.ndarray | None = None,
) -> tuple[float, int, int, int, int]:
    """Run one component on the alive shots of a chunk and add its outputs.

    ``words`` holds the chunk's shot words (row ``s`` is shot ``first_shot + s``)
    and ``program`` is the component's ``LaneProgram``. The shots' output bits get
    the component's branch parts and coins. When both ``exp_program`` and ``ev``
    (shape ``(len(words), num_observables)``) are given, each live shot's
    observable expectation columns are written in ``float64``; otherwise the
    default specialization runs with zero expectation-tracking overhead. A pruned
    shot leaves ``alive``, so later components skip it, and its outputs are left
    unfinished. The amplitude loops run in up to ``4 * threads`` parallel chunks
    once their work reaches ``parallel_work``.

    Returns:
        ``(deviation, groups, peak, size, dead)``: the largest normalization
        deviation, the first lanes, the most lanes at once, the live lanes at
        the end and the pruned ones.

    """
    if exp_program is None or ev is None:
        exp_program = None
        ev = None
    return _run_lanes(
        work,
        words,
        alive,
        first_shot,
        seed,
        share,
        program,
        poison,
        parallel_work,
        threads,
        exp_program,
        ev,
    )


# NOTE: tests set this to fill every amplitude the executor must not read with NaN.
_POISON = False
