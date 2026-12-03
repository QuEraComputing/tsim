"""Trajectory-sharing executor for statevector components, on the CPU with numba.

A shot reaches a component's amplitudes only through its rotation signs, which
read parities of its f-bits (the component's *key*), the outcomes of its active
measurements and its *coins*: the outcomes of its dormant measurements, fair
coins that change no amplitude. A postselected output prunes a shot through its
f-part, its outcomes and its coins. The noise sampler writes each shot's key and
output f-parts into the shot's words (``tsim.statevector.shots``), so this
executor never sees f-bits.

Lanes. The shots of a chunk share a *lane*, its amplitudes and its *lane bits*,
until a sign tells them apart. A sign's per-shot part, the key bits and coins it
reads, is written over a basis of such parts built in tape order
(``SharingProgram``), so each basis vector, a *coordinate*, is new at one
rotation: just before it, each lane's shots whose coordinate is 1 move to a child
lane, or the lane flips in place if they all do. A lane's bits are its
coordinates, then the outcomes of its active measurements. A chunk starts as one
lane, or without sharing as one lane per shot, which then never splits.

A coordinate that reads coins is *dense*: it needs every shot's coins, in a pass
over the chunk's shots. The basis reduces coins first, so a coordinate reads a
coin only if it adds one, and there are at most as many dense coordinates as
coins that signs read. The next dense coordinates join a pass early while the
lanes that they add cost less than a pass of their own: no sign reads them
before their rotation, so the samples stay the same. The others are *sparse*:
they read key bits alone. Under sparse noise few shots have a key bit of 1, and
each chunk lists them per key bit (its *buckets*), so a sparse coordinate visits
only them. When a sample of the chunk's shots shows that the buckets of the key
would cost more than a lane per key from the start (many key bits of 1, narrow
lanes), the chunk instead starts with the shots grouped by key, and a lane holds
its key, from which it reads each sparse coordinate.

Draws. At an active measurement every live shot of a lane whose outcome is
random compares its own random number, drawn from a counter-based stream by its
index and the action, with its lane's chance of outcome 1, and a lane splits
into one lane per outcome its shots drew. A coin that a sign or a postselected
output reads (a *lone* coin) is drawn by its action as a measurement of chance
1/2; the others are packed, 64 to a draw after the actions'. A shot's samples so
depend only on the seed, its index and its key: not on the other shots, the
chunk, the threads or whether lanes are shared at all.

Pruning. After the action that sets a postselected output's last outcome, or
before the first action for an output of f-bits and coins only, each shot tests
it: the output's bit in the shot's words (its f-part and constant) XOR its lane's
part and its coins. A pruned shot leaves ``alive`` and is not sampled further: it
is discarded, so its outputs are left unfinished. A test of outputs that read no
coins visits only the shots in their buckets, whose f-part is 1, unless a lane's
part with the constants is 1: then the lane dies, but for those of its bucket
shots that the f-part saves, which move to a copy of it.

Outputs. Each surviving shot XORs the branch parts of its lane's outputs and the
flips of its coins into the words they change.

``LaneProgram`` is the per-shot form of the same tape that the GPU tapes run
(``tsim.statevector.gpu.tape``): a shot's lane bits there are its key, the
f-parts of its postselected outputs and its outcomes, and it draws as above.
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
    Tape,
)
from tsim.utils.kernels import jit, kernel
from tsim.utils.linalg import find_basis
from tsim.utils.rng import GOLDEN, splitmix64

_TINY = 1e-30
_I_POWERS = (1, 1j, -1, -1j)
# NOTE: the largest uint64 a float64 below 2^64 converts to.
_MAX_THRESHOLD = np.uint64(0xFFFF_FFFF_FFFF_F800)
# NOTE: a lone coin is 1 when its draw is below 2^63: ``_cut(0.5, 0.5)``.
_HALF = np.uint64(1 << 63)
# NOTE: a pass over a chunk's shots costs about as much per shot as this many
# amplitude updates; dense coordinates join one pass while that saves work.
_PASS_COST = 8
# NOTE: the most dense coordinates in one pass: a lane's codes per pattern.
_MAX_DEPTH = 12
# NOTE: a bucket entry or visit, or a shot of grouping by key, costs about this
# many amplitude updates of a lane (``run_lanes``'s ``bucket_cost``).
_BUCKET_COST = 8
# NOTE: every this many live shots estimate the cost of the key's buckets.
_SAMPLE_STRIDE = 16


class LaneProgram(NamedTuple):
    """A component's tape for one shot alone, for one postselection mask.

    The GPU tapes run it (``tsim.statevector.gpu.tape``). A shot's lane symbols
    are ``lane_words`` uint64 words: the key's words, then the shot words that
    hold postselected outputs, masked to them (so they hold their f-parts), then
    the branch bits of the measurements that split lanes: the active ones and
    the lone coins of ``SharingProgram``.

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


def _rotation_factors(tape: Tape) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return each action's ``i_power``, ``factor`` and ``coupling`` (``LaneProgram``)."""
    quarter_turns = [
        int(x & z).bit_count() & 3
        for x, z in zip(tape.x_mask, tape.z_mask, strict=True)
    ]
    i_power = np.array([_I_POWERS[q] for q in quarter_turns], dtype=np.complex128)
    cos, sin = tape.cos, tape.sin
    coupling = -1j * sin * i_power
    # NOTE: _rotate_range mixes pairs with a real or an imaginary coupling alone.
    assert np.all((coupling.real == 0) | (coupling.imag == 0))
    return i_power, np.stack([cos - 1j * sin, cos + 1j * sin], axis=1), coupling


def lane_program(
    component: StatevectorComponent,
    key: KeyBasis,
    key_start: int,
    postselected: np.ndarray,
) -> LaneProgram:
    """Return the component's tape for one shot alone.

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

    out_words, output_word = np.unique(output_index >> 6, return_inverse=True)
    local_bit = 64 * output_word + (output_index & 63)
    coin_symbols = branch[coin]
    coin_pattern = np.zeros((len(coin_symbols), 64 * len(out_words)), dtype=bool)
    for j, symbol in enumerate(coin_symbols):
        coin_pattern[j, local_bit[output_bits[:, symbol]]] = True

    i_power, factor, coupling = _rotation_factors(tape)
    lane_branch = np.where(splits, lane_bit[np.maximum(branch, 0)], -1)
    return LaneProgram(
        width=component.width,
        kind=tape.kind,
        extent=tape.extent,
        x_mask=tape.x_mask,
        z_mask=tape.z_mask,
        pivot=tape.pivot,
        cos=tape.cos,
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
        pruned=np.asarray(prune_outputs.any(axis=1)),
        prune_outputs=prune_outputs,
        prune_row=pack_bits(prunes, lane_words),
        out_words=out_words.astype(np.int64),
        output_word=output_word.astype(np.int64),
        output_bit=output_index & 63,
        branch_row=pack_bits(branch_part(output_bits), lane_words),
        ready=ready.astype(np.int64),
        coin_pattern=pack_bits(coin_pattern, len(out_words)),
        i_power=i_power,
        factor=factor,
        coupling=coupling,
    )


def common_prefix(program: LaneProgram) -> tuple[int, np.ndarray]:
    """Return the leading actions that run alike for every shot, and the amplitudes after.

    They end at the first rotation whose sign reads a lane symbol or the first
    measurement that splits lanes; measurements that do not split change no
    amplitude. (``run_lanes`` runs them once per chunk, on its first lane.)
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


class SharingProgram(NamedTuple):
    """A component's tape for ``run_lanes``, for one postselection mask.

    A lane's bits are the coordinates, then the outcome of each active
    measurement, in ``lane_words`` words. A shot's coins are ``coin_words``
    words: the packed coins in the first ``packed_words``, then a bit per lone
    coin. Buckets list a chunk's shots per key bit and per postselected output
    whose bit is 1, with the output's constant XOR-ed out.

    Attributes:
        width: Number of qubits of a lane's amplitudes.
        kind: Kernel of each action, ``(A,)``.
        extent: Each action's active qubits: it touches the first
            ``2^extent`` amplitudes of a lane, ``(A,)``.
        x_mask: X part of each action's Pauli, ``(A,)``.
        z_mask: Z part of each action's Pauli, ``(A,)``.
        pivot: Qubit that each active measurement frees, ``(A,)``.
        cos: Each rotation's ``cos θ``, ``(A,)``.
        i_power: ``i^|x∧z|`` of each action's Pauli ``X^x Z^z``, ``(A,)``.
        factor: Each action's diagonal rotation factors ``cos θ ∓ i sin θ``,
            ``(A, 2)``.
        coupling: Each action's rotation coupling ``-i sin θ i^|x∧z|``, ``(A,)``.
        sign_row: Lane bits of each rotation's sign, ``(A, lane_words)``.
        sign_const: Constant of each rotation's sign, ``(A,)``.
        branch: Lane bit that each active measurement sets, -1 for the other
            actions, ``(A,)``.
        lane_words: Number of words of lane bits.
        key_start: First word of the component's key in the shot words.
        key_words: Number of words of the key.
        slots: Draw slots of a shot: one per action, then one per packed word.
        packed_words: Number of words of packed coins.
        lone_slot: Draw slot of each lone coin: its action, ``(R,)``.
        coin_words: Number of words of a shot's coins.
        intro: The coordinates new at action ``a`` are ``intro[a]`` to
            ``intro[a+1] - 1``, ``(A+1,)``.
        coord_action: The action at which each coordinate is new, ``(J,)``.
        reach: Amplitudes that the actions before each action touch in a
            lane, summed, ``(A+1,)``: the work of a lane over a stretch.
        dense: Whether each coordinate reads coins, ``(J,)``.
        coord_coin: Coins of each coordinate, ``(J, coin_words)``.
        coord_key: Key bits of each coordinate, ``(J, max(1, key_words))``.
        has_key: Whether each coordinate reads key bits, ``(J,)``.
        coord_col_start: Start of each sparse coordinate's key bits in
            ``coord_col``, ``(J+1,)``.
        coord_col: The key bits (buckets) of the sparse coordinates.
        tests: Start in ``tested`` of the outputs tested before the first action
            (entry 0) and after each action ``a`` (entry ``a + 1``), ``(A+2,)``.
        tested: The postselected outputs, by when they are tested.
        dense_test: Whether the outputs tested at each point read coins,
            ``(A+1,)``.
        out_words: The shot words that hold the component's outputs, ``(W,)``.
        output_word: Each output's word in ``out_words``, ``(O,)``.
        output_bit: Each output's bit in its word, ``(O,)``.
        branch_row: Lane bits of each output's branch part, ``(O, lane_words)``.
        output_col: Bucket of each postselected output, -1 for the others,
            ``(O,)``.
        num_buckets: Number of buckets: the key bits, then the postselected
            outputs.
        scan_word: The shot words that hold bucket bits, ``(S,)``.
        scan_mask: The bucket bits of each of them, ``(S,)``.
        scan_col: The bucket of each of their bits, -1 for none, ``(S, 64)``.
        coin_byte: The bytes of coins that flip outputs, ``(E,)``.
        coin_lo: The first output word that each of them flips, ``(E,)``.
        coin_span: The output words from there that it may flip, ``(E,)``.
        coin_offset: Start of each one's flips in ``coin_table``, ``(E,)``.
        coin_table: Flips of the output words: byte ``coin_byte[e]`` of value
            ``v`` flips word ``coin_lo[e] + k`` by entry
            ``coin_offset[e] + v * coin_span[e] + k``.

    """

    width: int
    kind: np.ndarray
    extent: np.ndarray
    x_mask: np.ndarray
    z_mask: np.ndarray
    pivot: np.ndarray
    cos: np.ndarray
    i_power: np.ndarray
    factor: np.ndarray
    coupling: np.ndarray
    sign_row: np.ndarray
    sign_const: np.ndarray
    branch: np.ndarray
    lane_words: int
    key_start: int
    key_words: int
    slots: int
    packed_words: int
    lone_slot: np.ndarray
    coin_words: int
    intro: np.ndarray
    coord_action: np.ndarray
    reach: np.ndarray
    dense: np.ndarray
    coord_coin: np.ndarray
    coord_key: np.ndarray
    has_key: np.ndarray
    coord_col_start: np.ndarray
    coord_col: np.ndarray
    tests: np.ndarray
    tested: np.ndarray
    dense_test: np.ndarray
    out_words: np.ndarray
    output_word: np.ndarray
    output_bit: np.ndarray
    branch_row: np.ndarray
    output_col: np.ndarray
    num_buckets: int
    scan_word: np.ndarray
    scan_mask: np.ndarray
    scan_col: np.ndarray
    coin_byte: np.ndarray
    coin_lo: np.ndarray
    coin_span: np.ndarray
    coin_offset: np.ndarray
    coin_table: np.ndarray


def _int_rows(values: list[int], width: int) -> np.ndarray:
    """Return a boolean matrix whose row ``i`` holds the bits of ``values[i]``."""
    num_bytes = max(1, -(-width // 8))
    data = b"".join(value.to_bytes(num_bytes, "little") for value in values)
    rows = np.frombuffer(data, dtype=np.uint8).reshape(len(values), num_bytes)
    return np.unpackbits(rows, axis=1, count=width, bitorder="little").astype(bool)


def _coordinate_basis(
    coins: np.ndarray, keys: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return a basis of the rows' span in row order, coins first.

    Row ``a`` reads the coins ``coins[a]`` and the key bits ``keys[a]``. A row is
    reduced on its lowest column, coins first, until that column is new, when the
    reduced row joins the basis, or nothing is left. So a basis vector reads a
    coin only if it adds one.

    Returns:
        ``(coins, keys, transform, intro)``: each basis vector's coins and key
        bits, the basis vectors whose XOR each row is, and the row that adds each
        basis vector.

    """
    num_rows, num_coins = coins.shape
    packed = np.packbits(np.hstack([coins, keys]), axis=1, bitorder="little")
    pivots: dict[int, int] = {}
    vectors: list[int] = []
    intro: list[int] = []
    expansions = [0] * num_rows
    for a in np.flatnonzero(packed.any(axis=1)):
        v = int.from_bytes(packed[a].tobytes(), "little")
        expansion = 0
        while v:
            low = (v & -v).bit_length() - 1
            j = pivots.get(low)
            if j is None:
                j = pivots[low] = len(vectors)
                vectors.append(v)
                intro.append(int(a))
                expansion ^= 1 << j
                break
            v ^= vectors[j]
            expansion ^= 1 << j
        expansions[a] = expansion
    basis = _int_rows(vectors, num_coins + keys.shape[1])
    transform = _int_rows(expansions, len(vectors))
    return (
        basis[:, :num_coins],
        basis[:, num_coins:],
        transform,
        np.array(intro, dtype=np.int64),
    )


def _coin_table(flips: np.ndarray) -> tuple[np.ndarray, ...]:
    """Return the flips of each byte of coins, for the bytes that flip outputs.

    ``flips[c]`` holds the output words that coin ``c`` flips. Returns
    ``SharingProgram``'s ``(coin_byte, coin_lo, coin_span, coin_offset,
    coin_table)``.
    """
    num_words = flips.shape[1]
    by_byte = flips.reshape(len(flips) // 8, 8, num_words)
    found, lo, span, offset, tables = [], [], [], [], []
    start = 0
    for b, rows in enumerate(by_byte):
        words = np.flatnonzero(rows.any(axis=0))
        if len(words) == 0:
            continue
        first, last = int(words[0]), int(words[-1]) + 1
        table = np.zeros((256, last - first), dtype=np.uint64)
        for bit in range(8):
            table[1 << bit : 2 << bit] = table[: 1 << bit] ^ rows[bit, first:last]
        found.append(b)
        lo.append(first)
        span.append(last - first)
        offset.append(start)
        tables.append(table.ravel())
        start += table.size
    as_int = [np.array(values, dtype=np.int64) for values in (found, lo, span, offset)]
    table = np.concatenate(tables) if tables else np.zeros(0, dtype=np.uint64)
    return (*as_int, table)


def sharing_program(
    component: StatevectorComponent,
    key: KeyBasis,
    key_start: int,
    postselected: np.ndarray,
) -> SharingProgram:
    """Return the component's tape for ``run_lanes``.

    Args:
        component: The compiled component.
        key: Its key basis.
        key_start: First word of the key in the shot words.
        postselected: Whether each output slot is postselected, ``(O,)``.

    """
    tape = component.tape
    num_actions = len(tape.kind)
    num_outputs = component.num_outputs
    num_symbols = component.num_symbols
    kind = np.asarray(tape.kind, dtype=np.int64)
    extent = np.asarray(tape.extent, dtype=np.int64)
    branch = np.asarray(tape.branch, dtype=np.int64)
    postselected = np.asarray(postselected, dtype=bool)
    rotation = np.isin(kind, (ROTATE_DIAG, ROTATE))
    active = np.isin(kind, (MEASURE_DIAG, MEASURE))
    sign_bits = np.asarray(tape.sign_row, dtype=bool) & rotation[:, None]
    output_bits = np.asarray(tape.output_row, dtype=bool)

    # NOTE: coins are drawn as the GPU tapes draw dormant measurements
    # (``lane_program``), and as Tsim drew them before lanes split lazily: a
    # coin that a sign or a postselected output reads (lone) as a measurement
    # of chance 1/2 at its action, the others packed after the actions' slots.
    read = np.asarray(
        sign_bits.any(axis=0) | output_bits[postselected].any(axis=0), dtype=bool
    )
    coin_actions = np.flatnonzero(kind == MEASURE_DORMANT)
    lone = read[branch[coin_actions]]
    num_packed, num_lone = int((~lone).sum()), int(lone.sum())
    packed_words = -(-num_packed // 64)
    coin_words = max(1, packed_words + -(-num_lone // 64))
    coin_position = np.full(num_symbols, -1, dtype=np.int64)
    coin_position[branch[coin_actions[~lone]]] = np.arange(num_packed)
    coin_position[branch[coin_actions[lone]]] = 64 * packed_words + np.arange(num_lone)
    coin_symbols = np.flatnonzero(coin_position >= 0)

    def coin_part(rows: np.ndarray) -> np.ndarray:
        """Coin positions of the coins in symbol rows."""
        out = np.zeros((len(rows), 64 * coin_words), dtype=bool)
        r, c = np.nonzero(rows[:, coin_symbols])
        out[r, coin_position[coin_symbols[c]]] = True
        return out

    # NOTE: a sign's per-shot part is its key bits and its coins, all lone.
    num_key = len(key.rows)
    key_words = -(-num_key // 64)
    lone_symbols = branch[coin_actions[lone]]
    keys_read = np.asarray(key.sign_coords, dtype=bool) & rotation[:, None]
    basis_coins, basis_keys, transform, intro_action = _coordinate_basis(
        sign_bits[:, lone_symbols], keys_read
    )
    num_coords = len(intro_action)
    dense = np.asarray(basis_coins.any(axis=1), dtype=bool)
    coin_rows = np.zeros((num_coords, 64 * coin_words), dtype=bool)
    coin_rows[:, 64 * packed_words : 64 * packed_words + num_lone] = basis_coins
    rows, cols = np.nonzero(basis_keys & ~dense[:, None])

    active_actions = np.flatnonzero(active)
    outcome_symbols = branch[active_actions]
    lane_words = max(1, -(-(num_coords + len(active_actions)) // 64))
    lane_bit = np.full(num_symbols, -1, dtype=np.int64)
    lane_bit[outcome_symbols] = num_coords + np.arange(len(active_actions))

    def lane_part(rows: np.ndarray) -> np.ndarray:
        """Lane bits of the outcomes in symbol rows."""
        out = np.zeros((len(rows), 64 * lane_words), dtype=bool)
        r, c = np.nonzero(rows[:, outcome_symbols])
        out[r, lane_bit[outcome_symbols[c]]] = True
        return out

    signs = lane_part(sign_bits)
    signs[:, :num_coords] = transform
    lane_branch = np.full(num_actions, -1, dtype=np.int64)
    lane_branch[active_actions] = lane_bit[outcome_symbols]

    # NOTE: an output is tested once its last outcome is drawn; its coins are
    # drawn per shot up front.
    setter = np.full(num_symbols, -1, dtype=np.int64)
    setter[outcome_symbols] = active_actions
    ready = np.full(num_outputs, -1, dtype=np.int64)
    slot, symbol = np.nonzero(output_bits)
    np.maximum.at(ready, slot, setter[symbol])
    selected = np.flatnonzero(postselected)
    order = np.argsort(ready[selected], kind="stable")
    tested = selected[order]
    point = ready[tested] + 1
    output_coins = coin_part(output_bits)
    dense_test = np.zeros(num_actions + 1, dtype=bool)
    np.logical_or.at(dense_test, point, output_coins[tested].any(axis=1))

    output_index = np.asarray(component.output_indices, dtype=np.int64)
    out_words, output_word = np.unique(output_index >> 6, return_inverse=True)
    output_bit = output_index & 63
    flips = np.zeros((64 * coin_words, 64 * len(out_words)), dtype=bool)
    slot, position = np.nonzero(output_coins)
    flips[position, 64 * output_word[slot] + output_bit[slot]] = True

    col_word = np.concatenate(
        [key_start + np.arange(num_key) // 64, output_index[selected] >> 6]
    )
    col_bit = np.concatenate([np.arange(num_key) % 64, output_index[selected] & 63])
    output_col = np.full(num_outputs, -1, dtype=np.int64)
    output_col[selected] = num_key + np.arange(len(selected))
    scan_word, where = np.unique(col_word, return_inverse=True)
    scan_mask = np.zeros(len(scan_word), dtype=np.uint64)
    np.bitwise_or.at(scan_mask, where, np.uint64(1) << col_bit.astype(np.uint64))
    scan_col = np.full((len(scan_word), 64), -1, dtype=np.int64)
    scan_col[where, col_bit] = np.arange(len(col_word))

    i_power, factor, coupling = _rotation_factors(tape)
    coin_byte, coin_lo, coin_span, coin_offset, coin_table = _coin_table(
        pack_bits(flips, len(out_words))
    )
    return SharingProgram(
        width=component.width,
        kind=kind,
        extent=extent,
        x_mask=np.asarray(tape.x_mask, dtype=np.int64),
        z_mask=np.asarray(tape.z_mask, dtype=np.int64),
        pivot=np.asarray(tape.pivot, dtype=np.int64),
        cos=tape.cos,
        i_power=i_power,
        factor=factor,
        coupling=coupling,
        sign_row=pack_bits(signs, lane_words),
        sign_const=tape.sign_const.astype(np.int64),
        branch=lane_branch,
        lane_words=lane_words,
        key_start=key_start,
        key_words=key_words,
        slots=num_actions + packed_words,
        packed_words=packed_words,
        lone_slot=coin_actions[lone],
        coin_words=coin_words,
        intro=np.searchsorted(intro_action, np.arange(num_actions + 1)),
        coord_action=intro_action,
        reach=np.concatenate([[0], np.cumsum(1 << extent)]).astype(np.int64),
        dense=dense,
        coord_coin=pack_bits(coin_rows, coin_words),
        coord_key=pack_bits(basis_keys, max(1, key_words)),
        has_key=np.asarray(basis_keys.any(axis=1), dtype=bool),
        coord_col_start=np.searchsorted(rows, np.arange(num_coords + 1)),
        coord_col=cols.astype(np.int64),
        tests=np.searchsorted(point, np.arange(num_actions + 2)),
        tested=tested,
        dense_test=dense_test,
        out_words=out_words.astype(np.int64),
        output_word=output_word.astype(np.int64),
        output_bit=output_bit,
        branch_row=pack_bits(lane_part(output_bits), lane_words),
        output_col=output_col,
        num_buckets=len(col_word),
        scan_word=scan_word.astype(np.int64),
        scan_mask=scan_mask,
        scan_col=scan_col,
        coin_byte=coin_byte,
        coin_lo=coin_lo,
        coin_span=coin_span,
        coin_offset=coin_offset,
        coin_table=coin_table,
    )


# NOTE: rows of ``LaneScratch.ints``, one entry per shot or lane of a chunk.
_LIVE, _CODE, _TOUCHED, _COUNT, _CHILD, _MARK, _HIT, _FLIP = range(8)
_SHOT_ROWS = 8


class LaneScratch(NamedTuple):
    """Working memory of ``run_lanes`` for chunks of up to ``len(flags)`` shots.

    Its contents need not survive between calls: ``run_lanes`` sets what it
    reads first.

    Attributes:
        ints: Rows of int64, an entry per shot or lane, ``(8, shots)``.
        codes: The map from codes to lanes, then outcome counts, two entries per
            lane, ``(2, 2 * shots)``.
        wide: Each shot's coins and key, then each lane's bits and key, then
            its output words, ``(shots, width)``; ``run_lanes`` reads them as
            contiguous arrays of the chunk's shots.
        flags: A byte per shot, ``(shots,)``.

    """

    ints: np.ndarray
    codes: np.ndarray
    wide: np.ndarray
    flags: np.ndarray


def scratch_width(program: SharingProgram) -> int:
    """Return the words per shot of ``LaneScratch.wide`` that ``program`` needs."""
    return (
        program.coin_words
        + program.lane_words
        + 2 * program.key_words
        + len(program.out_words)
    )


def lane_scratch(shots: int, width: int) -> LaneScratch:
    """Return uninitialized scratch for ``shots`` shots and ``width`` words per shot."""
    return LaneScratch(
        np.empty((_SHOT_ROWS, shots), dtype=np.int64),
        np.empty((2, 2 * shots), dtype=np.int64),
        np.empty((shots, width), dtype=np.uint64),
        np.empty(shots, dtype=np.uint8),
    )


def lane_bytes(component: StatevectorComponent, key: KeyBasis) -> int:
    """Return the peak memory of one shot in ``run_lanes``, under any mask.

    A lane holds a live shot, so that is two rows of amplitudes (the old and the
    new array while lanes grow), the shot's scratch (``lane_scratch``) with its
    words at their widest, a bucket entry per key bit and output, 4 entries of
    the table that groups shots by key, and 128 bytes of per-lane arrays.
    """
    tape = component.tape
    amplitudes = 2 * 2**component.width * np.dtype(np.complex128).itemsize
    coins = int((tape.kind == MEASURE_DORMANT).sum())
    outcomes = int(np.isin(tape.kind, (MEASURE_DIAG, MEASURE)).sum())
    # NOTE: at most a coordinate per key bit and coin.
    lane_words = max(1, -(-(len(key.rows) + coins + outcomes) // 64))
    coin_words = -(-coins // 64) + 1
    key_words = -(-len(key.rows) // 64)
    out_words = len(
        np.unique(np.asarray(component.output_indices, dtype=np.int64) >> 6)
    )
    words = lane_words + 2 * key_words + coin_words + out_words
    scratch = 8 * (_SHOT_ROWS + 4 + words)
    buckets = 8 * (len(key.rows) + component.num_outputs + 4)
    return amplitudes + scratch + 1 + buckets + 128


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


# NOTE: the lane loops index rows of 2-D arrays: a slice ``rows[o]`` per lane and
# output made them several times slower.
@jit
def _row_parity_at(symbols, row, rows, o):
    """Return the parity of ``symbols[row] & rows[o]``."""
    acc = np.uint64(0)
    for w in range(rows.shape[1]):
        acc ^= symbols[row, w] & rows[o, w]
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
    """Return ``array`` with ``rows`` rows: the first ``used`` kept, the rest garbage."""
    out = np.empty((rows, array.shape[1]), dtype=array.dtype)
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


@intrinsic
def _cttz(typingctx, value):
    def codegen(context, builder, signature, args):
        return builder.cttz(args[0], context.get_constant(types.boolean, True))

    return types.uint64(types.uint64), codegen


# NOTE: the cast only tells type checkers how the kernels call it.
_trailing_zeros = cast(Callable[[np.uint64], np.uint64], _cttz)


@jit
def _copy_bits(bits, target, source):
    """Copy row ``source`` of ``bits`` to row ``target``."""
    for w in range(bits.shape[1]):
        bits[target, w] = bits[source, w]


@jit
def _remove_empty(amps, symbols, count, size, span, code_row, num_codes):
    """Drop the lanes without shots, keeping the others in order; return their number.

    ``code_row`` then maps the codes of dropped lanes to -1, the others to their
    lanes' new rows.
    """
    new_row = np.empty(size, dtype=np.int64)
    kept = 0
    for r in range(size):
        if count[r] == 0:
            new_row[r] = -1
            continue
        if kept != r:
            _copy_lane(amps, kept, r, span)
            _copy_bits(symbols, kept, r)
            count[kept] = count[r]
        new_row[r] = kept
        kept += 1
    if kept != size:
        for c in range(num_codes):
            if code_row[c] >= 0:
                code_row[c] = new_row[code_row[c]]
    return kept


@jit
def _split(amps, symbols, count, pairs, size, span, code_row, outcome, parent):
    """Split each lane by the bits that its shots drew; return the new number of lanes.

    ``pairs[2r + b]`` counts the shots of lane ``r`` that drew ``b``, which then
    hold code ``2r + b``. A lane whose shots drew both bits keeps those of 0 and
    gives those of 1 a copy of it, whose lane it is goes to ``parent``. Then
    ``code_row`` maps each code to its shots' lane and ``outcome`` holds each
    lane's bit.
    """
    child = size
    for r in range(size):
        zero, one = pairs[2 * r], pairs[2 * r + 1]
        code_row[2 * r] = r
        code_row[2 * r + 1] = r
        outcome[r] = 1 if zero == 0 and one > 0 else 0
        if zero and one:
            _copy_lane(amps, child, r, span)
            _copy_bits(symbols, child, r)
            count[child], count[r] = one, zero
            code_row[2 * r + 1] = child
            outcome[child] = 1
            parent[child - size] = r
            child += 1
        else:
            count[r] = zero + one
    return child


@jit
def _split_patterns(amps, symbols, count, pairs, size, span, code_row, first, depth):
    """Split each lane by the bits of coordinates ``first … first+depth-1``.

    ``pairs[(r << depth) | p]`` counts the shots of lane ``r`` whose coordinates
    read pattern ``p``, which then hold that code. A lane keeps the shots of its
    first pattern, and each other pattern its shots drew gets a copy of it;
    ``code_row`` then maps each code to its shots' lane (-1 for none). Returns
    the new number of lanes.
    """
    child = size
    for r in range(size):
        kept = -1
        for p in range(1 << depth):
            c = (r << depth) | p
            if pairs[c] == 0:
                code_row[c] = -1
                continue
            lane = r
            if kept < 0:
                kept = p
            else:
                lane = child
                child += 1
                _copy_lane(amps, lane, r, span)
                _copy_bits(symbols, lane, r)
                _set_pattern(symbols, lane, first, depth, p)
            count[lane] = pairs[c]
            code_row[c] = lane
        # NOTE: last, so that the copies start from the lane's old bits.
        if kept >= 0:
            _set_pattern(symbols, r, first, depth, kept)
        else:
            count[r] = 0
    return child


@jit
def _set_pattern(symbols, lane, first, depth, pattern):
    """Set the bits of coordinates ``first …`` of a lane to the bits of ``pattern``."""
    for d in range(depth):
        if (pattern >> d) & 1:
            j = first + d
            symbols[lane, j >> 6] |= np.uint64(1) << np.uint64(j & 63)


@jit
def _renumber(live, n, code, code_row, alive, size):
    """Give each live shot its lane's row as its code; return the live shots left.

    The shots of dropped lanes leave ``live`` and ``alive``, and ``code_row``
    maps the codes ``0 … size-1`` to themselves.
    """
    k = 0
    for i in range(n):
        s = live[i]
        c = code[s]
        r = code_row[c] if c >= 0 else -1
        if r < 0:
            alive[s] = False
            code[s] = -1
            continue
        live[k] = s
        code[s] = r
        k += 1
    for r in range(size):
        code_row[r] = r
    return k


@jit
def _lanes_in(held, rows, width):
    """Return ``held`` if it has ``rows`` rows of ``2^width`` amplitudes, else new ones.

    The amplitudes may hold anything: a lane's amplitudes past its region are
    cleared before they are read.
    """
    if held.shape[0] >= rows and held.shape[1] == 1 << width:
        return held
    return np.empty((rows, 1 << width), dtype=np.complex128)


@jit
def _buckets(
    words, live, n, scan_word, scan_const, select, scan_col, num_buckets, touched
):
    """Return the buckets of the bits ``select`` of the scan words, for the live shots.

    Returns ``(start, shots)``: bucket ``b`` lists ``shots[start[b]:start[b+1]]``,
    the live shots whose bit (XOR ``scan_const``) is 1, in order.
    """
    # NOTE: the second pass visits only the shots with a bit, which the first
    # lists in ``touched``.
    start = np.zeros(num_buckets + 1, dtype=np.int64)
    m = 0
    for i in range(n):
        s = live[i]
        touched[m] = s
        any_bit = np.uint64(0)
        for k in range(len(scan_word)):
            v = (words[s, scan_word[k]] ^ scan_const[k]) & select[k]
            any_bit |= v
            while v:
                start[scan_col[k, np.int64(_trailing_zeros(v))] + 1] += 1
                v &= v - np.uint64(1)
        m += any_bit != 0
    for b in range(num_buckets):
        start[b + 1] += start[b]
    fill = start[:num_buckets].copy()
    shots = np.empty(start[num_buckets], dtype=np.int64)
    for t in range(m):
        s = touched[t]
        for k in range(len(scan_word)):
            v = (words[s, scan_word[k]] ^ scan_const[k]) & select[k]
            while v:
                b = scan_col[k, np.int64(_trailing_zeros(v))]
                shots[fill[b]] = s
                fill[b] += 1
                v &= v - np.uint64(1)
    return start, shots


@jit
def _group_keys(
    words, live, n, key_start, key_words, symbols, offset, code, count, most
):
    """Give each key of the live shots a lane; return the lanes, -1 if over ``most``.

    The shots of a key get its lane as their ``code``, the lane its key in its
    ``symbols`` words from ``offset`` and its shots' number in ``count``. Keys are
    found in an open-addressing hash table.
    """
    size = 16
    while size < 2 * min(n, most + 1):
        size <<= 1
    table = np.full(size, -1, dtype=np.int64)
    lanes = 0
    for i in range(n):
        s = live[i]
        value = np.uint64(0x9E3779B97F4A7C15)
        for w in range(key_words):
            value = (value ^ words[s, key_start + w]) * np.uint64(0xBF58476D1CE4E5B9)
            value ^= value >> np.uint64(31)
        slot = value & np.uint64(size - 1)
        while True:
            lane = table[slot]
            if lane < 0:
                if lanes == most:
                    return -1
                lane = lanes
                lanes += 1
                table[slot] = lane
                for w in range(key_words):
                    symbols[lane, offset + w] = words[s, key_start + w]
                count[lane] = 0
                break
            same = True
            for w in range(key_words):
                same &= symbols[lane, offset + w] == words[s, key_start + w]
            if same:
                break
            slot = (slot + np.uint64(1)) & np.uint64(size - 1)
        code[s] = lane
        count[lane] += 1
    return lanes


@jit
def _room(amps, needed, size, most):
    """Return ``amps`` with rows for ``needed`` lanes, keeping the first ``size``.

    It grows to twice its rows, but to no more than ``most`` unless more are needed.
    """
    if needed <= amps.shape[0]:
        return amps
    return _grown(amps, max(needed, min(2 * amps.shape[0], most)), size)


@kernel
def run_lanes(
    words,
    alive,
    first_shot,
    seed,
    share,
    program,
    constant,
    ints,
    codes,
    wide,
    flags,
    held,
    poison,
    bucket_cost,
    parallel_work,
    threads,
):
    """Run one component on the alive shots of a chunk and add its outputs.

    ``words`` holds the chunk's shot words (row ``s`` is shot ``first_shot + s``)
    with the output words' ``constant`` (constants and reference bits) XOR-ed in,
    and ``program`` is the component's ``SharingProgram``. The shots' output bits
    get the component's branch parts and coins. A pruned shot leaves ``alive``,
    so later components skip it, and its outputs are left unfinished. Without
    ``share`` each shot runs on a lane of its own. ``ints``, ``codes``, ``wide``
    and ``flags`` are the arrays of a ``LaneScratch`` for at least the chunk's
    shots and ``scratch_width(program)`` words. The lanes start in ``held``
    (rows of ``2^width`` amplitudes of any value) if it has rows for the first
    ones, and move to new arrays as they outgrow it. ``bucket_cost``
    (``_BUCKET_COST``) weighs the key's buckets against grouping the shots by
    key: 0 never groups, and a negative cost (for tests) always does. The
    amplitude loops run in up to ``4 * threads`` parallel chunks once their work
    reaches ``parallel_work``.

    Returns:
        ``(deviation, groups, peak, size, dead)``: the largest normalization
        deviation, the first lanes (one, one per key when grouped by key, or one
        per live shot without sharing), the most lanes at once, the live lanes
        at the end and the pruned shots.

    """
    # NOTE: every field of the program is read here, in the entry block: the
    # parallel compilation computes an array attribute's shape where it first
    # reads it, and reuses that for later reads even where that code did not run.
    kind = program.kind
    extent = program.extent
    x_mask = program.x_mask
    z_mask = program.z_mask
    pivot = program.pivot
    cos = program.cos
    i_power = program.i_power
    factor = program.factor
    coupling = program.coupling
    sign_row = program.sign_row
    sign_const = program.sign_const
    branch = program.branch
    lane_words = program.lane_words
    key_start = program.key_start
    key_words = program.key_words
    slots = program.slots
    packed_words = program.packed_words
    lone_slot = program.lone_slot
    coin_words = program.coin_words
    intro = program.intro
    dense = program.dense
    coord_coin = program.coord_coin
    coord_key = program.coord_key
    has_key = program.has_key
    coord_col_start = program.coord_col_start
    coord_col = program.coord_col
    tests = program.tests
    tested = program.tested
    dense_test = program.dense_test
    out_words = program.out_words
    output_word = program.output_word
    output_bit = program.output_bit
    branch_row = program.branch_row
    output_col = program.output_col
    num_buckets = program.num_buckets
    scan_word = program.scan_word
    scan_mask = program.scan_mask
    scan_col = program.scan_col
    coin_byte = program.coin_byte
    coin_lo = program.coin_lo
    coin_span = program.coin_span
    coin_offset = program.coin_offset
    coin_table = program.coin_table
    coord_action = program.coord_action
    reach = program.reach
    width = program.width
    shots = words.shape[0]
    num_actions = len(kind)
    num_outputs = len(output_bit)
    num_out = len(out_words)
    # NOTE: the scratch comes as separate arrays, and its rows are taken one by
    # one: numba's parallel compilation can lose writes to arrays unpacked from
    # a tuple. The words of ``wide`` are cut into contiguous arrays: a column
    # slice of it is strided, which made every lane and shot loop slower.
    live = ints[_LIVE]
    code = ints[_CODE]
    touched = ints[_TOUCHED]
    count = ints[_COUNT]
    child_of = ints[_CHILD]
    mark = ints[_MARK]
    hit = ints[_HIT]
    flip = ints[_FLIP]
    code_row = codes[0]
    pairs = codes[1]
    flat = wide.reshape(wide.size)
    # NOTE: a shot's coins, then a copy of its key for the dense coordinates
    # that read one: a pass over the shots then reads one short row each.
    shot_words = coin_words + key_words
    coins = flat[: shots * shot_words].reshape((shots, shot_words))
    # NOTE: a lane's bits, then its key when lanes are grouped by key.
    row_words = lane_words + key_words
    start = shots * shot_words
    symbols = flat[start : start + shots * row_words].reshape((shots, row_words))
    start += shots * row_words
    lane_out = flat[start : start + shots * num_out].reshape((shots, num_out))

    # NOTE: branchless, since most shots of a postselected circuit may be dead.
    n = 0
    for s in range(shots):
        live[n] = s
        n += alive[s]
    if n == 0:
        return 0.0, 0, 0, 0, 0
    # NOTE: a lane holds a live shot, so there are at most ``n``; the passes that
    # use ``mark``, ``child_of`` and ``flags`` reset them.
    mark[:n] = 0
    child_of[:n] = -1
    flags[:shots] = 0
    # NOTE: every coin of every live shot, drawn once; a word of lone coins
    # without branches, so that its draws overlap.
    num_lone = len(lone_slot)
    dense_key = False
    for j in range(len(dense)):
        dense_key |= dense[j] and has_key[j]
    if packed_words or num_lone:
        for i in range(n):
            s = live[i]
            if dense_key:
                for w in range(key_words):
                    coins[s, coin_words + w] = words[s, key_start + w]
            for w in range(packed_words):
                coins[s, w] = _draw(seed, first_shot + s, slots, num_actions + w)
            for w in range(coin_words - packed_words):
                bits = np.uint64(0)
                for t in range(64 * w, min(64 * w + 64, num_lone)):
                    one = _draw(seed, first_shot + s, slots, lone_slot[t]) < _HALF
                    bits |= np.uint64(one) << np.uint64(t & 63)
                coins[s, packed_words + w] = bits

    # NOTE: the buckets, as one array: the live shots whose key bit, or
    # postselected output bit XOR its constant, is 1.
    scan_const = np.zeros(len(scan_word), dtype=np.uint64)
    for k in range(len(scan_word)):
        if scan_word[k] < len(constant):
            scan_const[k] = constant[scan_word[k]] & scan_mask[k]
    # NOTE: the key bits' buckets come before the outputs'.
    num_key = num_buckets - len(tested)
    key_select = np.zeros(len(scan_word), dtype=np.uint64)
    for k in range(len(scan_word)):
        for b in range(64):
            if scan_col[k, b] >= 0 and scan_col[k, b] < num_key:
                key_select[k] |= np.uint64(1) << np.uint64(b)
    # NOTE: when the key's buckets would cost more than a lane for every key
    # from the start, the shots group by key, and a lane reads each sparse
    # coordinate off its key. A sample of the shots estimates the buckets'
    # entries and visits; the grouping stops once it has more lanes than they
    # would cost. Either way the lanes are exact, so the samples stay the same.
    key_lanes = -1
    if share and len(coord_col):
        sparse_reads = np.zeros(num_buckets, dtype=np.int64)
        for cc in range(len(coord_col)):
            sparse_reads[coord_col[cc]] += 1
        cost = 0
        sampled = 0
        for i in range(0, n, _SAMPLE_STRIDE):
            s = live[i]
            sampled += 1
            for k in range(len(scan_word)):
                v = words[s, scan_word[k]] & key_select[k]
                while v:
                    cost += 1 + sparse_reads[scan_col[k, np.int64(_trailing_zeros(v))]]
                    v &= v - np.uint64(1)
        # NOTE: in amplitude updates, against the work of a lane over the tape.
        saved = bucket_cost * (cost * n // sampled - n)
        most = n if bucket_cost < 0 else saved // max(reach[num_actions], 1)
        if most > 1:
            key_lanes = _group_keys(
                words,
                live,
                n,
                key_start,
                key_words,
                symbols,
                lane_words,
                code,
                count,
                min(most, n),
            )
    bucket_start, bucket = _buckets(
        words,
        live,
        n,
        scan_word,
        scan_const,
        scan_mask & ~key_select if key_lanes >= 0 else scan_mask,
        scan_col,
        num_buckets,
        touched,
    )

    # NOTE: each live shot holds a code, and ``code_row`` maps codes to lanes:
    # a split rewrites the map in a step per lane, and a pruning in a step per
    # code. A shot that leaves ``live`` gets code -1, since the buckets still
    # list it and its old code may name a lane again once the codes are
    # renumbered. Without sharing every shot starts on a lane of its own, which
    # then never splits, with the same draws: the samples do not depend on
    # sharing.
    lanes = key_lanes if key_lanes >= 0 else 1 if share else n
    amps = _lanes_in(held, max(lanes, min(n, 16)), width)
    for r in range(lanes):
        amps[r, 0] = 1
        for w in range(lane_words):
            symbols[r, w] = 0
        if key_lanes < 0:
            count[r] = n if share else 1
        code_row[r] = r
    if key_lanes < 0:
        for i in range(n):
            code[live[i]] = 0 if share else i
    size, peak, num_codes = lanes, lanes, lanes
    dead = 0
    region = 0
    deviation = 0.0
    const_out = np.empty(num_out, dtype=np.uint64)
    for w in range(num_out):
        const_out[w] = constant[out_words[w]]
    test_mask = np.empty(num_out, dtype=np.uint64)
    test_word = np.empty(num_out, dtype=np.int64)
    shot_flips = np.empty(num_out, dtype=np.uint64)

    # NOTE: coordinates below ``introduced`` split lanes already.
    introduced = 0
    # NOTE: step -1 only tests the outputs of f-bits and coins alone.
    for a in range(-1, num_actions):
        if a >= 0:
            if size == 0:
                break
            span = 1 << region
            # NOTE: the coordinates new at this action split lanes.
            for j in range(intro[a], intro[a + 1]):
                if j < introduced:
                    continue
                if dense[j]:
                    # NOTE: the next dense coordinates join this pass over the
                    # shots, as long as the lanes that they add before they are
                    # needed cost less amplitude work than another pass. They
                    # are not read before then, so the samples stay the same.
                    depth = 1
                    while (
                        j + depth < len(dense)
                        and dense[j + depth]
                        and depth < _MAX_DEPTH
                        and size << (depth + 1) <= len(code_row)
                    ):
                        added = min(size << (depth + 1), n) - min(size << depth, n)
                        work = reach[coord_action[j + depth]] - reach[a]
                        if added * work > _PASS_COST * n:
                            break
                        depth += 1
                    for c in range(size << depth):
                        pairs[c] = 0
                    k = 0
                    for i in range(n):
                        s = live[i]
                        c = code[s]
                        r = code_row[c] if c >= 0 else -1
                        if r < 0:
                            alive[s] = False
                            code[s] = -1
                            continue
                        live[k] = s
                        k += 1
                        pattern = 0
                        for d in range(depth):
                            acc = np.uint64(0)
                            for w in range(coin_words):
                                acc ^= coins[s, w] & coord_coin[j + d, w]
                            if has_key[j + d]:
                                for w in range(key_words):
                                    acc ^= (
                                        coins[s, coin_words + w] & coord_key[j + d, w]
                                    )
                            pattern |= _parity(acc) << d
                        c = (r << depth) | pattern
                        code[s] = c
                        pairs[c] += 1
                    n = k
                    needed = 0
                    for c in range(size << depth):
                        needed += pairs[c] > 0
                    amps = _room(amps, needed, size, n)
                    num_codes = size << depth
                    size = _split_patterns(
                        amps, symbols, count, pairs, size, span, code_row, j, depth
                    )
                    introduced = j + depth
                    peak = max(peak, size)
                    continue
                word, bit = j >> 6, np.uint64(1) << np.uint64(j & 63)
                if key_lanes >= 0:
                    # NOTE: lanes grouped by key know the coordinate.
                    for r in range(size):
                        acc = np.uint64(0)
                        for w in range(key_words):
                            acc ^= symbols[r, lane_words + w] & coord_key[j, w]
                        if _parity(acc):
                            symbols[r, word] |= bit
                    continue
                # NOTE: the shots whose coordinate is 1, from the buckets of its
                # key bits; a shot in several counts their parity.
                first, last = coord_col_start[j], coord_col_start[j + 1]
                m = 0
                for cc in range(first, last):
                    col = coord_col[cc]
                    for q in range(bucket_start[col], bucket_start[col + 1]):
                        s = bucket[q]
                        c = code[s]
                        if c < 0 or code_row[c] < 0:
                            continue
                        if flags[s] == 0:
                            touched[m] = s
                            m += 1
                        flags[s] = (flags[s] ^ 1) | 2
                k = 0
                for t in range(m):
                    s = touched[t]
                    if flags[s] & 1:
                        touched[k] = s
                        k += 1
                    flags[s] = 0
                m = k
                if m == 0:
                    continue
                hits = 0
                for t in range(m):
                    r = code_row[code[touched[t]]]
                    if mark[r] == 0:
                        hit[hits] = r
                        hits += 1
                    mark[r] += 1
                if num_codes + hits > len(code_row):
                    n = _renumber(live, n, code, code_row, alive, size)
                    num_codes = size
                needed = size
                for h in range(hits):
                    if mark[hit[h]] < count[hit[h]]:
                        needed += 1
                amps = _room(amps, needed, size, n)
                for h in range(hits):
                    r = hit[h]
                    if mark[r] == count[r]:
                        # NOTE: they all move: the lane flips in place.
                        symbols[r, word] |= bit
                        continue
                    child = size
                    size += 1
                    _copy_lane(amps, child, r, span)
                    _copy_bits(symbols, child, r)
                    symbols[child, word] |= bit
                    count[child] = mark[r]
                    count[r] -= mark[r]
                    code_row[num_codes] = child
                    child_of[r] = num_codes
                    num_codes += 1
                for t in range(m):
                    s = touched[t]
                    c = child_of[code_row[code[s]]]
                    if c >= 0:
                        code[s] = c
                for h in range(hits):
                    mark[hit[h]] = 0
                    child_of[hit[h]] = -1
                peak = max(peak, size)

            if poison:
                _poison(amps, size, 1 << region)
            shift = extent[a]
            span = 1 << shift
            if shift > region:
                _clear(amps, size, 1 << region, span)
            region = shift
            action = kind[a]
            x, z = x_mask[a], z_mask[a]
            if action in (ROTATE_DIAG, ROTATE):
                row, negate = sign_row[a], sign_const[a]
                for r in range(size):
                    flip[r] = _row_parity(symbols, r, row) ^ negate
                diagonal = action == ROTATE_DIAG
                units = size * span if diagonal else size * (span >> 1)
                chunks = _chunks(size * span, units, parallel_work, threads)
                if chunks == 1:
                    _rotate_range(
                        amps,
                        0,
                        units,
                        span,
                        flip,
                        diagonal,
                        x,
                        z,
                        cos[a],
                        factor[a],
                        coupling[a],
                    )
                else:
                    for part in numba.prange(chunks):
                        _rotate_range(
                            amps,
                            units * part // chunks,
                            units * (part + 1) // chunks,
                            span,
                            flip,
                            diagonal,
                            x,
                            z,
                            cos[a],
                            factor[a],
                            coupling[a],
                        )
            elif branch[a] >= 0:
                w0 = np.zeros(size)
                w1 = np.zeros(size)
                chunks = _chunks(size * span, size, parallel_work, threads)
                if chunks == 1:
                    _weights_range(amps, 0, size, span, x, z, i_power[a], w0, w1)
                else:
                    for part in numba.prange(chunks):
                        _weights_range(
                            amps,
                            size * part // chunks,
                            size * (part + 1) // chunks,
                            span,
                            x,
                            z,
                            i_power[a],
                            w0,
                            w1,
                        )
                # NOTE: each lane's outcome if certain (0 or 1), else -1 and its
                # threshold.
                certain = np.empty(size, dtype=np.int64)
                threshold = np.zeros(size, dtype=np.uint64)
                any_random = False
                for r in range(size):
                    d = abs(w0[r] + w1[r] - 1)
                    # NOTE: written so that a NaN deviation sticks.
                    if d > deviation or d != d:
                        deviation = d
                    certain[r], threshold[r] = _cut(w0[r], w1[r])
                    if certain[r] < 0:
                        any_random = True
                old = size
                if any_random:
                    # NOTE: when the shots of random and of certain lanes mix, a
                    # branch on it mispredicts: every shot draws then.
                    random_shots = 0
                    for r in range(size):
                        if certain[r] < 0:
                            random_shots += count[r]
                    mixed = 8 * random_shots > n and 8 * random_shots < 7 * n
                    for c in range(2 * size):
                        pairs[c] = 0
                    k = 0
                    for i in range(n):
                        s = live[i]
                        c = code[s]
                        r = code_row[c] if c >= 0 else -1
                        if r < 0:
                            alive[s] = False
                            code[s] = -1
                            continue
                        live[k] = s
                        k += 1
                        outcome = certain[r]
                        if mixed:
                            drawn = np.int64(
                                _draw(seed, first_shot + s, slots, a) < threshold[r]
                            )
                            outcome = drawn if outcome < 0 else outcome
                        elif outcome < 0:
                            outcome = np.int64(
                                _draw(seed, first_shot + s, slots, a) < threshold[r]
                            )
                        c = 2 * r + outcome
                        code[s] = c
                        pairs[c] += 1
                    n = k
                    needed = size
                    for r in range(size):
                        if pairs[2 * r] and pairs[2 * r + 1]:
                            needed += 1
                    amps = _room(amps, needed, size, n)
                    num_codes = 2 * size
                    size = _split(
                        amps, symbols, count, pairs, size, span, code_row, flip, hit
                    )
                else:
                    for r in range(size):
                        flip[r] = certain[r]
                weight = np.empty(size)
                for r in range(old):
                    weight[r] = w1[r] if flip[r] else w0[r]
                for r in range(old, size):
                    weight[r] = w1[hit[r - old]]
                chunks = _chunks(size * span, size, parallel_work, threads)
                if chunks == 1:
                    _project_range(
                        amps, 0, size, span, x, z, pivot[a], i_power[a], flip, weight
                    )
                else:
                    for part in numba.prange(chunks):
                        _project_range(
                            amps,
                            size * part // chunks,
                            size * (part + 1) // chunks,
                            span,
                            x,
                            z,
                            pivot[a],
                            i_power[a],
                            flip,
                            weight,
                        )
                bit = branch[a]
                for r in range(size):
                    if flip[r]:
                        symbols[r, bit >> 6] |= np.uint64(1) << np.uint64(bit & 63)
                peak = max(peak, size)

        # NOTE: the outputs tested here: each lane's part of them, on the words.
        first, last = tests[a + 1], tests[a + 2]
        if first == last or size == 0:
            continue
        for w in range(num_out):
            test_mask[w] = 0
        for t in range(first, last):
            o = tested[t]
            test_mask[output_word[o]] |= np.uint64(1) << np.uint64(output_bit[o])
        # NOTE: tests read only the words of tested outputs: a shot's row may
        # span many cache lines.
        num_tested = 0
        for w in range(num_out):
            test_word[num_tested] = w
            num_tested += test_mask[w] != 0
        for r in range(size):
            for w in range(num_out):
                lane_out[r, w] = 0
            for t in range(first, last):
                o = tested[t]
                if _row_parity_at(symbols, r, branch_row, o):
                    lane_out[r, output_word[o]] |= np.uint64(1) << np.uint64(
                        output_bit[o]
                    )
        died = 0
        emptied = False
        if dense_test[a + 1]:
            # NOTE: outputs that read coins: every live shot tests them.
            k = 0
            for i in range(n):
                s = live[i]
                c = code[s]
                r = code_row[c] if c >= 0 else -1
                if r < 0:
                    alive[s] = False
                    code[s] = -1
                    continue
                for w in range(num_out):
                    shot_flips[w] = 0
                for e in range(len(coin_byte)):
                    b = coin_byte[e]
                    byte = coins[s, b >> 3] >> np.uint64(8 * (b & 7))
                    base = (
                        coin_offset[e] + np.int64(byte & np.uint64(255)) * coin_span[e]
                    )
                    for q in range(coin_span[e]):
                        shot_flips[coin_lo[e] + q] ^= coin_table[base + q]
                fail = np.uint64(0)
                for u in range(num_tested):
                    w = test_word[u]
                    fail |= (
                        words[s, out_words[w]] ^ lane_out[r, w] ^ shot_flips[w]
                    ) & test_mask[w]
                if fail:
                    alive[s] = False
                    code[s] = -1
                    count[r] -= 1
                    died += 1
                    continue
                live[k] = s
                k += 1
            n = k
        else:
            # NOTE: a shot outside the outputs' buckets reads its lane's part
            # XOR the constants: a lane in which that is 1 dies (``mark``), but
            # for the bucket shots that the f-part saves, which move to a copy
            # of it; other bucket shots that fail die alone. The shots of dead
            # lanes stay in ``live`` until the next pass over it.
            dies = False
            for r in range(size):
                fail = np.uint64(0)
                for u in range(num_tested):
                    w = test_word[u]
                    fail |= (const_out[w] ^ lane_out[r, w]) & test_mask[w]
                mark[r] = 1 if fail else 0
                dies |= fail != 0
            m = 0
            for t in range(first, last):
                col = output_col[tested[t]]
                for q in range(bucket_start[col], bucket_start[col + 1]):
                    s = bucket[q]
                    c = code[s]
                    if c >= 0 and code_row[c] >= 0 and flags[s] == 0:
                        flags[s] = 1
                        touched[m] = s
                        m += 1
            if dies:
                if num_codes + min(m, size) > len(code_row):
                    n = _renumber(live, n, code, code_row, alive, size)
                    num_codes = size
                amps = _room(amps, size + min(m, size), size, n)
            hits = 0
            for t in range(m):
                s = touched[t]
                flags[s] = 0
                r = code_row[code[s]]
                fail = np.uint64(0)
                for u in range(num_tested):
                    w = test_word[u]
                    fail |= (words[s, out_words[w]] ^ lane_out[r, w]) & test_mask[w]
                if fail:
                    if mark[r] == 0:
                        alive[s] = False
                        code[s] = -1
                        count[r] -= 1
                        died += 1
                    continue
                # NOTE: a bucket shot reads 1 in the f-part of a tested output,
                # so if it passes, its lane fails that output: the lane dies.
                if count[r] == 1 and child_of[r] < 0:
                    # NOTE: the lane's only shot survives, so the lane does.
                    mark[r] = 0
                    continue
                if child_of[r] < 0:
                    child = size
                    size += 1
                    _copy_lane(amps, child, r, 1 << region)
                    _copy_bits(symbols, child, r)
                    count[child] = 0
                    code_row[num_codes] = child
                    child_of[r] = num_codes
                    num_codes += 1
                    hit[hits] = r
                    hits += 1
                code[s] = child_of[r]
                count[code_row[child_of[r]]] += 1
                count[r] -= 1
            for h in range(hits):
                child_of[hit[h]] = -1
            for r in range(size):
                if mark[r]:
                    died += count[r]
                    count[r] = 0
                    mark[r] = 0
            peak = max(peak, size)
            # NOTE: a lane whose shots all moved to its copy is empty too.
            emptied = hits > 0
        if died or emptied:
            size = _remove_empty(
                amps, symbols, count, size, 1 << region, code_row, num_codes
            )
        dead += died

    for r in range(size):
        for w in range(num_out):
            lane_out[r, w] = 0
        for o in range(num_outputs):
            if _row_parity_at(symbols, r, branch_row, o):
                lane_out[r, output_word[o]] ^= np.uint64(1) << np.uint64(output_bit[o])
    # NOTE: inline rather than calls: this loop runs once per live shot. A
    # shot's flips gather in ``shot_flips`` first; every output word is written,
    # since a branch on whether it changes mispredicts.
    for i in range(n):
        s = live[i]
        c = code[s]
        r = code_row[c] if c >= 0 else -1
        if r < 0:
            alive[s] = False
            continue
        for w in range(num_out):
            shot_flips[w] = lane_out[r, w]
        for e in range(len(coin_byte)):
            b = coin_byte[e]
            byte = coins[s, b >> 3] >> np.uint64(8 * (b & 7))
            base = coin_offset[e] + np.int64(byte & np.uint64(255)) * coin_span[e]
            lo = coin_lo[e]
            for q in range(coin_span[e]):
                shot_flips[lo + q] ^= coin_table[base + q]
        for w in range(num_out):
            words[s, out_words[w]] ^= shot_flips[w]
    return deviation, lanes, peak, size, dead


# NOTE: tests set this to fill every amplitude the executor must not read with NaN.
_POISON = False
