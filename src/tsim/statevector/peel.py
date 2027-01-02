"""Outputs that a component's rotations leave determined.

``read_pauli_ops`` measures the outputs after every rotation, and they commute
with each other. An output that measures ``(-1)^s O`` on ``U|0…0⟩``, with ``U``
the product of the rotations, is determined exactly when
``v = ⟨0…0| U† O U |0…0⟩`` is ±1, and then its bit is ``s ⊕ [v = -1]``.
Measuring it does not change the state, so ``peel_determined_outputs`` makes it
a measurement of the identity with that sign, which the plan reads off the
f-bits alone. The Paulis that commuted with every op but this output then
become forgotten measurements at the start (``pbc._with_commutant_measurements``),
which keep their directions out of the array. Clifft (arXiv:2604.27058) narrows
such circuits similarly, by pulling determined measurements back through the
rotations. On code-switching circuits whose detectors follow hundreds of
commuting π/8 rotations, the active width drops from 26 to 7. Measured as soon
as its rotations have run, a determined output can also narrow the array, by
freeing their directions for later rotations, so ``plan_component`` keeps the
unpeeled ops when they schedule narrower.

Only the rotations ``F`` that anticommute with ``O`` act on it. If each one
commutes with the rotations before it, ``U† O U = ∏_{j∈F} exp(2iθ_j σ_j P_j) O``
for the rotations ``exp(-iθ_j σ_j P_j)``, with σ_j = ±1. When every θ_j is ±π/8
and no σ_j depends on the noise, each factor is ``(1 + i s_j P_j)/√2`` with
``s_j = σ_j sign(θ_j)``, the ``P_j`` commute, and

    v = 2^(-m/2) Σ_{S ⊆ F} i^|S| (∏_{j∈S} s_j) ⟨0|P_S O|0⟩,    P_S = ∏_{j∈S} P_j,

with ``m = |F|``. A term is nonzero only if ``P_S`` has the X part of ``O``: ``S``
runs over an affine space ``S_0 ⊕ span(b_1 … b_d)`` over GF(2). The product
``P_b`` of a kernel vector ``b`` is a diagonal Pauli ``±Z^z`` that commutes with
``O`` (it commutes with every ``P_j``, so ``z`` is orthogonal to their X parts,
which sum to that of ``O``), so ``|b|`` is even. Each term is then ``±1`` with
the sign ``(-1)^q(g)`` of a quadratic form ``q`` of the coordinates ``g`` of
``S`` (``_phase_form``), and ``Σ_g (-1)^q(g)`` is 0 or ``±2^r``
(``_exponential_sum``). So ``v`` is exact, and its cost is polynomial in ``m``.
"""

from __future__ import annotations

from math import pi

import numpy as np

from tsim.statevector.pbc import (
    ROTATION,
    PauliOps,
    _Basis,
    _bits,
    _mask,
    _unmask,
    _with_commutant_measurements,
    anticommute,
)

Pauli = tuple[int, int, int]
"""``(x, z, k)``: the Pauli ``i^k X^x Z^z`` with bit masks ``x``, ``z`` over the lines."""


def peel_determined_outputs(ops: PauliOps) -> PauliOps:
    """Return ``ops`` with each determined output measured as the identity.

    Args:
        ops: Operations as ``read_pauli_ops`` returns them: forgotten
            measurements of Paulis that commute with every op, the rotations,
            then the outputs.

    Returns:
        ``ops`` itself if no output is determined. Otherwise the rotations and
        the outputs, each determined one now the identity with its value in
        the sign's constant, after the forgotten measurements of the larger
        commutant.

    """
    rotations = np.flatnonzero(ops.kind == ROTATION)
    outputs = np.flatnonzero(ops.slot >= 0)
    if not len(rotations) or not len(outputs):
        return ops
    assert rotations[-1] < outputs[0], "the outputs must follow every rotation"
    x, z = ops.x[rotations], ops.z[rotations]
    acting = anticommute(ops.x[outputs], ops.z[outputs], x, z)
    # NOTE: a rotation of F must turn by ±π/8 (exactly, as T gates are read),
    # have a sign without f-bits and commute with the rotations before it, which
    # is tested last as it takes a matrix over pairs of rotations.
    # |v| = 2^(r - m/2) for an integer r, so |v| = 1 also needs an even m.
    usable = np.abs(ops.angle[rotations]) == pi / 8
    usable &= ~ops.sign[rotations, 1:].any(axis=1)
    candidates = (
        acting.any(axis=1)
        & ~(acting & ~usable).any(axis=1)
        & (acting.sum(axis=1) % 2 == 0)
    )
    if not candidates.any():
        return ops
    follows = np.tril(anticommute(x, z, x, z), -1).any(axis=1)
    candidates &= ~(acting & follows).any(axis=1)
    paulis = _paulis(ops.x, ops.z)
    # NOTE: s_j = -1 when exactly one of the sign and the angle is negative.
    negative = ops.sign[:, 0] != (ops.angle < 0)
    peeled = {}
    for k, row in zip(outputs[candidates], acting[candidates], strict=True):
        f = rotations[row]
        value = _determined_value([paulis[j] for j in f], paulis[k], _mask(negative[f]))
        if value is not None:
            peeled[int(k)] = value
    if not peeled:
        return ops
    x, z, sign = ops.x.copy(), ops.z.copy(), ops.sign.copy()
    for k, value in peeled.items():
        x[k] = z[k] = False
        sign[k, 0] ^= value < 0
    # NOTE: the old forgotten measurements still commute with every op, but the
    # commutant is larger now, so they are chosen again from it.
    kept = np.flatnonzero((ops.kind == ROTATION) | (ops.slot >= 0))
    return _with_commutant_measurements(
        PauliOps(
            ops.kind[kept],
            x[kept],
            z[kept],
            ops.angle[kept],
            sign[kept],
            ops.slot[kept],
        )
    )


def _determined_value(paulis: list[Pauli], target: Pauli, negative: int) -> int | None:
    """Return ``v = ⟨0|U† O U|0⟩`` for an output if it is ±1, else None.

    Args:
        paulis: The Paulis of the rotations ``F`` that anticommute with the
            output, as the module docstring requires them, in op order.
        target: The output's Pauli ``O``.
        negative: ``N``, the rotations of ``F`` with ``s_j = -1``, as a bit mask.

    """
    basis, kernel = _Basis(), []
    for i, (x, _, _) in enumerate(paulis):
        if zero := basis.insert(x, 1 << i):
            kernel.append(zero)
    start = basis.solve(target[0])
    # NOTE: |Σ_g (-1)^q(g)| <= 2^d, so |v| = 1 needs d >= m/2.
    if start is None or 2 * len(kernel) < len(paulis):
        return None
    constant, linear, adjacency = _phase_form(paulis, target, start, kernel, negative)
    sign, r = _exponential_sum(linear, adjacency)
    if sign == 0 or 2 * r != len(paulis):
        assert 2 * r < len(paulis), "an expectation of modulus above 1"
        return None
    return sign * (-1) ** constant


def _phase_form(
    paulis: list[Pauli], target: Pauli, start: int, kernel: list[int], negative: int
) -> tuple[int, int, list[int]]:
    """Return the quadratic form of the terms' signs, ``q(g) + constant``.

    The term of ``S = S_0 ⊕ ⊕_i g_i b_i`` is ``i^|S| (-1)^|S ∧ N| ⟨0|P_S O|0⟩``,
    with ``N`` the rotations of negative ``s_j``. ``P_S O = (∏_i P_{b_i}^{g_i})
    P_{S_0} O``, where ``P_{b_i} = (-1)^β_i Z^z`` and ``P_{S_0} O = i^κ Z^z``,
    with κ of the parity of ``|S_0|`` since ``P_{S_0}`` and ``O`` commute exactly
    when ``|S_0|`` is even. Modulo 4, ``|S| = |S_0| + Σ_i g_i |b_i|
    + 2 Σ_i g_i |S_0 ∧ b_i| + 2 Σ_{i<j} g_i g_j |b_i ∧ b_j|``, which gives

        constant = (|S_0| + κ)/2 + |S_0 ∧ N|,
        linear_i = |b_i|/2 + |S_0 ∧ b_i| + |b_i ∧ N| + β_i,
        q_ij = |b_i ∧ b_j|,

    all modulo 2.

    Args:
        paulis: The Paulis of ``F``.
        target: The output's Pauli ``O``.
        start: ``S_0``, a bit mask over ``F``.
        kernel: The ``b_i``, bit masks over ``F``.
        negative: ``N``, a bit mask over ``F``.

    Returns:
        ``(constant, linear, adjacency)``: the constant bit, the linear part as
        a bit mask over the ``b_i``, and the quadratic part as a symmetric
        adjacency mask per ``b_i``.

    """
    _, _, kappa = _times(_product(paulis, start), target)
    size = start.bit_count()
    assert (size + kappa) % 2 == 0
    constant = ((size + kappa) // 2 + (start & negative).bit_count()) % 2
    linear = 0
    for i, b in enumerate(kernel):
        x, _, k = _product(paulis, b)
        assert x == 0 and k % 2 == 0 and b.bit_count() % 2 == 0
        bit = (
            b.bit_count() // 2
            + (start & b).bit_count()
            + (b & negative).bit_count()
            + k // 2
        )
        linear |= (bit % 2) << i
    # NOTE: the overlaps |b_i ∧ b_j| are a matrix product, exact in float32.
    vectors = np.array([_unmask(b, len(paulis)) for b in kernel], dtype=np.float32)
    vectors = vectors.reshape(len(kernel), len(paulis))
    overlaps = (vectors @ vectors.T).astype(np.int64) % 2 == 1
    np.fill_diagonal(overlaps, False)
    return constant, linear, _row_masks(overlaps)


def _exponential_sum(linear: int, adjacency: list[int]) -> tuple[int, int]:
    """Return ``(sign, r)`` with ``Σ_g (-1)^q(g) = sign · 2^r`` over ``g ∈ GF(2)^d``.

    ``q(g) = Σ_i [bit i of linear] g_i + Σ_{i<j} [bit j of adjacency[i]] g_i g_j``.
    The sum over a variable ``g_i`` that no product holds is 2 or 0. Else ``q``
    is ``g_i ℓ(g)`` plus terms without ``g_i``, for an affine ``ℓ`` that holds a
    neighbour ``g_j``, and the sum over ``g_i`` is ``2·[ℓ(g) = 0]``: solving
    ``ℓ(g) = 0`` for ``g_j`` and substituting it leaves a quadratic form in two
    variables fewer. ``sign`` is 0 when the sum is.
    """
    adjacency = list(adjacency)
    alive = (1 << len(adjacency)) - 1
    constant, r = 0, 0
    while alive:
        i = (alive & -alive).bit_length() - 1
        alive ^= 1 << i
        neighbours = adjacency[i]
        if not neighbours:
            if linear >> i & 1:
                return 0, 0
            r += 1
            continue
        # NOTE: g_j = c + Σ_{k ∈ rest} g_k on ℓ(g) = 0; j's own terms are
        # g_j (c_j + Σ_{k ∈ around} g_k), into which it is substituted.
        j = (neighbours & -neighbours).bit_length() - 1
        rest, c = neighbours ^ 1 << j, linear >> i & 1
        alive ^= 1 << j
        for k in _bits(neighbours):
            adjacency[k] ^= 1 << i
        around = adjacency[j]
        for k in _bits(around):
            adjacency[k] ^= 1 << j
        adjacency[i] = adjacency[j] = 0
        c_j = linear >> j & 1
        linear &= ~(1 << i | 1 << j)
        constant ^= c & c_j
        linear ^= (around if c else 0) ^ (rest if c_j else 0) ^ (rest & around)
        for k in _bits(rest):
            adjacency[k] ^= around & ~(1 << k)
        for k in _bits(around):
            adjacency[k] ^= rest & ~(1 << k)
        r += 1
    return (-1) ** constant, r


def _paulis(x: np.ndarray, z: np.ndarray) -> list[Pauli]:
    """Return the Pauli of each row, ``Y`` where both bits are set: ``i^|x∧z| X^x Z^z``."""
    return [
        (a, b, (a & b).bit_count() % 4)
        for a, b in zip(_row_masks(x), _row_masks(z), strict=True)
    ]


def _row_masks(bits: np.ndarray) -> list[int]:
    """Return each row of a boolean matrix as a bit mask: bit ``q`` is column ``q``."""
    packed = np.packbits(bits, axis=1, bitorder="little")
    return [int.from_bytes(row.tobytes(), "little") for row in packed]


def _times(p: Pauli, q: Pauli) -> Pauli:
    """Return ``p q``: moving ``Z^z_p`` past ``X^x_q`` gives ``(-1)^|z_p ∧ x_q|``."""
    return p[0] ^ q[0], p[1] ^ q[1], (p[2] + q[2] + 2 * (p[1] & q[0]).bit_count()) % 4


def _product(paulis: list[Pauli], subset: int) -> Pauli:
    """Return the product of the Paulis in ``subset``, in index order."""
    product = (0, 0, 0)
    for i in _bits(subset):
        product = _times(product, paulis[i])
    return product
