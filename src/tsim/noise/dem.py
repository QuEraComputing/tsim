"""Detector error model generation for QEC decoder integration."""

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

import numpy as np
import stim

_SINGLE_PAULI_GATES: dict[str, str] = {
    "X_ERROR": "X",
    "Y_ERROR": "Y",
    "Z_ERROR": "Z",
}

_TWO_QUBIT_PAULIS: tuple[tuple[str, str], ...] = (
    ("I", "X"),
    ("I", "Y"),
    ("I", "Z"),
    ("X", "I"),
    ("X", "X"),
    ("X", "Y"),
    ("X", "Z"),
    ("Y", "I"),
    ("Y", "X"),
    ("Y", "Y"),
    ("Y", "Z"),
    ("Z", "I"),
    ("Z", "X"),
    ("Z", "Y"),
    ("Z", "Z"),
)

_SINGLE_QUBIT_MEAS_ANTICOMMUTE: dict[str, str] = {
    "M": "X",
    "MZ": "X",
    "MR": "X",
    "MRZ": "X",
    "MX": "Z",
    "MRX": "Z",
    "MY": "X",
    "MRY": "X",
}

_PAIR_MEAS_ANTICOMMUTE: dict[str, str] = {
    "MXX": "Z",
    "MYY": "X",
    "MZZ": "X",
}

_Symptom = tuple[tuple[int, ...], tuple[int, ...]]
# (lane_index, pauli_char, qubit_index)
_PauliInjection = tuple[int, str, int]


@dataclass(frozen=True)
class _ChannelSpec:
    kind: Literal["independent", "depolarize1", "depolarize2", "disjoint_sum"]
    start_lane: int
    probs: tuple[float, ...]


@dataclass(frozen=True)
class _CircuitStep:
    circuit: stim.Circuit


@dataclass(frozen=True)
class _PauliStep:
    injections: tuple[_PauliInjection, ...]


@dataclass(frozen=True)
class _HeraldStep:
    # Each entry is (lane_index, pauli_char_or_I, qubit_index) for one herald record.
    flips: tuple[_PauliInjection, ...]


@dataclass(frozen=True)
class _NoisyMeasStep:
    instruction: stim.CircuitInstruction
    lane: int
    pauli: str
    qubit: int


@dataclass(frozen=True)
class _RecordFlipStep:
    lane: int


_ReplayStep = _CircuitStep | _PauliStep | _HeraldStep | _NoisyMeasStep | _RecordFlipStep

_FAULT_BATCH_SIZE = 1024

_PAULI_MUL: dict[tuple[str, str], str] = {
    ("I", "I"): "I",
    ("I", "X"): "X",
    ("I", "Y"): "Y",
    ("I", "Z"): "Z",
    ("X", "I"): "X",
    ("X", "X"): "I",
    ("X", "Y"): "Z",
    ("X", "Z"): "Y",
    ("Y", "I"): "Y",
    ("Y", "X"): "Z",
    ("Y", "Y"): "I",
    ("Y", "Z"): "X",
    ("Z", "I"): "Z",
    ("Z", "X"): "Y",
    ("Z", "Y"): "X",
    ("Z", "Z"): "I",
}


def _reduce_pauli_targets(
    targets: list[stim.GateTarget],
) -> tuple[tuple[str, int], ...]:
    """Multiply repeated per-qubit Pauli factors (ignoring global phase)."""
    per_qubit: dict[int, str] = {}
    for t in targets:
        if t.is_combiner:
            continue
        pauli = _pauli_from_target(t)
        q = t.value
        per_qubit[q] = _PAULI_MUL[(per_qubit.get(q, "I"), pauli)]
    return tuple((pauli, q) for q, pauli in per_qubit.items() if pauli != "I")


def _xor_prob(p: float, q: float) -> float:
    return p + q - 2.0 * p * q


def _add_independent_error(
    merged: dict[_Symptom, float], symptom: _Symptom, prob: float
) -> None:
    if prob == 0.0 or (not symptom[0] and not symptom[1]):
        return
    merged[symptom] = _xor_prob(merged.get(symptom, 0.0), prob)


def _check_approximate_disjoint(
    gate_name: str,
    probs: tuple[float, ...],
    approximate_disjoint_errors: bool | float,
) -> None:
    if approximate_disjoint_errors is False:
        raise ValueError(
            f"Encountered the operation {gate_name} during error analysis, "
            "but this operation requires the `approximate_disjoint_errors` "
            "option to be enabled."
        )
    if not isinstance(approximate_disjoint_errors, bool):
        threshold = float(approximate_disjoint_errors)
        for p in probs:
            if p > threshold:
                raise ValueError(
                    f"{gate_name} has a probability argument ({p}) larger than "
                    f"the `approximate_disjoint_errors` threshold ({threshold})."
                )


def _exact_pauli_channel_1_probs(
    px: float, py: float, pz: float
) -> tuple[float, float, float] | None:
    """Convert disjoint (px, py, pz) into exact independent (qx, qy, qz) if feasible."""
    if sum(p > 0.0 for p in (px, py, pz)) <= 1:
        return (px, py, pz)

    lx = 1.0 - 2.0 * (py + pz)
    ly = 1.0 - 2.0 * (px + pz)
    lz = 1.0 - 2.0 * (px + py)
    eps = 1e-15
    if lx < -eps or ly < -eps or lz < -eps:
        return None

    zx = lx <= eps
    zy = ly <= eps
    zz = lz <= eps
    zero_count = int(zx) + int(zy) + int(zz)
    if zero_count == 3:
        # Exact fully depolarizing channel: PAULI_CHANNEL_1(0.25, 0.25, 0.25) == DEPOLARIZE1(0.75).
        cand = (0.5, 0.5, 0.5)
    elif zero_count == 2:
        # Two zero eigenvalues and one positive eigenvalue lambda > 0:
        # setting the corresponding axis rate to 0.5 and the other two symmetrically to
        # (1 - sqrt(lambda)) / 2 reproduces the exact disjoint distribution.
        if not zx:
            q = 0.5 * (1.0 - math.sqrt(min(1.0, lx)))
            cand = (0.5, q, q)
        elif not zy:
            q = 0.5 * (1.0 - math.sqrt(min(1.0, ly)))
            cand = (q, 0.5, q)
        else:
            q = 0.5 * (1.0 - math.sqrt(min(1.0, lz)))
            cand = (q, q, 0.5)
    elif lx <= 0.0 or ly <= 0.0 or lz <= 0.0:
        return None
    else:
        if ly * lz > lx + eps or lx * lz > ly + eps or lx * ly > lz + eps:
            return None

        rx = min(1.0, (ly * lz) / lx)
        ry = min(1.0, (lx * lz) / ly)
        rz = min(1.0, (lx * ly) / lz)
        cand = (
            0.5 * (1.0 - math.sqrt(rx)),
            0.5 * (1.0 - math.sqrt(ry)),
            0.5 * (1.0 - math.sqrt(rz)),
        )

    # Verify the candidate independent rates reproduce the disjoint distribution
    # within tight tolerance so clamping near-zero ratios cannot hide large errors.
    qx, qy, qz = cand
    bx, by, bz = 1.0 - qx, 1.0 - qy, 1.0 - qz
    pi = 1.0 - px - py - pz
    recon_i = bx * by * bz + qx * qy * qz
    recon_x = qx * by * bz + bx * qy * qz
    recon_y = bx * qy * bz + qx * by * qz
    recon_z = bx * by * qz + qx * qy * bz
    if (
        max(
            abs(recon_i - pi),
            abs(recon_x - px),
            abs(recon_y - py),
            abs(recon_z - pz),
        )
        > 1e-12
    ):
        return None
    return cand


def _split_mpp_products(
    targets: list[stim.GateTarget],
) -> list[list[stim.GateTarget]]:
    products: list[list[stim.GateTarget]] = []
    current: list[stim.GateTarget] = []
    for target in targets:
        if target.is_combiner or not current or current[-1].is_combiner:
            current.append(target)
        else:
            products.append(current)
            current = [target]
    if current:
        products.append(current)
    return products


def _pauli_from_target(target: stim.GateTarget) -> str:
    if target.is_x_target:
        return "X"
    if target.is_y_target:
        return "Y"
    if target.is_z_target:
        return "Z"
    raise ValueError(f"Expected Pauli target, got {target!r}")


def _compile_fault_plan(
    flat: stim.Circuit,
    approximate_disjoint_errors: bool | float,
) -> tuple[
    stim.Circuit,
    dict[int, set[int]],
    int,
    list[_ChannelSpec],
    list[_ReplayStep],
    int,
]:
    """Compile a flattened circuit into a noiseless detector circuit and replay plan."""
    noiseless_det_only = stim.Circuit()
    obs_records: dict[int, set[int]] = {}
    meas_count = 0
    channels: list[_ChannelSpec] = []
    steps: list[_ReplayStep] = []
    pending_circuit = stim.Circuit()
    lane = 0

    corr_remaining = 1.0
    corr_chain_probs: list[float] = []
    corr_chain_has_else = False

    def flush_circuit() -> None:
        nonlocal pending_circuit
        if len(pending_circuit):
            steps.append(_CircuitStep(pending_circuit))
            pending_circuit = stim.Circuit()

    def flush_corr_chain() -> None:
        nonlocal corr_chain_probs, corr_chain_has_else
        if corr_chain_has_else and sum(p > 0.0 for p in corr_chain_probs) >= 2:
            _check_approximate_disjoint(
                "ELSE_CORRELATED_ERROR",
                tuple(corr_chain_probs),
                approximate_disjoint_errors,
            )
        corr_chain_probs = []
        corr_chain_has_else = False

    for inst in flat:
        assert isinstance(inst, stim.CircuitInstruction)
        name = inst.name
        targets = inst.targets_copy()
        args = inst.gate_args_copy()

        if name == "OBSERVABLE_INCLUDE":
            assert len(args) == 1
            oid = int(args[0])
            rec_set = obs_records.setdefault(oid, set())
            for t in targets:
                if not t.is_measurement_record_target:
                    raise ValueError(
                        "OBSERVABLE_INCLUDE with Pauli targets is not supported "
                        "for non-deterministic observables in Tsim (only "
                        "measurement record targets like rec[-1] are supported). "
                        f"Got instruction {str(inst)!r}"
                    )
                abs_m = meas_count + t.value
                if abs_m in rec_set:
                    rec_set.remove(abs_m)
                else:
                    rec_set.add(abs_m)
            pending_circuit.append(inst)
            continue

        if name in ("I_ERROR", "II_ERROR"):
            continue

        if name in _SINGLE_PAULI_GATES:
            p = args[0]
            if p > 0.0:
                flush_circuit()
                pauli = _SINGLE_PAULI_GATES[name]
                injections: list[_PauliInjection] = []
                for t in targets:
                    channels.append(_ChannelSpec("independent", lane, (p,)))
                    injections.append((lane, pauli, t.value))
                    lane += 1
                steps.append(_PauliStep(tuple(injections)))
            continue

        if name == "DEPOLARIZE1":
            p = args[0]
            if p > 0.75:
                raise ValueError(
                    "Can't analyze over-mixing DEPOLARIZE1 errors (probability > 3/4)."
                )
            if p > 0.0:
                flush_circuit()
                injections = []
                for t in targets:
                    channels.append(_ChannelSpec("depolarize1", lane, (p,)))
                    q = t.value
                    for pauli in ("X", "Y", "Z"):
                        injections.append((lane, pauli, q))
                        lane += 1
                steps.append(_PauliStep(tuple(injections)))
            continue

        if name == "DEPOLARIZE2":
            p = args[0]
            if p > 15.0 / 16.0:
                raise ValueError(
                    "Can't analyze over-mixing DEPOLARIZE2 errors (probability > 15/16)."
                )
            if p > 0.0:
                flush_circuit()
                injections = []
                for i in range(0, len(targets), 2):
                    channels.append(_ChannelSpec("depolarize2", lane, (p,)))
                    q0, q1 = targets[i].value, targets[i + 1].value
                    for p0, p1 in _TWO_QUBIT_PAULIS:
                        if p0 != "I":
                            injections.append((lane, p0, q0))
                        if p1 != "I":
                            injections.append((lane, p1, q1))
                        lane += 1
                steps.append(_PauliStep(tuple(injections)))
            continue

        if name == "PAULI_CHANNEL_1":
            px, py, pz = args[0], args[1], args[2]
            exact = _exact_pauli_channel_1_probs(px, py, pz)
            if exact is None:
                _check_approximate_disjoint(
                    "PAULI_CHANNEL_1",
                    (px, py, pz),
                    approximate_disjoint_errors,
                )
            probs = exact if exact is not None else (px, py, pz)
            active = [
                (pauli, p)
                for pauli, p in zip(("X", "Y", "Z"), probs, strict=True)
                if p > 0.0
            ]
            if active:
                flush_circuit()
                injections = []
                active_probs = tuple(p for _, p in active)
                for t in targets:
                    q = t.value
                    if exact is not None:
                        for pauli, p in active:
                            channels.append(_ChannelSpec("independent", lane, (p,)))
                            injections.append((lane, pauli, q))
                            lane += 1
                    else:
                        channels.append(
                            _ChannelSpec("disjoint_sum", lane, active_probs)
                        )
                        for pauli, _ in active:
                            injections.append((lane, pauli, q))
                            lane += 1
                steps.append(_PauliStep(tuple(injections)))
            continue

        if name == "PAULI_CHANNEL_2":
            active_pairs = [
                (pair, p)
                for pair, p in zip(_TWO_QUBIT_PAULIS, args, strict=True)
                if p > 0.0
            ]
            if len(active_pairs) >= 2:
                _check_approximate_disjoint(
                    "PAULI_CHANNEL_2",
                    tuple(args),
                    approximate_disjoint_errors,
                )
            if active_pairs:
                flush_circuit()
                injections = []
                active_probs = tuple(p for _, p in active_pairs)
                kind: Literal["independent", "disjoint_sum"] = (
                    "independent" if len(active_pairs) == 1 else "disjoint_sum"
                )
                for i in range(0, len(targets), 2):
                    channels.append(_ChannelSpec(kind, lane, active_probs))
                    q0, q1 = targets[i].value, targets[i + 1].value
                    for (p0, p1), _ in active_pairs:
                        if p0 != "I":
                            injections.append((lane, p0, q0))
                        if p1 != "I":
                            injections.append((lane, p1, q1))
                        lane += 1
                steps.append(_PauliStep(tuple(injections)))
            continue

        if name in ("E", "CORRELATED_ERROR"):
            flush_corr_chain()
            p = args[0]
            corr_remaining = 1.0 - p
            corr_chain_probs = [p]
            corr_chain_has_else = False
            reduced = _reduce_pauli_targets(targets)
            if p > 0.0 and reduced:
                flush_circuit()
                channels.append(_ChannelSpec("independent", lane, (p,)))
                steps.append(
                    _PauliStep(tuple((lane, pauli, q) for pauli, q in reduced))
                )
                lane += 1
            continue

        if name == "ELSE_CORRELATED_ERROR":
            cond_p = args[0]
            uncond_p = corr_remaining * cond_p
            corr_remaining *= 1.0 - cond_p
            corr_chain_probs.append(uncond_p)
            corr_chain_has_else = True
            reduced = _reduce_pauli_targets(targets)
            if uncond_p > 0.0 and reduced:
                flush_circuit()
                channels.append(_ChannelSpec("independent", lane, (uncond_p,)))
                steps.append(
                    _PauliStep(tuple((lane, pauli, q) for pauli, q in reduced))
                )
                lane += 1
            continue

        if name == "HERALDED_ERASE":
            p = args[0]
            if targets:
                noiseless_det_only.append("MPAD", [0] * len(targets))
                meas_count += len(targets)
            if p > 0.0:
                _check_approximate_disjoint(
                    "HERALDED_ERASE", (p,), approximate_disjoint_errors
                )
            flush_circuit()
            q_prob = p / 4.0
            for t in targets:
                if p > 0.0:
                    channels.append(_ChannelSpec("disjoint_sum", lane, (q_prob,) * 4))
                    flips = tuple(
                        (lane + i, pauli, t.value)
                        for i, pauli in enumerate(("I", "X", "Y", "Z"))
                    )
                    lane += 4
                    steps.append(_HeraldStep(flips))
                else:
                    steps.append(_HeraldStep(()))
            continue

        if name == "HERALDED_PAULI_CHANNEL_1":
            if targets:
                noiseless_det_only.append("MPAD", [0] * len(targets))
                meas_count += len(targets)
            active_h = [
                (pauli, p)
                for pauli, p in zip(("I", "X", "Y", "Z"), args, strict=True)
                if p > 0.0
            ]
            if len(active_h) >= 2:
                _check_approximate_disjoint(
                    "HERALDED_PAULI_CHANNEL_1",
                    tuple(args),
                    approximate_disjoint_errors,
                )
            flush_circuit()
            active_probs = tuple(p for _, p in active_h)
            kind = "independent" if len(active_h) == 1 else "disjoint_sum"
            for t in targets:
                if active_h:
                    channels.append(_ChannelSpec(kind, lane, active_probs))
                    flips = tuple(
                        (lane + i, pauli, t.value)
                        for i, (pauli, _) in enumerate(active_h)
                    )
                    lane += len(active_h)
                    steps.append(_HeraldStep(flips))
                else:
                    steps.append(_HeraldStep(()))
            continue

        if name == "MPAD":
            noiseless_det_only.append("MPAD", targets)
            meas_count += len(targets)
            if args and args[0] > 0.0:
                flush_circuit()
                p = args[0]
                for _ in targets:
                    channels.append(_ChannelSpec("independent", lane, (p,)))
                    steps.append(_RecordFlipStep(lane))
                    lane += 1
            else:
                pending_circuit.append("MPAD", targets)
            continue

        if name in _SINGLE_QUBIT_MEAS_ANTICOMMUTE:
            noiseless_det_only.append(name, targets)
            meas_count += len(targets)
            if args and args[0] > 0.0:
                flush_circuit()
                p = args[0]
                pauli = _SINGLE_QUBIT_MEAS_ANTICOMMUTE[name]
                for t in targets:
                    channels.append(_ChannelSpec("independent", lane, (p,)))
                    steps.append(
                        _NoisyMeasStep(
                            stim.CircuitInstruction(name, [t]),
                            lane,
                            pauli,
                            t.value,
                        )
                    )
                    lane += 1
            else:
                pending_circuit.append(name, targets)
            continue

        if name in _PAIR_MEAS_ANTICOMMUTE:
            noiseless_det_only.append(name, targets)
            meas_count += len(targets) // 2
            if args and args[0] > 0.0:
                flush_circuit()
                p = args[0]
                pauli = _PAIR_MEAS_ANTICOMMUTE[name]
                for i in range(0, len(targets), 2):
                    t0, t1 = targets[i], targets[i + 1]
                    channels.append(_ChannelSpec("independent", lane, (p,)))
                    steps.append(
                        _NoisyMeasStep(
                            stim.CircuitInstruction(name, [t0, t1]),
                            lane,
                            pauli,
                            t0.value,
                        )
                    )
                    lane += 1
            else:
                pending_circuit.append(name, targets)
            continue

        if name == "MPP":
            noiseless_det_only.append(name, targets)
            products = _split_mpp_products(targets)
            meas_count += len(products)
            if args and args[0] > 0.0:
                flush_circuit()
                p = args[0]
                for product in products:
                    reduced = _reduce_pauli_targets(product)
                    channels.append(_ChannelSpec("independent", lane, (p,)))
                    if reduced:
                        first_pauli, first_qubit = reduced[0]
                        anti_pauli = "Z" if first_pauli == "X" else "X"
                        steps.append(
                            _NoisyMeasStep(
                                stim.CircuitInstruction("MPP", product),
                                lane,
                                anti_pauli,
                                first_qubit,
                            )
                        )
                    else:
                        # Cancelling/identity product (e.g. MPP(p) X0*X0) does not
                        # disturb any qubit; its readout error flips the record directly.
                        steps.append(_RecordFlipStep(lane))
                    lane += 1
            else:
                pending_circuit.append(name, targets)
            continue

        if stim.gate_data(name).is_noisy_gate:
            raise NotImplementedError(
                f"Unsupported noisy gate {name!r} in non-deterministic observable DEM analysis."
            )

        noiseless_det_only.append(name, targets, args)
        meas_count += inst.num_measurements
        pending_circuit.append(inst)

    flush_corr_chain()
    flush_circuit()
    return noiseless_det_only, obs_records, meas_count, channels, steps, lane


def _propagate_faults(
    num_qubits: int,
    steps: list[_ReplayStep],
    total_lanes: int,
    *,
    max_batch_size: int = _FAULT_BATCH_SIZE,
) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]]:
    """Propagate faults in bounded FlipSimulator lane batches.

    Capping the active ``FlipSimulator`` width bounds per-batch lane width
    (working memory also scales with circuit measurement, detector, and
    observable counts); returned per-lane symptom lists still scale with
    ``total_lanes``.
    """
    if total_lanes == 0:
        return [], []

    det_lists: list[list[int]] = [[] for _ in range(total_lanes)]
    obs_lists: list[list[int]] = [[] for _ in range(total_lanes)]

    for batch_start in range(0, total_lanes, max_batch_size):
        batch_end = min(total_lanes, batch_start + max_batch_size)
        batch_size = batch_end - batch_start
        sim = stim.FlipSimulator(
            batch_size=batch_size,
            disable_stabilizer_randomization=True,
            num_qubits=num_qubits,
        )

        for step in steps:
            if isinstance(step, _CircuitStep):
                sim.do(step.circuit)
            elif isinstance(step, _PauliStep):
                for lane_idx, pauli, qubit in step.injections:
                    if batch_start <= lane_idx < batch_end:
                        sim.set_pauli_flip(
                            pauli=pauli,
                            qubit_index=qubit,
                            instance_index=lane_idx - batch_start,
                        )
            elif isinstance(step, _HeraldStep):
                herald = np.zeros(batch_size, dtype=np.bool_)
                for lane_idx, pauli, qubit in step.flips:
                    if batch_start <= lane_idx < batch_end:
                        local_idx = lane_idx - batch_start
                        herald[local_idx] = True
                        if pauli != "I":
                            sim.set_pauli_flip(
                                pauli=pauli,
                                qubit_index=qubit,
                                instance_index=local_idx,
                            )
                sim.append_measurement_flips(herald)
            elif isinstance(step, _RecordFlipStep):
                flips = np.zeros(batch_size, dtype=np.bool_)
                if batch_start <= step.lane < batch_end:
                    flips[step.lane - batch_start] = True
                sim.append_measurement_flips(flips)
            else:
                in_batch = batch_start <= step.lane < batch_end
                local_idx = step.lane - batch_start
                if in_batch:
                    sim.set_pauli_flip(
                        pauli=step.pauli,
                        qubit_index=step.qubit,
                        instance_index=local_idx,
                    )
                sim.do(step.instruction)
                if in_batch:
                    sim.set_pauli_flip(
                        pauli="I",
                        qubit_index=step.qubit,
                        instance_index=local_idx,
                    )

        if sim.num_detectors:
            det_ids, lane_ids = np.nonzero(sim.get_detector_flips())
            for det_id, lane_id in zip(
                det_ids.tolist(), lane_ids.tolist(), strict=True
            ):
                det_lists[batch_start + lane_id].append(det_id)

        if sim.num_observables:
            obs_ids, lane_ids = np.nonzero(sim.get_observable_flips())
            for obs_id, lane_id in zip(
                obs_ids.tolist(), lane_ids.tolist(), strict=True
            ):
                obs_lists[batch_start + lane_id].append(obs_id)

    return (
        [tuple(ds) for ds in det_lists],
        [tuple(os) for os in obs_lists],
    )


def _dem_with_nondeterministic_observables(
    stim_circuit: stim.Circuit,
    *,
    approximate_disjoint_errors: bool | float = False,
) -> stim.DetectorErrorModel:
    """Compute exact DEM via forward fault propagation when observables are non-deterministic."""
    flat = stim_circuit.flattened()
    (
        noiseless_det_only,
        obs_records,
        meas_count,
        channels,
        steps,
        total_lanes,
    ) = _compile_fault_plan(
        flat,
        approximate_disjoint_errors=approximate_disjoint_errors,
    )
    obs_indices = set(obs_records)

    # Extract detector-affecting gauge mechanisms (preserving correlated observable
    # targets such as `H 0; M 0; DETECTOR rec[-1]; OBSERVABLE_INCLUDE(0) rec[-1]`)
    # by appending one temporary detector per logical observable to the noiseless
    # circuit, reducing its gauge basis over F_2, and dropping logical-only gauges.
    num_det = noiseless_det_only.num_detectors
    sorted_obs = sorted(obs_records)
    noiseless_with_obs = noiseless_det_only.copy()
    for oid in sorted_obs:
        recs = [
            stim.target_rec(abs_m - meas_count) for abs_m in sorted(obs_records[oid])
        ]
        noiseless_with_obs.append("DETECTOR", recs)

    base_dem = noiseless_with_obs.detector_error_model(
        allow_gauge_detectors=True,
        flatten_loops=True,
    )

    merged_errors: dict[_Symptom, float] = {}
    det_coords: dict[int, list[float]] = {}
    raw_gauges: list[tuple[set[int], set[int]]] = []
    for inst in base_dem.flattened():
        assert isinstance(inst, stim.DemInstruction)
        if inst.type == "error":
            dets_set: set[int] = set()
            obs_set: set[int] = set()
            for t in inst.targets_copy():
                if isinstance(t, stim.DemTarget) and t.is_relative_detector_id():
                    if t.val < num_det:
                        dets_set.add(t.val)
                    else:
                        obs_set.add(sorted_obs[t.val - num_det])
            raw_gauges.append((dets_set, obs_set))
        elif inst.type == "detector":
            coords = inst.args_copy()
            for t in inst.targets_copy():
                if (
                    isinstance(t, stim.DemTarget)
                    and t.is_relative_detector_id()
                    and t.val < num_det
                ):
                    det_coords[t.val] = coords

    # Reduce gauge rows over F_2 with detector pivots first, then observable pivots:
    # observable-only pivot rows reduce away independent observable randomness from
    # detector-affecting rows, and are then discarded so logical-only gauges are omitted.
    det_pivots: dict[int, tuple[set[int], set[int]]] = {}
    obs_pivots: dict[int, set[int]] = {}
    for dets_set, obs_set in raw_gauges:
        d_row = set(dets_set)
        o_row = set(obs_set)
        while d_row:
            pivot = min(d_row)
            if pivot not in det_pivots:
                det_pivots[pivot] = (d_row, o_row)
                break
            p_d, p_o = det_pivots[pivot]
            d_row ^= p_d
            o_row ^= p_o
        else:
            while o_row:
                opivot = min(o_row)
                if opivot not in obs_pivots:
                    obs_pivots[opivot] = o_row
                    break
                o_row ^= obs_pivots[opivot]

    # Complete detector-first RREF over F_2 using sparse column-to-row indices
    # so back-substitution touches only affected rows rather than scanning all
    # earlier rows quadratically.
    det_keys = sorted(det_pivots)
    det_col_to_rows: dict[int, list[int]] = {}
    for pivot, (d_row, _) in det_pivots.items():
        for d in d_row:
            if d != pivot and d in det_pivots:
                det_col_to_rows.setdefault(d, []).append(pivot)

    for dpivot in reversed(det_keys):
        affected = det_col_to_rows.get(dpivot)
        if not affected:
            continue
        d_piv, o_piv = det_pivots[dpivot]
        for earlier in affected:
            d_row, o_row = det_pivots[earlier]
            d_row ^= d_piv
            o_row ^= o_piv

    obs_keys = sorted(obs_pivots)
    obs_col_to_rows: dict[int, list[int]] = {}
    for opivot, o_piv in obs_pivots.items():
        for o in o_piv:
            if o != opivot and o in obs_pivots:
                obs_col_to_rows.setdefault(o, []).append(opivot)

    for opivot in reversed(obs_keys):
        affected = obs_col_to_rows.get(opivot)
        if not affected:
            continue
        o_piv = obs_pivots[opivot]
        for earlier in affected:
            obs_pivots[earlier] ^= o_piv

    for pivot in det_keys:
        d_row, o_row = det_pivots[pivot]
        if o_row and obs_pivots:
            for opivot in [op for op in o_row if op in obs_pivots]:
                o_row ^= obs_pivots[opivot]
        _add_independent_error(
            merged_errors,
            (tuple(sorted(d_row)), tuple(sorted(o_row))),
            0.5,
        )

    det_flips, obs_flips = _propagate_faults(flat.num_qubits, steps, total_lanes)

    for ch in channels:
        if ch.kind == "independent":
            _add_independent_error(
                merged_errors,
                (det_flips[ch.start_lane], obs_flips[ch.start_lane]),
                ch.probs[0],
            )
        elif ch.kind == "depolarize1":
            p = ch.probs[0]
            distinct = {
                (det_flips[ch.start_lane + i], obs_flips[ch.start_lane + i])
                for i in range(3)
            }
            distinct.discard(((), ()))
            if len(distinct) == 1:
                _add_independent_error(
                    merged_errors, next(iter(distinct)), 2.0 * p / 3.0
                )
            elif len(distinct) == 3:
                q = 0.5 * (1.0 - math.sqrt(1.0 - 4.0 * p / 3.0))
                for sym in distinct:
                    _add_independent_error(merged_errors, sym, q)
        elif ch.kind == "depolarize2":
            p = ch.probs[0]
            distinct = {
                (det_flips[ch.start_lane + i], obs_flips[ch.start_lane + i])
                for i in range(15)
            }
            distinct.discard(((), ()))
            n = len(distinct)
            if n > 0:
                # Image of F_2^4 under a linear map has size 2^k, so n = 2^k - 1.
                k = (n + 1).bit_length() - 1
                if (1 << k) - 1 != n:
                    raise ValueError(
                        f"Unexpected DEPOLARIZE2 distinct symptom count: {n}"
                    )
                q = 0.5 * (1.0 - (1.0 - 16.0 * p / 15.0) ** (1.0 / (1 << (k - 1))))
                for sym in distinct:
                    _add_independent_error(merged_errors, sym, q)
        elif ch.kind == "disjoint_sum":
            grouped: dict[_Symptom, float] = defaultdict(float)
            for offset, p in enumerate(ch.probs):
                sym = (
                    det_flips[ch.start_lane + offset],
                    obs_flips[ch.start_lane + offset],
                )
                if sym[0] or sym[1]:
                    grouped[sym] += p
            for sym, total_p in grouped.items():
                _add_independent_error(merged_errors, sym, total_p)

    new_dem = stim.DetectorErrorModel()
    mentioned_dets: set[int] = set()
    mentioned_obs: set[int] = set()

    def _dem_sort_key(item: tuple[_Symptom, float]) -> tuple[tuple[int, int], ...]:
        dets, obs = item[0]
        return tuple((0, d) for d in dets) + tuple((1, o) for o in obs)

    for (dets, obs), prob in sorted(merged_errors.items(), key=_dem_sort_key):
        if prob == 0.0:
            continue
        targets: list[object] = [
            *(stim.target_relative_detector_id(d) for d in dets),
            *(stim.target_logical_observable_id(o) for o in obs),
        ]
        new_dem.append("error", [prob], targets)
        mentioned_dets.update(dets)
        mentioned_obs.update(obs)

    for d in range(stim_circuit.num_detectors):
        coords = det_coords.get(d, [])
        if coords or d not in mentioned_dets:
            new_dem.append("detector", coords, [stim.target_relative_detector_id(d)])

    for o in sorted(obs_indices):
        if o not in mentioned_obs:
            new_dem.append(
                "logical_observable", [], [stim.target_logical_observable_id(o)]
            )

    return new_dem


def get_detector_error_model(
    stim_circuit: stim.Circuit,
    *,
    allow_non_deterministic_observables: bool = True,
    decompose_errors: bool = False,
    flatten_loops: bool = False,
    allow_gauge_detectors: bool = False,
    approximate_disjoint_errors: bool | float = False,
    ignore_decomposition_failures: bool = False,
    block_decomposition_from_introducing_remnant_edges: bool = False,
) -> stim.DetectorErrorModel:
    """Return a stim.DetectorErrorModel describing the error processes in the circuit.

    Unlike `stim.Circuit.detector_error_model()`, this function supports circuits with
    non-deterministic logical observables when `allow_non_deterministic_observables` is
    true (and `decompose_errors` is false). When Stim's native error analysis rejects
    the circuit due to non-deterministic observables, fault propagation is computed
    directly with `stim.FlipSimulator(disable_stabilizer_randomization=True)`, avoiding
    gauge elimination across observables and preserving untouched or distance-1
    non-deterministic observables.

    Args:
        stim_circuit: The Stim circuit to compute the detector error model for.
        allow_non_deterministic_observables: Defaults to true. When set to true (and
            `decompose_errors` is false), circuits with non-deterministic observables
            are supported by forward fault propagation with `stim.FlipSimulator` rather
            than failing or eliminating observable gauges.
        decompose_errors: Defaults to false. When set to true, the error analysis attempts to decompose the
            components of composite error mechanisms (such as depolarization errors) into simpler errors, and
            suggest this decomposition via `stim.target_separator()` between the components. For example, in an
            XZ surface code, single qubit depolarization has a Y error term which can be decomposed into simpler
            X and Z error terms. Decomposition fails (causing this method to throw) if it's not possible to
            decompose large errors into simple errors that affect at most two detectors.
            Decomposition keeps the logical observables as observables, as Stim does, so it requires them
            to be deterministic: Stim raises a ValueError otherwise, even when
            allow_non_deterministic_observables is set to true.
        flatten_loops: Defaults to false. When set to true, the output will not contain any `repeat` blocks.
            When set to false, the error analysis watches for loops in the circuit reaching a periodic steady
            state with respect to the detectors being introduced, the error mechanisms that affect them, and the
            locations of the logical observables. When it identifies such a steady state, it outputs a repeat
            block. This is massively more efficient than flattening for circuits that contain loops, but creates
            a more complex output.

            When the circuit contains non-deterministic observables, loops are flattened.
        allow_gauge_detectors: Defaults to false. When set to false and
            `allow_non_deterministic_observables` is false (or `decompose_errors` is
            true), the error analysis verifies that detectors in the circuit are
            deterministic under noiseless execution. When `allow_non_deterministic_observables`
            is true (and `decompose_errors` is false), gauge detectors are allowed.
        approximate_disjoint_errors: Defaults to false. When set to false, composite error mechanisms with
            disjoint components (such as `PAULI_CHANNEL_1(0.1, 0.2, 0.0)`) can cause the error analysis to throw
            exceptions (because detector error models can only contain independent error mechanisms). When set
            to true, the probabilities of the disjoint cases are instead assumed to be independent
            probabilities. For example, a ``PAULI_CHANNEL_1(0.1, 0.2, 0.0)` becomes equivalent to an
            `X_ERROR(0.1)` followed by a `Z_ERROR(0.2)`. This assumption is an approximation, but it is a good
            approximation for small probabilities.

            This argument can also be set to a probability between 0 and 1, setting a threshold below which the
            approximation is acceptable. Any error mechanisms that have a component probability above the
            threshold will cause an exception to be thrown.
        ignore_decomposition_failures: Defaults to False.
            When this is set to True, circuit errors that fail to decompose into graphlike
            detector error model errors no longer cause the conversion process to abort.
            Instead, the undecomposed error is inserted into the output. Whatever tool
            the detector error model is then given to is responsible for dealing with the
            undecomposed errors (e.g. a tool may choose to simply ignore them).

            Irrelevant unless decompose_errors=True.
        block_decomposition_from_introducing_remnant_edges: Defaults to False.
            Requires that both A B and C D be present elsewhere in the detector error model
            in order to decompose A B C D into A B ^ C D. Normally, only one of A B or C D
            needs to appear to allow this decomposition.

            Remnant edges can be a useful feature for ensuring decomposition succeeds, but
            they can also reduce the effective code distance by giving the decoder single
            edges that actually represent multiple errors in the circuit (resulting in the
            decoder making misinformed choices when decoding).

            Irrelevant unless decompose_errors=True.

    """
    # Decomposition keeps the observables as observables: as detectors, they would
    # count towards the two-symptom limit, and `D0 D1 L0` could no longer be graphlike.
    if not allow_non_deterministic_observables or decompose_errors:
        return stim_circuit.detector_error_model(
            allow_gauge_detectors=allow_gauge_detectors,
            decompose_errors=decompose_errors,
            flatten_loops=flatten_loops,
            approximate_disjoint_errors=approximate_disjoint_errors,
            ignore_decomposition_failures=ignore_decomposition_failures,
            block_decomposition_from_introducing_remnant_edges=block_decomposition_from_introducing_remnant_edges,
        )

    # Fast path: if all observables are deterministic, Stim's native error analyzer
    # succeeds directly (preserving repeat blocks and coordinates without overhead).
    try:
        return stim_circuit.detector_error_model(
            allow_gauge_detectors=True,
            decompose_errors=False,
            flatten_loops=flatten_loops,
            approximate_disjoint_errors=approximate_disjoint_errors,
            ignore_decomposition_failures=ignore_decomposition_failures,
            block_decomposition_from_introducing_remnant_edges=block_decomposition_from_introducing_remnant_edges,
        )
    except ValueError as err:
        if "non-deterministic observable" not in str(err).lower():
            raise

    return _dem_with_nondeterministic_observables(
        stim_circuit,
        approximate_disjoint_errors=approximate_disjoint_errors,
    )
