import sys
import weakref
from test.helpers.statevector import CIRCUITS, shot_sampler

import numpy as np
import pytest

import tsim.statevector.shared as shared
import tsim.statevector.shots as shots_module
from tsim.circuit import Circuit
from tsim.noise.channels import _BLOCK_SHOTS
from tsim.statevector.shots import bool_outputs, packed_outputs

# NOTE: flipped direct detectors and observables, unflipped ones, and two T
# components, so that the outputs are reordered.
DIRECT_FLIPS = """
R 0 1 2 3 4 5
H 0
T 0
H 0
X_ERROR(0.3) 1
X 2
X_ERROR(0.2) 2
M 2
DETECTOR rec[-1]
M 0 1
DETECTOR rec[-2]
DETECTOR rec[-1]
X 3
X_ERROR(0.1) 3
M 3
OBSERVABLE_INCLUDE(0) rec[-1]
X_ERROR(0.4) 4
M 4
OBSERVABLE_INCLUDE(1) rec[-1]
H 5
T 5
H 5
M 5
OBSERVABLE_INCLUDE(2) rec[-1]
"""


def _bits(words):
    return np.unpackbits(words.view(np.uint8), axis=1, bitorder="little").astype(bool)


@pytest.mark.parametrize("rows", [1, 300, 9_000])
@pytest.mark.parametrize("name", [*sorted(CIRCUITS), "direct_flips"])
def test_noise_writes_each_outputs_f_part_and_each_key(name, rows):
    text = DIRECT_FLIPS if name == "direct_flips" else CIRCUITS[name]
    sampler = Circuit(text).compile_detector_sampler(seed=1)
    program, layout = sampler._program, shot_sampler(sampler).layout
    if name == "direct_flips":
        assert program.direct_flips.any()
        assert program.output_reindex is not None
    channels = sampler._channel_sampler
    seeds = channels.block_seeds(rows)
    f = channels.sample(rows, seeds).astype(np.uint8)
    words = np.empty((rows, layout.num_words), dtype=np.uint64)
    channels.sample_words(words, layout.noise, seeds)
    bits = _bits(words)

    expected = np.zeros((rows, program.num_outputs), dtype=bool)
    for position, column in enumerate(program.direct_f_indices):
        if column >= 0:
            expected[:, program.output_order[position]] = f[:, column] != 0
    for component, key, key_word in zip(
        layout.components, layout.keys, layout.key_starts, strict=True
    ):
        tape = component.tape
        f_bits = f[:, list(tape.f_selection)]
        output_bits = tape.output_row[:, : len(tape.f_selection)].astype(np.uint8)
        f_parts = (f_bits @ output_bits.T) % 2 == 1
        expected[:, list(component.output_indices)] = f_parts
        keys = (f_bits @ key.rows.T.astype(np.uint8)) % 2 == 1
        np.testing.assert_array_equal(
            bits[:, 64 * key_word : 64 * key_word + len(key.rows)], keys
        )
    np.testing.assert_array_equal(bits[:, : program.num_outputs], expected)
    # NOTE: the bits past the outputs in their words stay zero.
    assert not bits[:, program.num_outputs : 64 * layout.output_words].any()


def test_unpacked_and_packed_outputs_match_packbits():
    rng = np.random.default_rng(4)
    num_outputs = 75
    bits = rng.random((50, 128)) < 0.5
    bits[:, num_outputs:] = False
    words = np.ascontiguousarray(shared.pack_bits(bits, 2))
    columns = np.array([70, 3, 3, 74, 0])
    np.testing.assert_array_equal(bool_outputs(words, columns), bits[:, columns])
    for count in (0, 1, 8, 13, 64, 75):
        expected = np.packbits(bits[:, :count], axis=1, bitorder="little")
        np.testing.assert_array_equal(
            packed_outputs(words, count, num_outputs), expected
        )
    # NOTE: a leading run of outputs ends in a masked copy, so the words keep theirs.
    np.testing.assert_array_equal(_bits(words)[:, :128], bits)


# NOTE: two T components: a detector on one, an observable on the other.
TWO_T_COMPONENTS = """
R 0 1
H 0 1
T 0 1
H 0 1
M 0 1
DETECTOR rec[-2]
OBSERVABLE_INCLUDE(0) rec[-1]
"""


def test_a_reference_sample_leaves_the_samples_of_a_seed_alone():
    def sample(reference):
        sampler = Circuit(TWO_T_COMPONENTS).compile_detector_sampler(seed=3)
        return sampler.sample(
            2000, append_observables=True, use_detector_reference_sample=reference
        )

    np.testing.assert_array_equal(sample(False)[:, 1], sample(True)[:, 1])


@pytest.mark.parametrize(
    "per_shot, budget, shots, expected",
    [
        # NOTE: one lane fits but not ten, so the one-shot chunks run one at a time.
        (3 * 2**30, 4 * 2**30, 10, (1, 1)),
        # NOTE: the call fits in one chunk, which then runs alone.
        (50 * 2**20, 2 * 2**30, 8, (256, 1)),
        (50 * 2**20, 8 * 2**30, 64, (256, 1)),
        # NOTE: otherwise a chunk per thread, as small as the memory needs.
        (50 * 2**20, 2 * 2**30, 64, (4, 10)),
        (3 * 2**20, 4 * 2**30, 262_144, (136, 10)),
        (1000, 2**40, 262_144, (26_215, 10)),
        (1000, 2**40, 1000, (256, 4)),
    ],
)
def test_the_chunks_that_run_at_once_fit_in_memory(
    per_shot, budget, shots, expected, monkeypatch
):
    sampler = shot_sampler(Circuit(TWO_T_COMPONENTS).compile_detector_sampler(seed=1))
    monkeypatch.setattr(shots_module, "memory_budget", lambda: budget)
    monkeypatch.setattr(sampler, "bytes_per_shot", lambda: per_shot)
    assert sampler._schedule(shots, None, 10) == expected


def test_the_memory_estimate_holds_every_lane_symbol():
    text = "R 0 1\nH 0 1\n" + "T 0\nT 1\nMPP X0*X1\n" * 300
    sampler = shot_sampler(Circuit(text).compile_sampler(seed=1))
    program = max(sampler.plan(None).programs, key=lambda p: p.lane_words)
    assert program.lane_words >= 4
    amplitudes = 3 * 16 * 2**program.width
    assert sampler.bytes_per_shot() >= amplitudes + 2 * 8 * program.lane_words


@pytest.mark.parametrize("postselect", [False, True])
@pytest.mark.parametrize("bit_packed", [False, True])
def test_calls_whose_words_do_not_fit_run_in_parts_of_the_same_samples(
    bit_packed, postselect, monkeypatch
):
    shots = 3 * _BLOCK_SHOTS + 5

    def sample():
        sampler = Circuit(DIRECT_FLIPS).compile_detector_sampler(seed=9)
        mask = np.ones(sampler._num_detectors, bool) if postselect else None
        return sampler, lambda: sampler.sample(
            shots,
            bit_packed=bit_packed,
            separate_observables=True,
            postselection_mask=mask,
        )

    _, whole = sample()
    expected = whole()
    sampler, parted = sample()
    executor = shot_sampler(sampler)
    budget = 2 * 8 * executor.layout.num_words * _BLOCK_SHOTS
    monkeypatch.setattr(shots_module, "memory_budget", lambda: budget)
    starts = []
    sample_part = executor._sample_part

    def spy(start, *args):
        starts.append(start)
        return sample_part(start, *args)

    monkeypatch.setattr(executor, "_sample_part", spy)
    for got, want in zip(parted(), expected, strict=True):
        np.testing.assert_array_equal(got, want)
    assert starts == [0, _BLOCK_SHOTS, 2 * _BLOCK_SHOTS, 3 * _BLOCK_SHOTS]


def _brickwork(width: int, layers: int) -> str:
    rng = np.random.default_rng(0)
    lines = ["R " + " ".join(map(str, range(width)))]
    for layer in range(layers):
        for q in range(width):
            a, b, c = rng.random(3)
            lines.append(f"U3({a:.3f}, {b:.3f}, {c:.3f}) {q}")
        lines += [f"CNOT {q} {q + 1}" for q in range(layer % 2, width - 1, 2)]
    lines.append("M " + " ".join(map(str, range(width))))
    lines += [f"DETECTOR rec[-{q + 1}]" for q in range(width)]
    return "\n".join(lines)


def test_a_wide_components_small_call_fills_every_thread():
    sampler = shot_sampler(Circuit(_brickwork(12, 15)).compile_detector_sampler(seed=1))
    assert max(c.width for c in sampler.layout.components) == 12
    shots = shots_module.MIN_CHUNK_SHOTS + 1
    assert sampler._schedule(shots, None, 10) == (26, 10)
    assert sampler._schedule(10, None, 10) == (16, 1)
    # NOTE: a narrow component's chunks keep their least size.
    narrow = shot_sampler(Circuit(TWO_T_COMPONENTS).compile_detector_sampler(seed=1))
    assert narrow._schedule(shots, None, 10) == (256, 2)


@pytest.mark.parametrize("mask", [False, True])
def test_an_empty_call_leaves_the_next_samples_alone(mask):
    def sampler():
        return Circuit(TWO_T_COMPONENTS).compile_detector_sampler(seed=5)

    def sample(s, shots):
        m = np.ones(s._num_detectors, bool) if mask else None
        return s.sample(shots, append_observables=True, postselection_mask=m)

    fresh, used = sampler(), sampler()
    assert sample(used, 0).shape == (0, 2)
    np.testing.assert_array_equal(sample(used, 3000), sample(fresh, 3000))


# NOTE: two components whose noise gives them key words.
KEYED_COMPONENTS = "R 0 1\n" + "".join(
    f"H {q}\nT {q}\nX_ERROR(0.1) {q}\nT {q}\nH {q}\nM {q}\nDETECTOR rec[-1]\n"
    for q in (0, 1)
)


def test_packed_outputs_do_not_keep_the_component_keys_alive():
    sampler = Circuit(KEYED_COMPONENTS).compile_detector_sampler(seed=1)
    layout = shot_sampler(sampler).layout
    assert layout.num_words > layout.output_words
    packed = sampler.sample(1000, bit_packed=True)
    expected = np.packbits(sampler.sample(1000), axis=1, bitorder="little")
    assert packed.base is None or packed.base.nbytes == packed.nbytes
    assert packed.shape == expected.shape


def test_a_big_endian_host_is_rejected(monkeypatch):
    monkeypatch.setattr(sys, "byteorder", "big")
    with pytest.raises(NotImplementedError, match="little-endian"):
        Circuit(DIRECT_FLIPS).compile_detector_sampler(seed=0)


def _kept_rows(words, keep, size):
    """The rows ``keep`` flags, and each run of ``size`` rows' count of them."""
    counts = np.add.reduceat(keep.astype(np.int64), np.arange(0, len(keep), size))
    return words[keep], counts


@pytest.mark.parametrize("width", [1, 3])
@pytest.mark.parametrize("acceptance", [0.0, 0.1, 0.9, 1.0])
def test_copy_kept_copies_the_kept_rows_in_order(width, acceptance):
    rng = np.random.default_rng(int(10 * acceptance) + width)
    size = 64
    words = rng.integers(0, 2**63, size=(1000, width), dtype=np.uint64)
    keep = rng.random(len(words)) < acceptance
    expected, kept = _kept_rows(words, keep, size)
    starts = np.concatenate([[0], np.cumsum(kept)[:-1]]).astype(np.int64)
    out = np.full((len(expected), width), 7, dtype=np.uint64)
    for work in (0, 1 << 30):
        shots_module._copy_kept(work, words, keep, size, kept, starts, out)
        np.testing.assert_array_equal(out, expected)


def test_join_moves_each_runs_front_rows_together():
    rng = np.random.default_rng(3)
    size, width = 50, 4
    words = rng.integers(0, 2**63, size=(170, width), dtype=np.uint64)
    kept = np.array([0, 50, 7, 13], dtype=np.int64)
    runs = [words[i * size : i * size + k].copy() for i, k in enumerate(kept)]
    filled = shots_module._join(words, kept, size, width)
    assert filled == kept.sum()
    np.testing.assert_array_equal(words[:filled], np.vstack(runs))


def test_compact_keeps_the_alive_rows_in_order():
    rng = np.random.default_rng(4)
    rows = rng.integers(0, 2**63, size=(300, 3), dtype=np.uint64)
    alive = rng.random(len(rows)) < 0.4
    expected = rows[alive][:, :2].copy()
    kept = shots_module._compact(rows, alive, 2)
    assert kept == alive.sum()
    np.testing.assert_array_equal(rows[:kept, :2], expected)


REPETITION = """
R 0 1 2 3 4
X_ERROR(0.05) 0 1 2 3 4
CNOT 0 1 1 2 2 3 3 4
M 0 1 2 3 4
DETECTOR rec[-1] rec[-2]
DETECTOR rec[-2] rec[-3]
DETECTOR rec[-3] rec[-4]
X 4
M 4
DETECTOR rec[-1]
OBSERVABLE_INCLUDE(0) rec[-2]
"""


@pytest.mark.parametrize("bit_packed", [False, True])
def test_screened_calls_match_whatever_the_scratch_held(monkeypatch, bit_packed):
    """Scratch reuse across shrinking and growing calls leaves the samples alone."""
    circuit = Circuit(REPETITION)
    mask = np.array([True, True, False, False])
    calls = [5000, 1, 9000, 4096, 0, 12345, 3]

    def run():
        sampler = circuit.compile_detector_sampler(seed=5)
        return [
            sampler.sample(n, postselection_mask=mask, bit_packed=bit_packed)
            for n in calls
        ]

    reused = run()
    assert 0 < len(reused[0]) < calls[0]
    monkeypatch.setattr(shots_module, "MAX_SCRATCH_BYTES", 0)
    fresh = run()
    for a, b in zip(reused, fresh, strict=True):
        np.testing.assert_array_equal(a, b)
    rows = (
        reused[0]
        if not bit_packed
        else np.unpackbits(reused[0], axis=1, bitorder="little")
    )
    assert not rows[:, :2].any()


def test_a_sampler_pickles_after_a_screened_call():
    import pickle

    circuit = Circuit(REPETITION)
    mask = np.array([True, True, True, False])
    sampler = circuit.compile_detector_sampler(seed=6)
    sampler.sample(100, postselection_mask=mask)
    assert shot_sampler(sampler)._scratch is not None
    copy = pickle.loads(pickle.dumps(sampler))  # noqa: S301 (a trusted round trip)
    expected = sampler.sample(500, postselection_mask=mask)
    assert 0 < len(expected) < 500
    np.testing.assert_array_equal(copy.sample(500, postselection_mask=mask), expected)


def _mountinfo_escape(path) -> str:
    text = str(path)
    for char, esc in (
        ("\\", "\\134"),
        (" ", "\\040"),
        ("\t", "\\011"),
        ("\n", "\\012"),
    ):
        text = text.replace(char, esc)
    return text


def _configure_fake_cgroup(
    monkeypatch,
    tmp_path,
    proc_lines: str,
    host_available: int,
    mountinfo_lines: str | None = None,
):
    from types import SimpleNamespace

    proc_cgroup = tmp_path / "proc_self_cgroup"
    proc_mountinfo = tmp_path / "proc_self_mountinfo"
    cgroup_root = tmp_path / "sys_fs_cgroup"
    proc_cgroup.write_text(proc_lines, encoding="utf-8")
    if mountinfo_lines is not None:
        proc_mountinfo.write_text(mountinfo_lines, encoding="utf-8")
    elif proc_mountinfo.exists():
        proc_mountinfo.unlink()
    cgroup_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(shots_module.sys, "platform", "linux")
    monkeypatch.setattr(
        shots_module.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=host_available),
    )
    monkeypatch.setattr(shots_module, "_PROC_CGROUP", proc_cgroup, raising=False)
    monkeypatch.setattr(shots_module, "_PROC_MOUNTINFO", proc_mountinfo, raising=False)
    monkeypatch.setattr(shots_module, "_CGROUP_ROOT", cgroup_root, raising=False)
    return cgroup_root


def test_memory_budget_respects_cgroup_v2_leaf_and_ancestor_limits(
    monkeypatch, tmp_path
):
    host_avail = 64 * 2**30
    root = _configure_fake_cgroup(
        monkeypatch,
        tmp_path,
        "0::/user.slice/user-1000.slice/job.scope\n",
        host_avail,
    )
    parent = root / "user.slice" / "user-1000.slice"
    leaf = parent / "job.scope"
    leaf.mkdir(parents=True)

    # Ancestor sets a 2 GiB cap (512 MiB used -> 1.5 GiB left), leaf is "max".
    (root / "cgroup.controllers").write_text("cpu memory\n", encoding="utf-8")
    (parent / "memory.max").write_text(f"{2 * 2**30}\n", encoding="utf-8")
    (parent / "memory.current").write_text(f"{512 * 2**20}\n", encoding="utf-8")
    (leaf / "memory.max").write_text("max\n", encoding="utf-8")
    (leaf / "memory.current").write_text(f"{128 * 2**20}\n", encoding="utf-8")
    assert shots_module.memory_budget() == (2 * 2**30 - 512 * 2**20) // 2

    # Tighter leaf cap (600 MiB max, 88 MiB used -> 512 MiB left -> 256 MiB budget) wins.
    (leaf / "memory.max").write_text(f"{600 * 2**20}\n", encoding="utf-8")
    (leaf / "memory.current").write_text(f"{88 * 2**20}\n", encoding="utf-8")
    assert shots_module.memory_budget() == 256 * 2**20

    # Host free memory still bounds the budget when tighter than the cgroup headroom.
    _configure_fake_cgroup(
        monkeypatch,
        tmp_path,
        "0::/user.slice/user-1000.slice/job.scope\n",
        200 * 2**20,
    )
    assert shots_module.memory_budget() == 100 * 2**20

    # Usage at or above memory.max clamps remaining budget to 0 rather than negative.
    _configure_fake_cgroup(
        monkeypatch,
        tmp_path,
        "0::/user.slice/user-1000.slice/job.scope\n",
        host_avail,
    )
    (leaf / "memory.current").write_text(f"{700 * 2**20}\n", encoding="utf-8")
    assert shots_module.memory_budget() == 0


def test_memory_budget_credits_reclaimable_cgroup_inactive_file_cache(
    monkeypatch, tmp_path
):
    host_avail = 64 * 2**30
    v2_dir = tmp_path / "v2"
    v2_dir.mkdir()
    root = _configure_fake_cgroup(monkeypatch, v2_dir, "0::/\n", host_avail)
    (root / "memory.max").write_text(f"{512 * 2**20}\n", encoding="utf-8")
    (root / "memory.current").write_text(f"{512 * 2**20}\n", encoding="utf-8")
    # Only inactive_file is credited; shmem/active_file inside "file" are not.
    (root / "memory.stat").write_text(
        f"anon {128 * 2**20}\n"
        f"file {384 * 2**20}\n"
        f"shmem {64 * 2**20}\n"
        f"inactive_file {320 * 2**20}\n",
        encoding="utf-8",
    )
    assert shots_module.memory_budget() == (320 * 2**20) // 2

    # Pure anonymous usage with zero inactive_file still yields 0 budget.
    (root / "memory.stat").write_text(
        f"anon {512 * 2**20}\nfile 0\ninactive_file 0\n",
        encoding="utf-8",
    )
    assert shots_module.memory_budget() == 0

    # Cgroup v1 credits total_inactive_file (falling back to inactive_file if > usage).
    v1_dir = tmp_path / "v1"
    v1_dir.mkdir()
    v1_root = _configure_fake_cgroup(monkeypatch, v1_dir, "6:memory:/job\n", host_avail)
    mem_dir = v1_root / "memory" / "job"
    mem_dir.mkdir(parents=True)
    (mem_dir / "memory.limit_in_bytes").write_text(f"{512 * 2**20}\n", encoding="utf-8")
    (mem_dir / "memory.usage_in_bytes").write_text(f"{500 * 2**20}\n", encoding="utf-8")
    (mem_dir / "memory.stat").write_text(
        f"cache {380 * 2**20}\n"
        f"inactive_file {200 * 2**20}\n"
        f"total_inactive_file {300 * 2**20}\n",
        encoding="utf-8",
    )
    assert shots_module.memory_budget() == ((512 - (500 - 300)) * 2**20) // 2

    # If total_inactive_file exceeds local usage, fall back to local inactive_file.
    (mem_dir / "memory.stat").write_text(
        f"cache {380 * 2**20}\n"
        f"inactive_file {200 * 2**20}\n"
        f"total_inactive_file {600 * 2**20}\n",
        encoding="utf-8",
    )
    assert shots_module.memory_budget() == ((512 - (500 - 200)) * 2**20) // 2

    # When memory.use_hierarchy is 0, credit only local inactive_file and ignore
    # non-hierarchical parent limits.
    parent_v1 = v1_root / "memory"
    (parent_v1 / "memory.use_hierarchy").write_text("0\n", encoding="utf-8")
    (parent_v1 / "memory.limit_in_bytes").write_text(
        f"{256 * 2**20}\n", encoding="utf-8"
    )
    (mem_dir / "memory.use_hierarchy").write_text("0\n", encoding="utf-8")
    (mem_dir / "memory.stat").write_text(
        f"cache {380 * 2**20}\n"
        f"inactive_file 0\n"
        f"total_inactive_file {300 * 2**20}\n",
        encoding="utf-8",
    )
    assert shots_module.memory_budget() == ((512 - 500) * 2**20) // 2


def test_memory_budget_respects_cgroup_v2_container_root_and_bind_mount(
    monkeypatch, tmp_path
):
    # Namespaced container root (0::/), mountinfo bind-mounted container root, and
    # mountinfo-absent ancestor-walk fallback.
    cases = (
        ("ns", "0::/\n", "/"),
        ("bind", "0::/docker/0123456789abcdef\n", "/docker/0123456789abcdef"),
        ("no_mountinfo", "0::/docker/0123456789abcdef\n", None),
    )
    for name, proc_line, mount_root in cases:
        sub = tmp_path / name
        sub.mkdir()
        cg_root = sub / "sys_fs_cgroup"
        escaped = _mountinfo_escape(cg_root)
        mountinfo = (
            f"29 28 0:27 {mount_root} {escaped} rw - cgroup2  rw\n"
            if mount_root is not None
            else None
        )
        root = _configure_fake_cgroup(
            monkeypatch, sub, proc_line, 64 * 2**30, mountinfo_lines=mountinfo
        )
        (root / "memory.max").write_text(f"{1024 * 2**20}\n", encoding="utf-8")
        (root / "memory.current").write_text(f"{256 * 2**20}\n", encoding="utf-8")
        assert shots_module.memory_budget() == (768 * 2**20) // 2


def test_memory_budget_resolves_mountinfo_subcgroups_and_comounted_v1(
    monkeypatch, tmp_path
):
    host_avail = 64 * 2**30
    # 1. --cgroupns=host container bind-mounted at /sys/fs/cgroup (path with space to
    # exercise octal unescaping and out-of-line-order move_mount parent_id stacking),
    # plus a chronological child sub-mount mounted after it.
    v2_sub = tmp_path / "mount v2"
    v2_sub.mkdir()
    v2_root = v2_sub / "sys_fs_cgroup"
    escaped_v2 = _mountinfo_escape(v2_root)
    v2_mountinfo = (
        f"20 29 0:27 /docker/012345 {escaped_v2} rw,nosuid - cgroup2  rw\n"
        f"29 28 0:27 / {escaped_v2} rw,nosuid - cgroup2 cgroup2 rw\n"
        f"30 20 0:27 /other/sandbox {escaped_v2}/sandbox rw - cgroup2 cgroup2 rw\n"
    )
    _configure_fake_cgroup(
        monkeypatch,
        v2_sub,
        "0::/docker/012345/job.scope\n",
        host_avail,
        mountinfo_lines=v2_mountinfo,
    )
    sandbox = v2_root / "sandbox"
    sandbox.mkdir(parents=True)
    (sandbox / "memory.max").write_text(f"{64 * 2**20}\n", encoding="utf-8")
    (v2_root / "memory.max").write_text("max\n", encoding="utf-8")
    scope = v2_root / "job.scope"
    scope.mkdir(parents=True)
    (scope / "memory.max").write_text(f"{512 * 2**20}\n", encoding="utf-8")
    (scope / "memory.current").write_text(f"{128 * 2**20}\n", encoding="utf-8")
    assert shots_module.memory_budget() == ((512 - 128) * 2**20) // 2

    # Caller under /docker/012345/sandbox/inner skips the foreign overmount at /sandbox.
    _configure_fake_cgroup(
        monkeypatch,
        v2_sub,
        "0::/docker/012345/sandbox/inner\n",
        host_avail,
        mountinfo_lines=v2_mountinfo,
    )
    assert shots_module.memory_budget() == host_avail // 2

    # Overmounting cgroup_root with tmpfs must not fall back to shadowed files.
    _configure_fake_cgroup(
        monkeypatch,
        v2_sub,
        "0::/docker/012345/job.scope\n",
        host_avail,
        mountinfo_lines=(v2_mountinfo + f"40 20 0:55 / {escaped_v2} rw - tmpfs  rw\n"),
    )
    assert shots_module.memory_budget() == host_avail // 2

    # Descendant name collision (/sandbox bind-mounted at root with child /sandbox/sandbox)
    # must not cap a parent caller in 0::/sandbox or 0::/ by its child's limit.
    shadow_sub = tmp_path / "bind_shadow"
    shadow_sub.mkdir()
    shadow_root = shadow_sub / "sys_fs_cgroup"
    escaped_shadow = _mountinfo_escape(shadow_root)
    shadow_mountinfo = f"30 28 0:27 /sandbox {escaped_shadow} rw - cgroup2 cgroup2 rw\n"
    _configure_fake_cgroup(
        monkeypatch,
        shadow_sub,
        "0::/sandbox\n",
        host_avail,
        mountinfo_lines=shadow_mountinfo,
    )
    (shadow_root / "cgroup.controllers").write_text("cpu memory\n", encoding="utf-8")
    (shadow_root / "memory.max").write_text("max\n", encoding="utf-8")
    (shadow_root / "sandbox").mkdir()
    (shadow_root / "sandbox" / "memory.max").write_text(
        f"{64 * 2**20}\n", encoding="utf-8"
    )
    assert shots_module.memory_budget() == host_avail // 2

    (shadow_root / "memory.max").write_text(f"{64 * 2**20}\n", encoding="utf-8")
    _configure_fake_cgroup(
        monkeypatch,
        shadow_sub,
        "0::/\n",
        host_avail,
        mountinfo_lines=shadow_mountinfo,
    )
    assert shots_module.memory_budget() == host_avail // 2

    # Disjoint child/sibling sandbox sub-mount must not cap an outside caller.
    disjoint_sub = tmp_path / "disjoint_v2"
    disjoint_sub.mkdir()
    disjoint_root = disjoint_sub / "sys_fs_cgroup"
    escaped_disjoint = _mountinfo_escape(disjoint_root)
    _configure_fake_cgroup(
        monkeypatch,
        disjoint_sub,
        "0::/docker/012345/worker\n",
        host_avail,
        mountinfo_lines=(
            f"30 29 0:27 /docker/012345/sandbox {escaped_disjoint}/sandbox rw"
            " - cgroup2 cgroup2 rw\n"
        ),
    )
    foreign = disjoint_root / "sandbox"
    foreign.mkdir(parents=True)
    (foreign / "memory.max").write_text(f"{64 * 2**20}\n", encoding="utf-8")
    assert shots_module.memory_budget() == host_avail // 2

    # 2. Co-mounted and stacked-overmounted cgroup v1 hierarchies without /memory symlink.
    v1_sub = tmp_path / "mount_v1"
    v1_sub.mkdir()
    v1_root = v1_sub / "sys_fs_cgroup"
    escaped_v1 = _mountinfo_escape(v1_root)
    v1_mountinfo = (
        f"31 29 0:28 / {escaped_v1}/cpu,memory rw - cgroup  rw,cpu,memory\n"
        f"32 31 0:28 /docker/012345 {escaped_v1}/cpu,memory rw - cgroup  rw,cpu,memory\n"
    )
    _configure_fake_cgroup(
        monkeypatch,
        v1_sub,
        "6:cpu,memory:/docker/012345/slurm/job_7\n",
        host_avail,
        mountinfo_lines=v1_mountinfo,
    )
    job_dir = v1_root / "cpu,memory" / "slurm" / "job_7"
    job_dir.mkdir(parents=True)
    (job_dir / "memory.limit_in_bytes").write_text(f"{640 * 2**20}\n", encoding="utf-8")
    (job_dir / "memory.usage_in_bytes").write_text(f"{140 * 2**20}\n", encoding="utf-8")
    assert shots_module.memory_budget() == ((640 - 140) * 2**20) // 2


def test_memory_budget_respects_cgroup_v1_limits_and_ignores_unlimited(
    monkeypatch, tmp_path
):
    host_avail = 32 * 2**30
    root = _configure_fake_cgroup(
        monkeypatch,
        tmp_path,
        "11:pids:/slurm/job_7\n6:cpu,memory:/slurm/job_7\n",
        host_avail,
    )
    mem_dir = root / "memory" / "slurm" / "job_7"
    mem_dir.mkdir(parents=True)

    # Unlimited v1 sentinel (~8 EiB) leaves host available memory unchanged.
    (mem_dir / "memory.limit_in_bytes").write_text(
        "9223372036854771712\n", encoding="utf-8"
    )
    (mem_dir / "memory.usage_in_bytes").write_text(f"{128 * 2**20}\n", encoding="utf-8")
    assert shots_module.memory_budget() == host_avail // 2

    # Parent limit surfaced via memory.stat hierarchical_memory_limit caps the budget.
    (mem_dir / "memory.stat").write_text(
        f"cache 0\nhierarchical_memory_limit {1024 * 2**20}\n", encoding="utf-8"
    )
    assert shots_module.memory_budget() == ((1024 - 128) * 2**20) // 2

    # Explicit leaf memory.limit_in_bytes tighter than hierarchical_memory_limit wins.
    (mem_dir / "memory.limit_in_bytes").write_text(f"{512 * 2**20}\n", encoding="utf-8")
    assert shots_module.memory_budget() == ((512 - 128) * 2**20) // 2


def test_memory_budget_falls_back_when_cgroup_files_absent_or_unsafe(
    monkeypatch, tmp_path
):
    host_avail = 16 * 2**30
    _configure_fake_cgroup(monkeypatch, tmp_path, "0::/../../etc\n", host_avail)
    assert shots_module.memory_budget() == host_avail // 2

    # Non-UTF-8 bytes in procfs and PermissionError in sandboxed cgroupfs fall back cleanly.
    bad_proc = tmp_path / "bad_proc_cgroup"
    bad_proc.write_bytes(b"\xff\xfe0::/\n")
    monkeypatch.setattr(shots_module, "_PROC_CGROUP", bad_proc, raising=False)
    assert shots_module.memory_budget() == host_avail // 2

    _configure_fake_cgroup(monkeypatch, tmp_path, "0::/job.scope\n", host_avail)
    real_open = open

    def deny_cgroup_open(file, *args, **kwargs):
        if "sys_fs_cgroup" in str(file):
            raise PermissionError("sandbox denied cgroupfs")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr("builtins.open", deny_cgroup_open)
    assert shots_module.memory_budget() == host_avail // 2
    monkeypatch.undo()

    # Non-Linux platforms short-circuit without reading procfs.
    root = _configure_fake_cgroup(monkeypatch, tmp_path, "0::/\n", host_avail)
    (root / "memory.max").write_text(f"{64 * 2**20}\n", encoding="utf-8")
    monkeypatch.setattr(shots_module.sys, "platform", "win32")
    assert shots_module.memory_budget() == host_avail // 2


def test_shot_sampler_enforces_cgroup_cap_for_compilation_and_scheduling(
    monkeypatch, tmp_path
):
    circuit = Circuit(TWO_T_COMPONENTS)
    root = _configure_fake_cgroup(monkeypatch, tmp_path, "0::/\n", 64 * 2**30)
    (root / "memory.max").write_text("max\n", encoding="utf-8")
    (root / "memory.current").write_text("0\n", encoding="utf-8")

    uncapped = circuit.compile_detector_sampler(seed=1)
    baseline = shot_sampler(uncapped)
    assert baseline._schedule(64, None, 10) == (256, 1)
    per_shot = baseline.bytes_per_shot()

    # Budget = (2 * per_shot - 2) // 2 == per_shot - 1 -> rejected before OOM.
    (root / "memory.max").write_text(f"{2 * per_shot - 2}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="more than half of the available memory"):
        circuit.compile_detector_sampler(seed=1)

    # Budget = (8 * per_shot) // 2 == 4 * per_shot -> 4 concurrent shots (1 per worker across 4 workers), not (256, 1).
    (root / "memory.max").write_text(f"{8 * per_shot}\n", encoding="utf-8")
    capped = circuit.compile_detector_sampler(seed=1)
    capped_sampler = shot_sampler(capped)
    assert capped_sampler._schedule(64, None, 10) == (1, 4)
    np.testing.assert_array_equal(capped.sample(64), uncapped.sample(64))


@pytest.mark.parametrize("bit_packed", [False, True])
def test_multipart_sample_refreshes_memory_budget_before_scheduling_each_part(
    monkeypatch, tmp_path, bit_packed
):
    circuit = Circuit(TWO_T_COMPONENTS)
    shots = 3 * _BLOCK_SHOTS + 64
    expected = circuit.compile_detector_sampler(seed=11).sample(
        shots, append_observables=True, bit_packed=bit_packed
    )

    root = _configure_fake_cgroup(monkeypatch, tmp_path, "0::/\n", 64 * 2**30)
    (root / "memory.max").write_text("max\n", encoding="utf-8")
    (root / "memory.current").write_text("0\n", encoding="utf-8")
    sampler = circuit.compile_detector_sampler(seed=11)
    executor = shot_sampler(sampler)
    per_shot = executor.bytes_per_shot()

    # Initial budget fits 2 * _BLOCK_SHOTS words (part = 2 * _BLOCK_SHOTS < shots).
    word_step = 2 * 8 * executor.layout.num_words
    limit = 2 * word_step * (3 * _BLOCK_SHOTS - 1)
    assert limit > 2 * 256 * per_shot
    assert (256 * per_shot) // word_step < 2 * _BLOCK_SHOTS
    (root / "memory.max").write_text(f"{limit}\n", encoding="utf-8")
    monkeypatch.setattr(shots_module.numba, "get_num_threads", lambda: 8)

    part_budgets = iter((256 * per_shot, 64 * per_shot, 4 * per_shot))
    real_sample_words = executor._channels.sample_words

    def sample_words_and_grow_usage(*args, **kwargs):
        result = real_sample_words(*args, **kwargs)
        next_budget = next(part_budgets)
        (root / "memory.current").write_text(
            f"{limit - 2 * next_budget}\n", encoding="utf-8"
        )
        return result

    monkeypatch.setattr(executor._channels, "sample_words", sample_words_and_grow_usage)

    part_ranges = []
    prior_word_refs = []
    prev_words_released = []
    real_sample_part = executor._sample_part

    def spy_sample_part(start, stop, *args, **kwargs):
        part_ranges.append((start, stop))
        prev_words_released.append(all(ref() is None for ref in prior_word_refs))
        words, deviation = real_sample_part(start, stop, *args, **kwargs)
        prior_word_refs.append(weakref.ref(words))
        return words, deviation

    monkeypatch.setattr(executor, "_sample_part", spy_sample_part)

    schedules = []
    real_schedule = executor._schedule

    def spy_schedule(*args, **kwargs):
        choice = real_schedule(*args, **kwargs)
        schedules.append(choice)
        return choice

    monkeypatch.setattr(executor, "_schedule", spy_schedule)

    got = sampler.sample(shots, append_observables=True, bit_packed=bit_packed)
    assert (part_ranges, prev_words_released, schedules) == (
        [
            (0, 2 * _BLOCK_SHOTS),
            (2 * _BLOCK_SHOTS, 3 * _BLOCK_SHOTS),
            (3 * _BLOCK_SHOTS, shots),
        ],
        [True, True, True],
        [(32, 8), (8, 8), (1, 4)],
    )
    np.testing.assert_array_equal(got, expected)
