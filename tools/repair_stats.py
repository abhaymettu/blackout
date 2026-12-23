"""Quantify feedback, edits and first passes from the saved tape without ML libraries."""

from collections import Counter
import argparse
import json
from pathlib import Path
import struct
from types import SimpleNamespace
from zipfile import ZipFile

from audit import read, trials
from compare_widths import array, read_first, run

N = 1024
SITES = range(8)


def changed(a, b):
    return {j for j in SITES if a[2 * j : 2 * j + 2] != b[2 * j : 2 * j + 2]}


def load(path):
    """Raw little-endian buffers of one tape, with every shape and type checked."""
    with ZipFile(path) as z:
        tape = {
            name: array(z, name, dtype, shape)
            for name, dtype, shape in (
                ("old", "|u1", (N, 16)),
                ("target", "|u1", (N, 16)),
                ("positions", "<i8", (N, 6)),
                ("cues", "<i4", (N, 8, 13)),
                ("active", "<i4", (4, N)),
                ("patch", "|u1", (4, N, 16)),
                ("result", "<i4", (4, N, 4)),
                ("diagnosis", "<i4", (4, N, 8, 7)),
                ("reward", "<f4", (4, N, 2)),
            )
        }
        tape["first"] = read_first(z)
    return SimpleNamespace(**tape)


def check_cues(tape, b, old, ref, holes, cues):
    """The starting prompt may depend on an operator, never on its hidden operand."""
    for j in SITES:
        op, k = ref[2 * j : 2 * j + 2]
        if j in holes:
            assert op != old[2 * j] and k != old[2 * j + 1]
        key = (op, None if j in holes else k)
        offset = (b * 8 + j) * 52
        cue = tape.cues[offset : offset + 52]
        assert cue == cues.setdefault(key, cue), "cue depends on hidden data"


def revealed(tape, i, ref):
    """Sites whose unit test on this attempt pins down the constant.

    With the operator name known, every probe is invertible except
    multiplication by a constant on input zero.
    """
    for j in SITES:
        site, _, _, _, q, _, _ = struct.unpack_from(
            "<7I", tape.diagnosis, 28 * (8 * i + j)
        )
        if site:
            assert site == j + 1 and q in (0, 1)
            if ref[2 * j] != 3 or q:
                yield j


def check_attempt(tape, i, proposal, ref, limit, passed):
    """Reward and witness agree with an independent scalar run."""
    total, x, want, got = struct.unpack_from("<4I", tape.result, 16 * i)
    assert 0 <= total <= limit and (total == limit) == passed
    assert tape.reward[8 * i : 8 * i + 8] == struct.pack(
        "<2f", total == limit, total / limit
    )
    if passed:
        assert (x, want, got) == (0xFFFFFFFF, 0, 0)
    else:
        assert x <= total < limit
        assert run(ref, x) == want != got == run(proposal, x)


def inspect_lane(tape, b, limit, per_turn, cues):
    """Count one trajectory into per_turn. Return its attempts and immediate repeats."""
    old = tape.old[b * 16 : (b + 1) * 16]
    ref = tape.target[b * 16 : (b + 1) * 16]
    terminal = tape.first[b]
    holes = set(struct.unpack_from("<6q", tape.positions, b * 48))
    assert len(holes) == 6 and changed(old, ref) == holes
    check_cues(tape, b, old, ref, holes, cues)
    seen, tested = set(), set()
    prev = None
    attempts = repeats = 0
    for r, counts in enumerate(per_turn):
        i = N * r + b
        live = terminal == -1 or r <= terminal
        assert struct.unpack_from("<i", tape.active, i * 4)[0] == live
        if not live:
            continue
        proposal = tape.patch[16 * i : 16 * (i + 1)]
        check_attempt(tape, i, proposal, ref, limit, terminal == r)
        attempts += 1
        repeats += prev == proposal
        counts["attempts"] += 1
        counts["immediate_repeats"] += prev == proposal
        counts["distinct_within_lane"] += proposal not in seen
        counts["equal_to_broken"] += proposal == old
        counts["all_ops_correct"] += proposal[::2] == ref[::2]
        counts["hidden_operands_correct"] += sum(
            proposal[2 * j + 1] == ref[2 * j + 1] for j in holes
        )
        seen.add(proposal)
        if terminal == r:
            counts["passed"] += 1
            counts["passed_with_different_code"] += proposal != ref
            counts["passes_editing_6_or_more_sites"] += len(changed(proposal, old)) >= 6
            counts["passes_after_all_6_revealed"] += holes <= tested
            counts["passes_with_multiple_changes_from_previous"] += (
                prev is not None and len(changed(proposal, prev)) >= 2
            )
        else:
            tested.update(revealed(tape, i, ref))
        prev = proposal
    return attempts, repeats


def inspect(folder):
    meta = read(folder / "meta.json")
    rows = trials(folder)
    assert meta["kind"] == 23 and meta["n"] == N and meta["turns"] == 4
    assert meta["seeds"] == [r["seed"] for r in rows]
    limit = 1 << meta["bits"]
    per_turn = [Counter() for _ in range(4)]
    cues, modules = {}, set()
    for row in rows:
        tape = load(folder / f"{row['seed']}.npz")
        first = tape.first
        assert all(-1 <= r < 4 for r in first)
        assert [first.count(r) for r in range(4)] == row["solved_by_turn"]
        assert first.count(-1) == row["exhausted"]
        lanes = [inspect_lane(tape, b, limit, per_turn, cues) for b in range(N)]
        attempts, repeats = map(sum, zip(*lanes))
        assert attempts == row["attempts"] and repeats == row["same_as_previous"]
        modules.update(tape.old[i : i + 16] for i in range(0, 16 * N, 16))
    assert len(modules) == N * len(rows)
    assert len(cues) == len(set(cues.values()))
    print(
        "distinct broken programs",
        len(modules),
        "distinct visible cue strings",
        len(cues),
    )
    for r, counts in enumerate(per_turn):
        print("turn", r + 1, json.dumps(counts, sort_keys=True))
    print("total", json.dumps(sum(per_turn, Counter()), sort_keys=True))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    inspect(p.parse_args().folder)
