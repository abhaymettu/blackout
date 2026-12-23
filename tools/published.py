"""Recompute the published figures from results/. Standard library only, no GPU."""

import json
import math

from audit import bind_seeds, check_control, check_stop, check_trial, cpu_budget
from audit import read, summarize, trials
from freeze import root, sha

RESULTS = root / "results"
PANELS = [("a100", "panel"), ("g4", "panel"), ("g4", "other"), ("l4", "panel")]


def bound(run, arm):
    """One panel, tied to its nonce and to the engine files in this checkout."""
    freeze = read(RESULTS / run / "freeze.json")
    folder = RESULTS / run / arm
    lines = (RESULTS / run / "build.sha256").read_text().splitlines()
    built = {name: digest for digest, name in map(str.split, lines)}
    meta = read(folder / "meta.json")
    for path, digest in freeze["freeze"]["source"].items():
        name = path.rsplit("/", 1)[1]
        assert digest == built[name] == sha(root / path), path
    rows = trials(folder)
    assert [r["seed"] for r in rows] == meta["seeds"]
    bind_seeds(meta["seeds"], freeze)
    for i, r in enumerate(rows):
        check_trial(i, r)
        check_control(r)
    return meta, summarize(rows)


def arms():
    """The replication's extra control loops and its split feedback ablation."""
    path = RESULTS / "l4/arms.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def ratio(rows, arm):
    return math.fsum(r["seconds"][arm] for r in rows) / math.fsum(
        r["seconds"]["resident"] for r in rows
    )


def solved(rows, feedback):
    return [sum(r["solved_by_turn"][feedback]) for r in rows]


def main():
    print("20 seeds x 1,024 agents per row, seconds summed over the 20 batches")
    print(
        f"{'GPU':24}{'bits':>5}{'CPUs':>5}{'graph':>9}{'stepped':>9}{'Wasmtime':>10}"
        f"{'speedup':>9}{'p95':>8}  solved on attempt 1 / 2 / 3 / 4"
    )
    for run, arm in PANELS:
        meta, s = bound(run, arm)
        t = s["seconds"]
        print(
            f"{meta['device'][:23]:24}{meta['bits']:5}{cpu_budget(meta):5}"
            f"{t['resident']:9.3f}{t['stepped']:9.3f}{t['host']:10.3f}"
            f"{s['ratio']:8.3f}x{s['p95']:7.3f}s  "
            + " / ".join(f"{x:,}" for x in s["solves"])
            + f", {s['exhausted']:,} exhausted"
        )
    for run in ("a100", "g4"):
        proof = read(RESULTS / run / "stop/stop.json")
        (trial,) = trials(RESULTS / run / "stop")
        check_stop(proof, trial)
        _, ok, failed = proof["completed"][1][-1]
        print(
            f"\n{run} launcher: {proof['threads_at_stop']} threads stopped from "
            f"{(proof['stop_ns'] - proof['start_ns']) / 1e9:.3f} s until after GPU "
            f"completion at {(proof['ipc_complete_ns'] - proof['start_ns']) / 1e9:.3f} s, "
            f"{ok} solved, {failed} exhausted",
            end="",
        )
    rows = arms()
    narrow = [r for r in rows if r["bits"] == 24]
    wide = [r for r in rows if r["bits"] == 27]
    print("\n\nL4 control loops, time relative to the single graph")
    for arm in ("stepped", "round_trip", "eager", "native_avx", "wasmtime"):
        print(
            f"{arm:12}{ratio(narrow, arm):8.3f}x 24-bit{ratio(wide, arm):8.3f}x 27-bit"
        )
    print("\nL4 feedback ablation, agents solved of 1,024 on three seeds")
    for feedback in narrow[0]["solved_by_turn"]:
        print(f"{feedback:24}", *(f"{x:5}" for x in solved(narrow, feedback)))
    print("\nEvery engine file matches the build that produced these runs.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    main()
