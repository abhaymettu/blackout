"""Cross-check a complete guest return against the source freeze, without CUDA.

Run engine/recheck.py separately on the same directories for exhaustive Wasmtime
and action-level parity. This file checks the experiment and its denominators.
"""

import argparse
import csv
import json
import math
from pathlib import Path

from freeze import seeds, sha, root


def read(path):
    return json.loads(path.read_bytes())


def trials(folder):
    return [json.loads(s) for s in (folder / "trials.jsonl").read_text().splitlines()]


def api_trace(path):
    events = read(path)["traceEvents"]
    calls = [
        e["name"] for e in events if e.get("cat") in ("cuda_runtime", "cuda_driver")
    ]
    launches = [s for s in calls if "GraphLaunch" in s]
    assert len(launches) == 1, launches
    assert not [
        s
        for s in calls
        if any(k in s for k in ("Memcpy", "LaunchHost", "LaunchKernel"))
    ]
    assert not [e["name"] for e in events if e.get("cat") == "gpu_memcpy"]
    return launches[0]


def bind_seeds(actual, freeze):
    assert isinstance(freeze["nonce"], str) and freeze["nonce"]
    assert all(type(x) is int for x in [*actual, *freeze["seeds"]])
    assert actual == freeze["seeds"] == seeds(freeze["nonce"])
    assert len(set(actual)) == len(actual) == 20


def check_stop(proof, trial):
    """Relate GPU progress to this trial without comparing unrelated clocks."""
    assert proof["verified"] is True and proof["ipc_pending"] is True
    assert proof["pid"] != proof["supervisor"]
    assert proof["threads_at_completion"] == proof["threads_at_stop"] > 0
    assert (
        proof["start_ns"]
        < proof["stop_ns"]
        < proof["ipc_complete_ns"]
        < proof["resume_ns"]
    )
    n = proof["n"]
    assert n == 1024
    count, rows = proof["completed"]
    assert count == len(rows) == 5
    assert rows[0][1:] == [0, 0] and proof["at_stop"] == [1, [rows[0]]]
    assert rows[0][0] > 0 and all(x[0] < y[0] for x, y in zip(rows, rows[1:]))
    by = trial["solved_by_turn"]
    assert len(by) == 4 and sum(by[1:]) > 0 and sum(by) + trial["exhausted"] == n
    for j, stamp in enumerate(rows[1:]):
        solved = sum(by[: j + 1])
        assert stamp[1:] == [solved, n - solved]
    assert sum(r[2] > 0 for r in rows[1:-1]) >= 2
    previous, seen = proof["stop_ns"], 1
    for ns, step, row in proof["samples"]:
        assert previous <= ns <= proof["ipc_complete_ns"]
        assert seen < step <= count and row == rows[step - 1]
        previous, seen = ns, step


def cpu_budget(meta):
    """Threads the guest could use, after any cgroup quota."""
    cap = meta["cpu"]
    quota = meta["cpu_limit"].split()
    if quota[0].isdigit():
        us, period = map(int, quota)
        cap = min(cap, max(1, math.ceil(us / period)))
    return cap


def eligible(meta):
    gpu = meta["device"].upper()
    return (
        "A100" in gpu
        or "H100" in gpu
        or (
            "RTX PRO 6000" in gpu
            and "BLACKWELL" in gpu
            and meta["cc"][0] >= 12
            and meta["memory"] >= 90 * (1 << 30)
        )
    )


def check_build(manifest, ref):
    """The guest ran exactly the frozen engine, which is still the one in this tree."""
    for p, h in ref["source"].items():
        assert h == manifest[Path(p).name] == sha(root / p), p
    assert {p for p in manifest if p.endswith((".py", ".cu"))} == {
        Path(p).name for p in ref["source"]
    }
    assert manifest["oracle"] == ref["oracle"]


def check_meta(meta, ref, name):
    assert meta["model"] == ref["model"]
    assert meta["positions"] == 175 and meta["kv_bytes"] == 175 * 1024 * 12288
    assert meta["temp"] == 0.65
    assert int(meta["rayon"]) == cpu_budget(meta) > 0
    assert meta["n"] == ref["n"] == 1024 and meta["turns"] == ref["turns"] == 4
    assert meta["kind"] == ref["kind"] and meta["kind"] in range(20, 24)
    bits = ref["bits"]
    assert bits in (24, 27)
    assert meta["bits"] == {"small": 12, "other": 51 - bits}.get(name, bits)
    assert eligible(meta)
    assert meta["panel"] == (name in ("panel", "other"))
    assert meta["witness"] == (name == "stop")
    g = meta["topologies"]["resident"]
    assert g["nodes"] == g["kernels"] > 0


def check_control(r):
    """The no-feedback arm partitions the lanes that were still live after turn one."""
    c, by = r["feedback_control"], r["solved_by_turn"]
    assert c["seed"] == r["seed"] and c["compared_lanes"] == 1024 - by[0]
    outcomes = ("only_real", "only_control", "both", "neither")
    assert sum(c[k] for k in outcomes) == c["compared_lanes"]
    assert c["only_real"] + c["both"] == sum(by[1:])
    disagreements = c["only_real"] + c["only_control"]
    assert disagreements <= c["changed_lanes"] <= c["compared_lanes"]


def check_trial(i, r):
    """Alternating order, positive times and outcome counts that add up."""
    assert r["equal"]
    assert r["order"] == (["host", "resident"] if i % 2 else ["resident", "host"])
    for k in ("host", "stepped", "resident"):
        assert math.isfinite(r[k]) and r[k] > 0
    by = r["solved_by_turn"]
    assert len(by) == 4 and all(0 <= x <= 1024 for x in by)
    assert sum(by) + r["exhausted"] == 1024
    spent = sum((j + 1) * x for j, x in enumerate(by))
    assert spent + 4 * r["exhausted"] == r["attempts"]


def check_files(folder, r):
    assert (folder / f"{r['seed']}.npz").stat().st_size > 0
    passed = (folder / f"{r['seed']}.wasm.jsonl").read_text().splitlines()
    assert len(passed) == sum(r["solved_by_turn"])


def validate(folder, freeze, name):
    ref = freeze["freeze"]
    manifest, meta = read(folder / "build.json"), read(folder / "meta.json")
    check_build(manifest, ref)
    check_meta(meta, ref, name)
    rows = trials(folder)
    assert [r["seed"] for r in rows] == meta["seeds"]
    if name in ("panel", "other"):
        bind_seeds(meta["seeds"], freeze)
    else:
        assert len(rows) == 1 and rows[0]["seed"] not in freeze["seeds"]
    for i, r in enumerate(rows):
        check_trial(i, r)
        if name != "small":
            check_control(r)
        check_files(folder, r)
    assert rows[0]["intervention"]["max_logit_change"] > 0
    print(
        name,
        meta["device"],
        meta["cpu_limit"],
        meta["rayon"],
        "cold",
        meta["cold_s"],
        "setup",
        meta["setup_s"],
        "peak",
        meta["peak_bytes"],
    )
    return rows, meta, manifest


def summarize(rows):
    vals = [r["resident"] for r in rows]
    sums = {k: math.fsum(r[k] for r in rows) for k in ("host", "resident", "stepped")}
    counts = [sum(r["solved_by_turn"][i] for r in rows) for i in range(4)]
    control = {
        k: sum(r["feedback_control"][k] for r in rows)
        for k in ("only_real", "only_control", "both", "neither", "changed_lanes")
    }
    return dict(
        n=1024 * len(rows),
        attempts=sum(r["attempts"] for r in rows),
        solves=counts,
        exhausted=sum(r["exhausted"] for r in rows),
        control=control,
        repeats=sum(r["same_as_previous"] for r in rows),
        p95=sorted(vals)[(95 * len(vals) + 99) // 100 - 1],
        worst=max(vals),
        worst_seed=rows[vals.index(max(vals))]["seed"],
        seconds=sums,
        throughput={k: 1024 * len(vals) / v for k, v in sums.items()},
        ratio=sums["host"] / sums["resident"],
        stepped_ratio=sums["stepped"] / sums["resident"],
        worst_ratio=min(r["host"] / r["resident"] for r in rows),
    )


def same_machine(a, b):
    """Every arm ran in one guest. Only clock readings may differ."""
    for k in (
        "device",
        "cc",
        "memory",
        "cuda",
        "torch",
        "cpu",
        "cpu_limit",
        "rayon",
        "temp",
        "positions",
    ):
        assert a[k] == b[k], k

    def uuid(meta):
        return meta["gpu"].splitlines()[1].split(",")[1]

    assert uuid(a) == uuid(b)


def audit_stop(evidence, freeze):
    folder = evidence / "stop"
    demo, meta, manifest = validate(folder, freeze, "stop")
    proof = read(folder / "stop.json")
    check_stop(proof, demo[0])
    print("single launch", api_trace(folder / "launch.json"))
    print(
        "stopped launcher",
        proof["pid"],
        proof["threads_at_stop"],
        "threads",
        proof["completed"],
    )
    print("demo", json.dumps(summarize(demo)))
    print("deterministic control", json.dumps(read(folder / "rival.json")))
    return demo, meta, manifest


def audit_arm(evidence, case, stage, rows, meta):
    """Judge one width against its own gate. A recorded miss must be the timing gate."""
    stats = summarize(rows)
    assert stats["control"]["only_real"] > stats["control"]["only_control"]
    assert sum(stats["solves"][1:]) > stats["solves"][0]
    passed = stats["p95"] <= 10 and stats["ratio"] >= 5
    print(case, meta["bits"], "PASS" if passed else "MISS", json.dumps(stats))
    assert stage["exit"] == (0 if passed else 1)
    if not passed:
        assert "RuntimeError: profile and iterate" in (evidence / "run.log").read_text()
    return passed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("freeze", type=Path)
    p.add_argument("evidence", type=Path)
    p.add_argument("--csv", type=Path)
    p.add_argument("--demo-only", action="store_true")
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("assertions required")
    f = read(a.freeze)
    d = a.evidence
    assert len(f["freeze"]["source"]) >= 10
    demo, meta, manifest = audit_stop(d, f)
    if a.demo_only:
        return
    arms = ["panel", "other"] if f["freeze"].get("paired_width") else ["panel"]
    stages = read(d / "stages.json")
    expected = ["verifier", "model", "stop", "sensitivity", *arms]
    assert [s["stage"] for s in stages] == expected
    assert all(s["exit"] == 0 for s in stages[:4])
    assert f["freeze"]["p95_limit"] == 10 and f["freeze"]["throughput_floor"] == 5
    (small,), m, mf = validate(d / "small", f, "small")
    assert mf == manifest and small["seed"] != demo[0]["seed"]
    same_machine(meta, m)
    print("small", small)
    results = {}
    for case, stage in zip(arms, stages[4:]):
        rows, m, mf = validate(d / case, f, case)
        assert mf == manifest
        same_machine(meta, m)
        results[m["bits"]] = audit_arm(d, case, stage, rows, m)
        if a.csv:
            suffix = "" if case == "panel" else "-other"
            write_csv(a.csv.with_name(a.csv.stem + suffix + ".csv"), rows)
    print("Require separate Wasmtime replay. Speed and latency by width", results)
    if not all(results.values()):
        raise SystemExit(1)


def write_csv(path, rows):
    with path.open("x", newline="") as out:
        w = csv.writer(out)
        w.writerow(
            [
                "seed",
                "first_mode",
                "resident_s",
                "host_s",
                "stepped_s",
                "host_over_resident",
                "attempts",
                "t1",
                "t2",
                "t3",
                "t4",
                "exhausted",
                "repeated",
                "real_only",
                "control_only",
            ]
        )
        for r in rows:
            c = r["feedback_control"]
            w.writerow(
                [
                    r["seed"],
                    r["order"][0],
                    r["resident"],
                    r["host"],
                    r["stepped"],
                    r["host"] / r["resident"],
                    r["attempts"],
                    *r["solved_by_turn"],
                    r["exhausted"],
                    r["same_as_previous"],
                    c["only_real"],
                    c["only_control"],
                ]
            )


if __name__ == "__main__":
    main()
