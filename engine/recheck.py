"""Offline verification from tapes. This program imports no Torch or CUDA bindings."""

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import task, lowering
from reference import Oracle, host_step


def check_trajectory(e, t):
    active = t["active"].astype(bool)
    bits = e.bits
    first = t["first"]
    results = t["result"].view(np.uint32)
    assert np.all(np.isfinite(t["logits"])) and np.all(np.isfinite(t["logp"]))
    assert np.all((first >= -1) & (first < task.TURNS))
    assert np.isin(t["active"], [0, 1]).all()
    for key in (
        "ids",
        "logits",
        "logp",
        "patch",
        "obs",
        "reward",
        "result",
        "diagnosis",
        "next_cues",
    ):
        if key in t:
            assert not t[key][~active].any(), key
    assert np.array_equal(
        active, (np.arange(task.TURNS)[:, None] <= first) | (first < 0)
    )
    assert np.array_equal(t["reward"][:, :, 0], results[:, :, 0] == 1 << bits)
    assert np.array_equal(
        t["reward"][:, :, 1], (results[:, :, 0] / (1 << bits)).astype(np.float32)
    )
    ids = t["ids"][active]
    output = np.empty_like(ids)
    for j in range(24):
        lo, hi = [(10, 14), (1, 10), (0, 10)][j % 3]
        support = e.tok.action[lo:hi]
        pick = ids[:, j, None] == support[None, :]
        assert pick.sum(1).min() == 1
        index = np.argmax(pick, axis=1)
        scores = t["logits"][active][:, j, lo:hi].astype(np.float64) / task.TEMP
        valid = t["logits"][active][:, j]
        assert not valid[:, :lo].any() and not valid[:, hi:].any()
        z = scores - scores.max(1, keepdims=True)
        cdf = np.exp(z).cumsum(1)
        cdf /= cdf[:, [-1]]
        u = t["draws"][active][:, j]
        lower = np.column_stack([np.zeros(len(z)), cdf[:, :-1]])[pick]
        # GPU uses expf and a serial FP32 CDF. Tolerate only the rounding
        # interval here. The paired device sampler must still match bitwise.
        assert ((lower - 2e-6 <= u) & (u <= cdf[pick] + 2e-6)).all()
        lp = z[pick] - np.log(np.exp(z).sum(axis=1))
        np.testing.assert_allclose(lp, t["logp"][active][:, j], atol=3e-6, rtol=1e-6)
        output[:, j] = index + lo
    decoded = np.stack(
        [output[:, ::3] - 10, 10 * output[:, 1::3] + output[:, 2::3]], axis=2
    )
    assert np.array_equal(decoded.reshape(-1, 16), t["patch"][active])
    for r, b in zip(*np.nonzero(active)):
        count, x, want, got = map(int, results[r, b])
        if x == 0xFFFFFFFF:
            assert count == 1 << bits and first[b] == r and want == got == 0
        else:
            assert 0 <= x < 1 << bits and got != want and count < 1 << bits
            assert task.scalar(t["target"][b], x) == want
            assert task.scalar(t["patch"][r, b], x) == got
    if "diagnosis" in t:
        import training

        batches = list(training.batches(t, e.tok))
        assert sum(int(b["loss_mask"].sum()) for b in batches) == int(active.sum()) * 24
        assert sum(int(b["done"].sum()) for b in batches) == len(first)
    if e.oracle:
        p = np.flatnonzero(first >= 0)
        e.oracle.validate(t["patch"][first[p], p])
    return dict(
        solved_by_turn=np.bincount(first[first >= 0], minlength=task.TURNS).tolist(),
        exhausted=int((first < 0).sum()),
        attempts=int(active.sum()),
        same_as_previous=int(
            ((t["patch"][1:] == t["patch"][:-1]).all(-1) & active[1:]).sum()
        ),
    )


def require_equal(x, y, field):
    if x.shape != y.shape or x.dtype != y.dtype or x.tobytes() != y.tobytes():
        raise ValueError(f"mismatch in {field}")


def replay(e, d, seed, kind, folder):
    old, target, sites, draws = task.generate(
        seed, len(d["old"]), wide=kind is not None and kind >= 20
    )
    fixed = dict(old=old, target=target, positions=sites, draws=draws)
    if kind is None:
        fixed["prompt"] = e.tok.prompt(old, target, sites)
    else:
        fixed["prompt"], fixed["cues"] = lowering.encode(
            e.tok, old, target, sites, kind
        )
    for k, v in fixed.items():
        require_equal(d[k], v, k)
    e.oracle.validate(old)
    e.oracle.validate(target)
    first = np.full(len(old), -1, np.int32)
    visited = np.zeros((len(old), 8), bool)
    cues = fixed.get("cues")
    for r in range(task.TURNS):
        state = host_step(e.oracle, e.tok, r, e.bits, target, first, d["ids"][r])
        if kind is not None and kind >= 20:
            cues = lowering.debug_step(e.tok, kind, target, state, first, visited, cues)
        for k, v in state.items():
            require_equal(d[k][r], v, k)
    require_equal(d["first"], first, "first")
    summary = check_trajectory(e, d)
    expected = [
        [int(b), int(first[b]), task.wasm(d["patch"][first[b], b]).hex()]
        for b in np.flatnonzero(first >= 0)
    ]
    if [
        json.loads(x) for x in (folder / f"{seed}.wasm.jsonl").read_text().splitlines()
    ] != expected:
        raise ValueError("first-passing programs")
    return summary


def witness(proof, trial, d):
    assert proof["verified"] and proof["ipc_pending"]
    assert (
        proof["pid"] != proof["supervisor"]
        and proof["threads_at_stop"] == proof["threads_at_completion"] > 0
    )
    assert proof["stop_ns"] < proof["ipc_complete_ns"] < proof["resume_ns"]
    count, rows = proof["completed"]
    assert proof["at_stop"] == [1, [rows[0]]]
    assert count == len(rows) == task.TURNS + 1 and rows[0][1:] == [0, 0]
    assert all(x[0] < y[0] for x, y in zip(rows, rows[1:]))
    assert proof["n"] == len(d["first"]) and sum(trial["solved_by_turn"][1:]) > 0
    for r in range(task.TURNS):
        passed = int(np.sum((d["first"] >= 0) & (d["first"] <= r)))
        assert rows[r + 1][1:] == [passed, len(d["first"]) - passed]
    assert sum(row[2] > 0 for row in rows[1:-1]) >= 2
    for ns, step, row in proof["samples"]:
        assert (
            proof["stop_ns"] <= ns <= proof["ipc_complete_ns"] and rows[step - 1] == row
        )


def panel_summary(trials):
    times = sorted(r["resident"] for r in trials)
    assert all(
        r["equal"]
        and all(
            math.isfinite(r[k]) and r[k] > 0 for k in ("resident", "stepped", "host")
        )
        for r in trials
    )
    return dict(
        p95=times[math.ceil(0.95 * len(times)) - 1],
        worst=times[-1],
        speedup=math.fsum(r["host"] for r in trials) / math.fsum(times),
        stepped_ratio=math.fsum(r["stepped"] for r in trials) / math.fsum(times),
        net_feedback=sum(
            t.get("feedback_control", {}).get("only_real", 0)
            - t.get("feedback_control", {}).get("only_control", 0)
            for t in trials
        ),
        post_feedback=sum(sum(r["solved_by_turn"][1:]) for r in trials),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--oracle", required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument(
        "--range",
        nargs=2,
        type=int,
        metavar=("START", "END"),
        help="Replay a subset only, no panel verdict",
    )
    a = p.parse_args()
    f = a.folder
    meta = json.loads((f / "meta.json").read_text())
    assert meta["model"] == task.SHA and meta["temp"] == task.TEMP
    assert (
        meta["topologies"]["resident"]["kernels"]
        == meta["topologies"]["resident"]["nodes"]
    )
    trials = [
        json.loads(line) for line in (f / "trials.jsonl").read_text().splitlines()
    ]
    assert [t["seed"] for t in trials] == meta["seeds"]
    e = SimpleNamespace(
        bits=meta["bits"], tok=task.Tokens(a.tokenizer), oracle=Oracle(a.oracle)
    )
    unique = set()
    import hashlib

    start, end = a.range or (0, len(trials))
    assert 0 <= start < end <= len(trials)
    for i in range(start, end):
        t = trials[i]
        seed = t["seed"]
        with np.load(f / f"{seed}.npz", allow_pickle=False) as source:
            d = dict(source)
        assert len(d["first"]) == meta["n"] and t["equal"]
        stats = replay(e, d, seed, meta["kind"], f)
        assert all(t[k] == v for k, v in stats.items())
        keys = [hashlib.sha256(x.tobytes()).hexdigest() for x in d["old"]]
        unique.update(keys)
        if a.range:
            output = Path(__import__("os").environ.get("A37_OUT", "."))
            (output / f"{seed}.ids").write_text("\n".join(keys) + "\n")
        if i == 0:
            assert t["intervention"]["max_logit_change"] > 0
            if meta["witness"]:
                witness(json.loads((f / "stop.json").read_text()), t, d)
        if meta["panel"]:
            assert t["order"] == (
                ["host", "resident"] if i % 2 else ["resident", "host"]
            )
        print(seed, "rechecked", stats, flush=True)
    assert len(unique) == meta["n"] * (end - start)
    if a.range:
        print("partial replay only", start, end, len(unique))
        return
    if meta["panel"]:
        assert len(trials) == 20 and len(set(meta["seeds"])) == 20 and meta["n"] == 1024
        assert meta["bits"] in (24, 27) and task.target_gpu(
            meta["device"], meta["cc"], meta["memory"]
        )
        stats = panel_summary(trials)
        print(stats)
        assert (
            stats["p95"] <= 10
            and stats["speedup"] >= 5
            and stats["post_feedback"] > 0
            and stats["net_feedback"] > 0
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    main()
