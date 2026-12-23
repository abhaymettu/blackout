"""Tapes here are test fixtures, deliberately independent of policy execution."""

import json
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import numpy as np
import task, lowering, reference, recheck
import codec


def rejected(e, tape, seed, folder):
    try:
        recheck.replay(e, tape, seed, 23, folder)
    except (ValueError, AssertionError):
        return True
    return False


def test(folder):
    n = 16
    seed = 643
    bits = 10
    e = SimpleNamespace(bits=bits, tok=codec.tok, oracle=codec.o)
    old, target, sites, draws = task.generate(seed, n, wide=True)
    head, cues = lowering.encode(e.tok, old, target, sites, 23)
    d = dict(
        old=old, target=target, positions=sites, prompt=head, cues=cues, draws=draws
    )
    first = np.full(n, -1, np.int32)
    visited = np.zeros((n, 8), bool)
    turns = []
    for r in range(4):
        patch = old.copy()
        patch[r::5] = target[r::5]
        ids = np.zeros((n, 24), np.int32)
        logits = np.zeros((n, 24, 14), np.float32)
        for lane in np.flatnonzero(first < 0):
            for j, c in enumerate(task.render(patch[lane])):
                choice = ("0123456789" + task.OPS).index(c)
                ids[lane, j] = e.tok.action[choice]
                logits[lane, j, choice] = 30
        turn = reference.host_step(e.oracle, e.tok, r, bits, target, first, ids)
        cues = lowering.debug_step(e.tok, 23, target, turn, first, visited, cues)
        turn.update(ids=ids, logits=logits, logp=np.zeros_like(ids, dtype=np.float32))
        turns.append(turn)
    for k in turns[0]:
        d[k] = np.stack([v[k] for v in turns])
    d["first"] = first
    with (folder / f"{seed}.wasm.jsonl").open("w") as f:
        for b in np.flatnonzero(first >= 0):
            f.write(
                json.dumps([int(b), int(first[b]), task.wasm(target[b]).hex()]) + "\n"
            )
    stats = recheck.replay(e, d, seed, 23, folder)
    print("independent host-only test tape", stats)
    assert stats["solved_by_turn"] == [4, 3, 3, 3]
    for k in (
        "first",
        "active",
        "logp",
        "draws",
        "prompt",
        "patch",
        "ids",
        "obs",
        "result",
        "target",
        "reward",
        "cues",
        "diagnosis",
        "next_cues",
    ):
        x = d[k]
        original = x.flat[0]
        x.flat[0] = original + 1
        assert rejected(e, d, seed, folder), f"corruption missed {k}"
        x.flat[0] = original
    assert not rejected(e, d, seed, folder)
    print("14 independent tape mutations rejected")
    assert not task.target_gpu("NVIDIA L4", [8, 9], 23 << 30)
    assert task.target_gpu(
        "NVIDIA RTX PRO 6000 Blackwell Server Edition", [12, 0], 95 << 30
    )
    assert not task.target_gpu(
        "NVIDIA RTX PRO 6000 Blackwell Server Edition", [12, 0], 48 << 30
    )
    assert task.target_gpu("NVIDIA H100 80GB HBM3", [9, 0], 80 << 30)
    t = recheck.panel_summary(
        [
            dict(
                resident=i,
                host=5 * i,
                stepped=i,
                equal=True,
                solved_by_turn=[1, 2, 3, 4],
            )
            for i in range(1, 21)
        ]
    )
    assert (
        t["p95"] == 19
        and t["speedup"] == 5
        and t["worst"] == 20
        and t["post_feedback"] == 180
    )
    print("card and percentile boundary cases verified")


if __name__ == "__main__":
    with TemporaryDirectory() as f:
        test(Path(f))
