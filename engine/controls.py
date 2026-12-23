"""Deterministic rival and task boundaries. No policy benchmark credit."""

import time
import numpy as np
import task
import lowering
from reference import host_step


def baseline(oracle, tok, seed, n, bits, kind):
    """Use only public op names, untouched literals, and emitted local tests.

    Choose the smallest constant still consistent with the observed outputs.
    Hidden reference rows are passed to the environment only.
    """
    if kind not in range(20, 24):
        raise ValueError("requires six hidden constants")
    start = time.perf_counter()
    old, target, sites, _ = task.generate(seed, n, wide=True)
    old, target = oracle.validate(old), oracle.validate(target)
    header, cues = lowering.encode(tok, old, target, sites, kind)
    options = np.arange(10, 100, dtype=np.int32)
    possible = np.zeros((n, 8, len(options)), bool)
    instructions = np.empty((n, 8), np.int32)
    names = ["add", "sub", "xor", "mul"]
    for b in range(n):
        for j in range(8):
            name, k = tok.tok.decode(cues[b, j].tolist()).split()[1:3]
            instructions[b, j] = names.index(name)
            possible[b, j] = (
                (options != old[b, 2 * j + 1]) if k == "?" else (options == int(k))
            )
    assert np.all((possible.sum(-1) == 89).sum(1) == 6)
    first = np.full(n, -1, np.int32)
    visited = np.zeros((n, 8), bool)
    attempts = 0
    for r in range(task.TURNS):
        if (first >= 0).all():
            break
        attempts += int(np.sum(first < 0))
        k = options[possible.argmax(-1)]
        ids = tok.action[
            np.stack([instructions + 10, k // 10, k % 10], 2).reshape(n, 24)
        ]
        env = host_step(oracle, tok, r, bits, target, first, ids)
        cues = lowering.debug_step(tok, kind, target, env, first, visited, cues)
        for b, j in zip(*np.nonzero(env["diagnosis"][:, :, 0])):
            q, want = map(int, env["diagnosis"][b, j, 4:6])
            op = instructions[b, j]
            values = (q + options, q - options, q ^ options, q * options)[op]
            possible[b, j] &= values == want
    assert possible.any(-1).all()
    return dict(
        seconds=time.perf_counter() - start,
        solved_by_turn=np.bincount(first[first >= 0], minlength=4).tolist(),
        exhausted=int(np.sum(first < 0)),
        attempts=attempts,
    )


def contradiction(oracle):
    """Two conflicting requirements for one input cannot both be satisfied."""
    row = task.generate(87, 1)[0]
    a = int(task.scalar(row[0], 0))
    assert oracle.run(row, row, 1)[0, 0] == 2
    required = [(0, a), (0, a ^ 1)]
    first = -1
    for i in range(task.TURNS):
        proposal = task.generate(101 + i, 1)[0][0]
        if all(task.scalar(proposal, x) == y for x, y in required):
            first = i
    assert first == -1
    return dict(required=required, attempts=task.TURNS, first=first)
