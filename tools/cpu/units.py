"""Test first-divergence diagnostics even when later faults would be hidden."""

import codec
import task, lowering, reference
import numpy as np

tok = codec.tok
for kind in range(20, 24):
    table = lowering.table(tok, kind)
    print(kind, table.shape, flush=True)
    for op in range(4):
        print(lowering.test_line(op, 0, (42, -42, 42, 0)[op], kind), flush=True)
lowering.table_cache = lowering.table(tok, 20)
n = 1024
old, target, ix, _ = task.generate(100052, n, wide=True)
assert (np.diff(ix, axis=1) > 0).all() and (ix[:, 3] - ix[:, 2] > 1).all()
cues = lowering.encode(tok, old, target, ix, 20)[1]
print([tok.tok.decode(c.tolist()) for c in cues[0]])
ids = np.array(
    [
        [tok.action[("0123456789" + task.OPS).index(c)] for c in task.render(row)]
        for row in old
    ]
)
visited = np.zeros((n, 8), bool)
first = np.full(n, -1, np.int32)
for r in range(2):
    ret = reference.host_step(codec.o, tok, r, 12, target, first, ids)
    cues = lowering.debug_step(tok, 20, target, ret, first, visited, cues)
    for b, rows in enumerate(ret["diagnosis"].view(np.uint32)):
        for j, (i, x, y, z, q, w, g) in enumerate(rows):
            if i:
                assert j in ix[b] and i == j + 1 and y != z and q == r
                op, k = map(int, target[b, 2 * j : 2 * j + 2])
                assert w == (r + k, r - k, r ^ k, r * k)[op] & 0xFFFFFFFF
                np.testing.assert_array_equal(
                    cues[b, j],
                    lowering.table_cache[
                        ((op * 2 + r) * 200) + int(ret["diagnosis"][b, j, 5]) + 99
                    ],
                )
    print(r, visited.sum(), np.count_nonzero(ret["diagnosis"][:, :, 0]), flush=True)
