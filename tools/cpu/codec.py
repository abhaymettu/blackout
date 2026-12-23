"""Token codec and first host step, checked on 1,024 programs. Set TOKENIZER_DIR and ORACLE."""

import os
from pathlib import Path
import numpy as np
import task, lowering, reference

tok = task.Tokens(Path(os.environ["TOKENIZER_DIR"]))
print("width", len(tok.template), tok.action, tok.hex, flush=True)
old, target, sites, _ = task.generate(452, 1024)
for i in range(12):
    header, cues = lowering.encode(tok, old, target, sites, i)
    print(
        i,
        header.shape,
        cues.shape,
        tok.tok.decode(header[0].tolist()).strip(),
        *[tok.tok.decode(s.tolist()).strip() for s in cues[0]],
        flush=True,
    )
print("old", tok.prompt(old, target, sites).shape)
print("original", tok.original_prompt(old, target, sites).shape)
o = reference.Oracle(Path(os.environ["ORACLE"]).resolve())
np.testing.assert_array_equal(o.validate(old), old)
np.testing.assert_array_equal(o.validate(target), target)
ids = np.empty((1024, 24), np.int32)
for i, row in enumerate(old):
    ids[i] = [tok.encode(x)[0] for x in task.render(row)]
first = np.full(1024, -1, np.int32)
out = reference.host_step(o, tok, 0, 12, target, first, ids)
np.testing.assert_array_equal(out["patch"], old)
for i, obs in enumerate(out["obs"]):
    _, x, y, z = out["result"][i].view(np.uint32)
    if first[i] < 0:
        assert (
            tok.tok.decode(obs[1:].tolist())
            == f"\nFail x={x:08x} want={y:08x} got={z:08x}\nFixed="
        )
print("verified", len(first))
