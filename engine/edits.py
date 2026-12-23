"""Generate a diff with two replacements. The old spans remain in the diff."""

import numpy as np
import task


def prompt(tokens, old, target, sites):
    ids = []
    for a, b, s in zip(old, target, sites):
        x, y = task.render(a), task.render(b)
        u, v = (int(s[i]) * 3 for i in (0, 2))
        txt = (
            f"Wrong: {x}\nFix: {x[:u]} [{x[u : u + 6]}->{y[u : u + 6]}] "
            f"{x[u + 6 : v]} [{x[v : v + 6]}->{y[v : v + 6]}] {x[v + 6 :]}\nCorrect: "
        )
        t = tokens.encode(txt)
        if len(t) > 96:
            raise ValueError("diff width")
        ids.append([tokens.encode(" ")[0]] * (96 - len(t)) + t)
    return np.array(ids, np.int32)
