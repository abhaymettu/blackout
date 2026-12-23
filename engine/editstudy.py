"""Prompt ablation. Every edit pair uses identical operand ranges and programs."""

import task, torch, rollout, numpy as np


def format_edit(a, b, sites, kind):
    u, v = [int(sites[z]) * 3 for z in (0, 2)]
    pre, new1, mid, new2, post = (
        a[:u],
        b[u : u + 6],
        a[u + 6 : v],
        b[v : v + 6],
        a[v + 6 :],
    )
    cut1, cut2 = a[u : u + 6], a[v : v + 6]
    flat = " ".join(s for s in (pre, new1, mid, new2, post) if s)
    if kind == 0:
        return f"Wrong: {a}\nCombine\n{flat}\nCorrect: "
    if kind == 1:
        return f"Wrong: {a}\nPatch: {cut1} => {new1}, {cut2} => {new2}\nCorrect: "
    if kind == 2:
        return f"Wrong: {a}\nFix: {pre} [{cut1}->{new1}] {mid} [{cut2}->{new2}] {post}\nCorrect: "
    if kind == 3:
        return f"Wrong: {a}\nRemove {cut1} and {cut2}.\nReplace: {pre} {new1} {mid} {new2} {post}\nCorrect: "
    if kind == 4:
        return f"Wrong: {a}\nFix: {pre} ({new1}) {mid} ({new2}) {post}\nCorrect: "
    if kind == 5:
        return f"Wrong: {a}\nPatch: {new1} and {new2}\nCombine\n{pre} ___ {mid} ___ {post}\nCorrect: "
    if kind == 6:
        return f"Wrong: {a}\nChanges: {cut1} -> {new1} and {cut2} -> {new2}\nCode: {pre}{cut1} {mid}{cut2}{post}\nCorrect: "
    if kind == 7:
        return f"Wrong: {a}\nReplace: {cut1} by {new1} and {cut2} by {new2}\nFixed: "
    if kind == 8:
        return f"Wrong: {a}\nEdit: {pre} {cut1}/{new1} {mid} {cut2}/{new2} {post}\nCorrect: "
    if kind == 9:
        return f"Wrong: {a}\nKeep {pre} replace {cut1} with {new1} keep {mid} replace {cut2} with {new2} keep {post}\nCorrect: "
    raise ValueError(kind)


def encode(tok, old, target, ix, kind, width):
    prompt = []
    for a, b, s in zip(old, target, ix):
        txt = format_edit(task.render(a), task.render(b), s, kind)
        ids = tok.encode(txt)
        assert len(ids) <= width
        prompt.append([tok.encode(" ")[0]] * (width - len(ids)) + ids)
    return np.array(prompt, np.int32)


@torch.inference_mode()
def run():
    task.Tokens.prompt = task.Tokens.original_prompt
    n = 144
    e = rollout.Engine(task.download(), n, 12)
    e.capture(False)
    for seed in (286, 287):
        raw = task.generate(seed, n)
        for i in range(10):
            p = encode(e.tok, *raw[:3], i, e.prompt_len)
            e.tok.prompt = lambda *args: p
            _, d = e.run(seed, "resident")
            ok = (d["patch"] == d["target"]).reshape(4, n, 8, 2).all(-1)
            print(
                seed,
                i,
                np.bincount(d["first"] + 1, minlength=5),
                round(ok[0].mean(), 3),
                round(ok.sum(2).max(0).mean(), 3),
                flush=True,
            )


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        run()
