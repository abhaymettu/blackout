"""Paired development experiments on the same source edits and draws."""

import numpy as np
import task, torch, rollout


def requests(tok, old, target, ix):
    base = tok.prompt(old, target, ix)
    rows = [base]
    src = [task.render(s) for s in old]
    dst = [task.render(s) for s in target]

    def pack(texts):
        vals = [tok.encode(t) for t in texts]
        rows.append(
            [([tok.encode(" ")[0]] * (base.shape[1] - len(v))) + v for v in vals]
        )

    def mk(a, b, sites, kind):
        u, v = [int(sites[z]) * 3 for z in (0, 2)]
        pieces = [a[:u], b[u : u + 6], a[u + 6 : v], b[v : v + 6], a[v + 6 :]]
        example = ["+20", "-30+40", "^50*60", "+70^80", "-90"]
        if kind == 0:
            # A source diff. The two edited spans are explicitly marked.
            old = (
                a[:u]
                + "["
                + a[u : u + 6]
                + "]"
                + a[u + 6 : v]
                + "["
                + a[v : v + 6]
                + "]"
                + a[v + 6 :]
            )
            return (
                f"Replace bracketed blocks.\nOld=+20[-10*25]^50*60[^63+22]-90\nNew=-30+40,+70^80\n"
                f"Fixed={''.join(example)}\nOld={old}\nNew={pieces[1]},{pieces[3]}\nFixed="
            )
        if kind == 1:
            return (
                f"Apply both substitutions in this expression.\n{a}\n"
                f"Replace {a[u : u + 6]} with {b[u : u + 6]} and {a[v : v + 6]} with {b[v : v + 6]}."
                f"\nOriginal: {a}\nResult: "
            )
        if kind == 2:
            return (
                f"Concatenate the five fragments, remove | separators.\n{'|'.join(example)}\n"
                f"{''.join(example)}\n{'|'.join(pieces)}\n"
            )
        if kind == 3:

            def skeleton(a, u, v):
                return a[:u] + "(A)" + a[u + 6 : v] + "(B)" + a[v + 6 :]

            return (
                "Expand A and B in this code.\nA=-30+40\nB=+70^80\n"
                f"+20(A)^50*60(B)-90\n{''.join(example)}\n"
                f"A={pieces[1]}\nB={pieces[3]}\n{skeleton(a, u, v)}\n"
            )
        if kind == 4:
            # Source macro substitution followed by a second task of the same shape.
            def holes(a, u, v):
                return a[:u] + "A" + a[u + 6 : v] + "B" + a[v + 6 :]

            return (
                f"A={pieces[1]} B={pieces[3]}\nA+23*66B={pieces[1]}+23*66{pieces[3]}\n"
                f"A={pieces[1]} B={pieces[3]}\n{holes(a, u, v)}="
            )
        if kind == 5:
            return (
                f"Wrong: {a}\nCombine\n"
                + " ".join(s for s in pieces if s)
                + "\nCorrect: "
            )
        if kind == 6:
            return (
                f"Fix code\n{a}\n{b[u : u + 6]} replaces {a[u : u + 6]}\n"
                f"{b[v : v + 6]} replaces {a[v : v + 6]}\n{a}\nCorrected:\n"
            )

    for kind in range(7):
        pack([mk(a, b, i, kind) for a, b, i in zip(src, dst, ix)])
    return np.array(rows, dtype=np.int32)


@torch.inference_mode()
def run():
    task.Tokens.prompt = task.Tokens.original_prompt
    folder = task.download()
    n = 128
    e = rollout.Engine(folder, n, 12)
    original = e.tok.prompt
    e.capture(False)
    for seed in (187, 188):
        e.tok.prompt = original
        raw = task.generate(seed, n)
        p = requests(e.tok, *raw[:3])
        for i, x in enumerate(p):
            e.tok.prompt = lambda *args: x
            _, d = e.run(seed, "resident")
            ok = (d["patch"] == d["target"]).reshape(4, n, 8, 2).all(-1)
            count = np.bincount(d["first"] + 1, minlength=5)
            print(
                seed,
                i,
                count,
                ok[0].mean(),
                ok.sum(2).max(0).mean(),
                task.render(d["patch"][0, 0]),
                task.render(d["target"][0]),
                flush=True,
            )


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        run()
