"""Lower expression trees into eight Wasm immediates and operators."""

import numpy as np
import task

WIDTH = 13
HEADER = 48


def source(row, sites, kind):
    # Independent source expressions at all sites. For selected replacements,
    # the requested immediate is the sum of two smaller constants.
    folded = set(sites[::2]) if kind >= 4 else set()
    if kind >= 20:
        folded = set(sites)
    if 8 <= kind < 12:
        folded = set(sites)
    for j, (op, k) in enumerate(row.reshape(8, 2)):
        op, k = int(op), int(k)
        name = ("add", "sub", "xor", "mul")[op]
        if kind >= 20:
            style = (kind - 20) // 4
            if j in folded:
                lit = (
                    "?",
                    f"{k // 10}*10+{k % 10}",
                    f"{k // 10}_{k % 10}",
                    f"{k // 10} {k % 10}",
                    f"{k // 10}0+{k % 10}",
                    str(k),
                )[style % 6]
            else:
                lit = str(k)
            yield f"\n# {name} {lit}\nx=x"
            continue
        a = 1 + (k * 7 + j) % 9
        lit = f"{k - a}+{a}" if j in folded else str(k)
        if kind >= 12:
            if j in folded:
                lit = f"{10 * (k // 10)}+{k % 10}"
            if kind >= 16:
                lit = f"{k // 10}*10+{k % 10}" if j in folded else str(k)
            yield (
                f"\n{name} {lit} => ",
                f"\n{name}({lit})=",
                f"\n# {name} {lit}\nx=x",
                f"\n{name} {lit}\n",
            )[kind % 4]
            continue
        yield (
            f"\n{name}(x,{lit}) = x",
            f"\n# {name} {lit}\nx=x",
            f"\nx {('plus', 'minus', 'xor', 'times')[op]} {lit} = x",
            f"\nx {('+=', '-=', '^=', '*=')[op]} {lit}; x=x",
        )[kind % 4]


def encode(tok, old, target, sites, kind):
    pad = tok.encode(" ")[0]

    from functools import lru_cache

    @lru_cache(maxsize=1536)
    def pre(text, n):
        ids = tok.encode(text)
        if len(ids) > n:
            raise ValueError((text, len(ids), n))
        return [pad] * (n - len(ids)) + ids

    if kind < 12:
        heads = [
            pre(
                "Fix the broken Wasm mixer: "
                + task.render(row)
                + "\nLower each op before rotate:",
                HEADER,
            )
            for row in old
        ]
    else:
        heads = [
            pre(
                "Broken: " + task.render(row) + "\nUse + for add, - sub, ^ xor, * mul.",
                HEADER,
            )
            for row in old
        ]
    cues = [
        [pre(text, WIDTH) for text in source(row, ix, kind)]
        for row, ix in zip(target, sites)
    ]
    return np.array(heads, np.int32), np.array(cues, np.int32)


def test_line(op, x, y, kind):
    name = ("add", "sub", "xor", "mul")[op]
    return (
        f"\n# {name}({x})={y}\nx=x",
        f"\n# {name} {x}->{y}\nx=x",
        f"\n# {name} {x} = {y}\nx=x",
        f"\n# {x}->{y} {name}\nx=x",
    )[(kind - 20) % 4]


def unit_tokens(tok, op, x, y, kind):
    line = test_line(op, x, y, kind)
    t = tok.encode(line)
    if len(t) > WIDTH:
        raise ValueError((line, len(t)))
    return [tok.encode(" ")[0]] * (WIDTH - len(t)) + t


def table(tok, kind):
    return np.asarray(
        [
            unit_tokens(tok, op, x, y, kind)
            for op in range(4)
            for x in range(2)
            for y in range(-99, 101)
        ],
        np.int32,
    )


def debug_step(tok, kind, spec, turn, first, visited, current):
    """Independent scalar trace for the failing input from Wasmtime."""
    trail = np.zeros((len(spec), 8, 7), np.uint32)
    cues = np.zeros_like(current)
    for b in np.flatnonzero(first < 0):
        cues[b] = current[b]
        x = int(turn["result"][b, 1])
        for j in range(8):
            op, k = map(int, spec[b, 2 * j : 2 * j + 2])
            f, m = map(int, turn["patch"][b, 2 * j : 2 * j + 2])

            def apply(v, o, c):
                return (v + c, v - c, v ^ c, v * c)[o] & 0xFFFFFFFF

            want = apply(x, op, k)
            got = apply(x, f, m)
            if want != got:
                q = int(visited[b, j])
                visited[b, j] = True
                y, z = apply(q, op, k), apply(q, f, m)
                trail[b, j] = [j + 1, x, want, got, q, y, z]
                cues[b, j] = unit_tokens(
                    tok, op, q, y - (1 << 32) if y >= 1 << 31 else y, kind
                )
            x = ((want << task.ROT[j]) | (want >> (32 - task.ROT[j]))) & 0xFFFFFFFF
        if not trail[b].any():
            raise ValueError("no divergence for failing witness")
    turn.update(diagnosis=trail.view(np.int32), next_cues=cues)
    return cues
