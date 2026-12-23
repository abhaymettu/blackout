"""Compare same-seed inputs, repairs and retained outcomes without NumPy."""

import argparse
import ast
from collections import Counter
from pathlib import Path
import struct
from zipfile import ZipFile
from audit import read

FIXED = ("old", "target", "draws", "positions", "prompt", "cues")


def array(z, name, dtype, shape):
    raw = z.read(name + ".npy")
    assert raw[:8] == b"\x93NUMPY\x01\x00"
    end = 10 + int.from_bytes(raw[8:10], "little")
    assert ast.literal_eval(raw[10:end].decode()) == dict(
        descr=dtype, fortran_order=False, shape=shape
    )
    return raw[end:]


def read_first(z):
    return struct.unpack("<1024i", array(z, "first", "<i4", (1024,)))


def run(code, word):
    for op, k, r in zip(
        code[::2], code[1::2], (5, 11, 17, 7, 13, 3, 19, 23), strict=True
    ):
        assert 10 <= k <= 99
        v = (word + k, word - k, word ^ k, word * k)[op] & 0xFFFFFFFF
        word = ((v << r) | (v >> (32 - r))) & 0xFFFFFFFF
    return word


def explain(seed, a, b, lane, turn):
    idx = turn * 1024 + lane
    ref = array(a, "target", "|u1", (1024, 16))[16 * lane : 16 * (lane + 1)]

    def patch(z):
        return array(z, "patch", "|u1", (4, 1024, 16))[idx * 16 : (idx + 1) * 16]

    def result(z):
        return struct.unpack_from(
            "<4I", array(z, "result", "<i4", (4, 1024, 4)), idx * 16
        )

    assert result(a) == (1 << 24, 0xFFFFFFFF, 0, 0)
    if patch(a) != patch(b):
        print("policy changed before success", seed, lane, turn + 1)
        return
    count, x, want, got = result(b)
    assert (1 << 24) <= x < (1 << 27) and x <= count < (1 << 27)
    assert run(ref, x) == want != got == run(patch(a), x)
    assert run(ref, x - 1) == run(patch(a), x - 1)

    def show(code):
        return "".join("+-^*"[op] + str(k) for op, k in zip(code[::2], code[1::2]))

    print(
        "24-bit pass, 27-bit failure",
        dict(
            seed=seed,
            lane=lane,
            turn=turn + 1,
            reference=show(ref),
            candidate=show(patch(a)),
            matches=count,
            first_failure=x,
            expected=want,
            actual=got,
        ),
    )


def compare(d):
    arms = {read(p / "meta.json")["bits"]: p for p in [d / "panel", d / "other"]}
    assert set(arms) == {24, 27}
    left, right = arms[24], arms[27]
    seeds = read(left / "meta.json")["seeds"]
    assert (
        len(set(seeds)) == len(seeds) == 20
        and seeds == read(right / "meta.json")["seeds"]
    )
    counts = Counter()
    for seed in seeds:
        with ZipFile(left / f"{seed}.npz") as a, ZipFile(right / f"{seed}.npz") as b:
            assert set(a.namelist()) == set(b.namelist())
            for k in FIXED:
                assert a.read(k + ".npy") == b.read(k + ".npy"), (seed, k)
            for lane, (x, y) in enumerate(zip(read_first(a), read_first(b))):
                if x >= 0 > y:
                    explain(seed, a, b, lane, x)
                assert -1 <= x < 4 and -1 <= y < 4
                counts["modules"] += 1
                counts["first_changed"] += x != y
                counts["pass_only_24"] += x >= 0 > y
                counts["pass_only_27"] += y >= 0 > x
            for k in a.namelist():
                if a.read(k) != b.read(k):
                    counts["seeds_differing_" + k[:-4]] += 1
            wasm = f"{seed}.wasm.jsonl"
            counts["seeds_differing_binary_lists"] += (left / wasm).read_bytes() != (
                right / wasm
            ).read_bytes()
    print("Identical input arrays", *FIXED)
    print(dict(sorted(counts.items())))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("evidence", type=Path)
    compare(p.parse_args().evidence)
