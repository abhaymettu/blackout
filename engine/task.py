"""Independent host task, source editing, grammar and observation codec."""

from pathlib import Path
import hashlib
import numpy as np

MODEL = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
REV = "ea3f2471cf1b1f0db85067f1ef93848e38e88c25"
SHA = "f9523886352217ded3aeeef552b381af79d568c6d49a4b9e423288cea56b0a44"
OPS = "+-^*"
ROT = (5, 11, 17, 7, 13, 3, 19, 23)
HEX = "0123456789abcdef"
TURNS = 4
TEMP = 0.65
ACTIONS = 24


def download():
    from huggingface_hub import snapshot_download

    folder = Path(
        snapshot_download(
            MODEL,
            revision=REV,
            allow_patterns=[
                "config.json",
                "model.safetensors",
                "tokenizer.json",
                "tokenizer_config.json",
            ],
        )
    )
    with open(folder / "model.safetensors", "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != SHA:
        raise ValueError(f"wrong checkpoint {digest}")
    return folder


def render(row):
    return "".join(f"{OPS[int(op)]}{k:02d}" for op, k in np.asarray(row).reshape(8, 2))


def generate(seed, n, draw_seed=None, wide=False):
    """Four disjoint edits to the input program. Replace both opcode and immediate."""
    g = np.random.Generator(np.random.PCG64(seed))
    p = np.empty((n, 8, 2), np.uint8)
    p[:, :, 0] = g.integers(0, 4, (n, 8))
    p[:, :, 1] = g.integers(10, 100, (n, 8))
    target = p.copy()
    # Each request uses two non-adjacent spans of two instructions.
    start = g.integers(0, 3, n)
    end = g.integers(5, 7, n)
    ix = np.stack([start, start + 1, end, end + 1], axis=1)
    if wide:
        # Six independent changes with a gap. Layout is chosen before sampling
        # the new operations. All changed constants are hidden in the main task.
        a = g.integers(0, 2, n)
        c = g.integers(a + 4, 6)
        ix = np.stack([a, a + 1, a + 2, c, c + 1, c + 2], axis=1)
    b = np.arange(n)[:, None]
    target[b, ix, 0] = (p[b, ix, 0] + g.integers(1, 4, ix.shape)) % 4
    target[b, ix, 1] = (
        10 + (p[b, ix, 1].astype(int) - 10 + g.integers(1, 90, ix.shape)) % 90
    )
    if draw_seed is not None:
        g = np.random.Generator(np.random.PCG64(draw_seed))
    return (
        p.reshape(n, 16),
        target.reshape(n, 16),
        ix,
        g.random((TURNS, n, ACTIONS), dtype=np.float32),
    )


class Tokens:
    def __init__(self, folder):
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))

        def one(ch):
            ids = self.encode(ch)
            if len(ids) != 1:
                raise ValueError(ch)
            return ids[0]

        self.action = np.array([one(c) for c in "0123456789" + OPS], np.int32)
        self.hex = np.array([one(c) for c in HEX], np.int32)
        self.template = np.array(
            [0]
            + self.encode("\nFail x=")
            + list(range(-1, -9, -1))
            + self.encode(" want=")
            + list(range(-9, -17, -1))
            + self.encode(" got=")
            + list(range(-17, -25, -1))
            + self.encode("\nFixed="),
            np.int32,
        )
        self.prefix = self.encode(
            "<|im_start|>user\nFix Wasm mix. Each op and two digits updates x before its rotation. "
            "Apply both replacements. Return the whole 8-op string only.\n"
            "Old=+10-20^30*40+50-60^70*80\n-20^30 => *33+48\n-60^70 => +81*99\n"
            "Fixed=+10*33+48*40+50+81*99*80\nOld="
        )
        self.middle = self.encode(" => ")
        self.newline = self.encode("\n")
        self.suffix = self.encode("<|im_end|>\n<|im_start|>assistant\nFixed=")

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def prompt(self, old, target, ix):
        import edits

        return edits.prompt(self, old, target, ix)

    def original_prompt(self, old, target, ix):
        def symbols(row):
            a = row[:, ::2].astype(np.int32) + 10
            k = row[:, 1::2]
            return self.action[
                np.stack([a, k // 10, k % 10], axis=2).reshape(len(row), 24)
            ]

        before, after = symbols(old), symbols(target)
        parts = [self.prefix, before]
        for i in (0, 2):
            j = ix[:, i, None] * 3 + np.arange(6)
            parts.extend(
                [
                    self.newline,
                    np.take_along_axis(before, j, axis=1),
                    self.middle,
                    np.take_along_axis(after, j, axis=1),
                ]
            )
        parts.append(self.suffix)
        return np.concatenate(
            [
                np.broadcast_to(p, (len(old), len(p))) if isinstance(p, list) else p
                for p in parts
            ],
            axis=1,
        ).astype(np.int32)

    def observation(self, last, result, live):
        obs = np.zeros((len(last), len(self.template)), np.int32)
        for b in np.flatnonzero(live):
            _, x, want, got = result[b]

            def field(v):
                return [int(self.hex[int(ch, 16)]) for ch in f"{int(v):08x}"]

            obs[b] = (
                [int(last[b])]
                + self.encode("\nFail x=")
                + field(x)
                + self.encode(" want=")
                + field(want)
                + self.encode(" got=")
                + field(got)
                + self.encode("\nFixed=")
            )
        return obs


def wasm(row):
    """Canonical supported Wasm module with signed LEB i32.const encodings."""
    if len(row) != 16:
        raise ValueError("eight pairs required")
    body = bytearray([0, 0x20, 0])
    for i, (op, k) in enumerate(zip(row[::2], row[1::2])):
        op, k = int(op), int(k)
        if not (0 <= op < 4 and 10 <= k <= 99):
            raise ValueError("invalid patch")
        body.append(0x41)
        body.extend([k] if k < 64 else [k | 0x80, 0])
        body.extend([(0x6A, 0x6B, 0x73, 0x6C)[op], 0x41, ROT[i], 0x77])
    body.append(0x0B)
    return (
        bytes.fromhex(
            "0061736d01000000 01060160017f017f 03020100 070701036d69780000 0a"
        )
        + bytes([len(body) + 2, 1, len(body)])
        + body
    )


def scalar(row, x):
    for i, (op, k) in enumerate(zip(row[::2], row[1::2])):
        k = int(k)
        x = (x + k, x - k, x ^ k, x * k)[op] & 0xFFFFFFFF
        x = ((x << ROT[i]) | (x >> (32 - ROT[i]))) & 0xFFFFFFFF
    return x


def target_gpu(name, cc, memory):
    return (
        "A100" in name
        or "H100" in name
        or (
            "RTX PRO 6000" in name.upper()
            and "BLACKWELL" in name.upper()
            and cc[0] >= 12
            and memory >= 90 * (1 << 30)
        )
    )
