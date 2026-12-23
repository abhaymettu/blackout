"""Development-only PyTorch CPU check. No timing or parity credit.

Set MODEL_DIR, TOKENIZER_DIR and ORACLE.
"""

import os
from pathlib import Path
import time
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
import task, lowering
import numpy as np


def rms(x, w):
    return F.rms_norm(x.float(), (896,), eps=1e-6).to(x.dtype) * w


class Qwen:
    def __init__(self, tok):
        self.w = load_file(str(Path(os.environ["MODEL_DIR"]) / "model.safetensors"))
        self.emb = self.w["model.embed_tokens.weight"]
        self.head = self.emb[tok.action.tolist()].float()
        self.cache = {}
        phase = torch.outer(torch.arange(800), 1.0 / 1e6 ** (torch.arange(32) / 32.0))
        self.cos, self.sin = phase.cos(), phase.sin()

    def forward(self, ids, start):
        b, t = ids.shape
        x = self.emb[ids]

        def rotary(q):
            a, z = q.float().chunk(2, -1)
            c = self.cos[None, start : start + t, None, :]
            s = self.sin[None, start : start + t, None, :]
            return (
                torch.cat((a * c - z * s, a * s + z * c), -1)
                .to(x.dtype)
                .transpose(1, 2)
            )

        mask = torch.ones((t, start + t), dtype=torch.bool).tril(start)
        for j in range(24):

            def get(k):
                return self.w[f"model.layers.{j}.{k}"]

            y = rms(x, get("input_layernorm.weight"))

            def project(k):
                name = "self_attn." + k + "_proj."
                return F.linear(y, get(name + "weight"), get(name + "bias")).view(
                    b, t, -1, 64
                )

            q, k, v = (
                rotary(project("q")),
                rotary(project("k")),
                project("v").transpose(1, 2),
            )
            if start:
                ak, av = self.cache[j]
                k, v = torch.cat((ak, k), 2), torch.cat((av, v), 2)
            self.cache[j] = k, v
            a = F.scaled_dot_product_attention(
                q, k.repeat_interleave(7, 1), v.repeat_interleave(7, 1), attn_mask=mask
            )
            x = x + F.linear(
                a.transpose(1, 2).reshape(b, t, 896), get("self_attn.o_proj.weight")
            )
            y = rms(x, get("post_attention_layernorm.weight"))
            y = F.silu(F.linear(y, get("mlp.gate_proj.weight"))) * F.linear(
                y, get("mlp.up_proj.weight")
            )
            x = x + F.linear(y, get("mlp.down_proj.weight"))
        return F.linear(rms(x[:, -1], self.w["model.norm.weight"]).float(), self.head)


@torch.inference_mode()
def run():
    print("CPU", torch.__version__, torch.backends.cpu.get_cpu_capability(), flush=True)
    tok = codec.tok
    model = Qwen(tok)
    n = 16
    a, b, ix, d = task.generate(861, n, wide=True)
    import reference

    for kind in (20, 21, 22, 23):
        h, c = lowering.encode(tok, a, b, ix, kind)
        first = np.full(n, -1, np.int32)
        visited = np.zeros((n, 8), bool)
        for turn in range(4):
            tick = time.monotonic()
            x = h
            start = 0
            decisions = []
            for j in range(24):
                if j % 3 == 0:
                    x = np.column_stack((x, c[:, j // 3]))
                lo, hi = [(10, 14), (1, 10), (0, 10)][j % 3]
                scores = model.forward(torch.from_numpy(x), start)[:, lo:hi]
                start += x.shape[1]
                p = (scores / task.TEMP).softmax(-1).cumsum(1).numpy()
                z = (p <= d[turn, :, j, None]).sum(1).clip(max=hi - lo - 1) + lo
                decisions.append(z)
                x = tok.action[z, None]
            ids = tok.action[np.stack(decisions, 1)]
            ret = reference.host_step(codec.o, tok, turn, 12, b, first, ids)
            c = lowering.debug_step(tok, kind, b, ret, first, visited, c)
            h = ret["obs"]
            patch = ret["patch"]
            match = (patch == b).reshape(n, 8, 2).all(-1)
            print(
                kind,
                turn,
                np.bincount(first + 1, minlength=5),
                match.mean(),
                task.render(patch[0]),
                task.render(b[0]),
                time.monotonic() - tick,
                flush=True,
            )


if __name__ == "__main__":
    import codec

    run()
