"""BF16 Qwen2 policy with preallocated KV and a constrained tied vocabulary."""

import ctypes as C
import torch
from safetensors.torch import load_file

ptr = C.c_void_p


def arg(x):
    if isinstance(x, torch.Tensor):
        return ptr(x.data_ptr())
    if isinstance(x, float):
        return C.c_float(x)
    return x


class Kernels:
    def __init__(self):
        self.lib = C.CDLL("./libdevice.so")

    def call(self, name, *args):
        stream = ptr(torch.cuda.current_stream().cuda_stream)
        code = getattr(self.lib, name)(stream, *map(arg, args))
        if code:
            raise RuntimeError(f"{name} failed with CUDA code {code}")

    def topology(self, graph):
        counts = (C.c_size_t * 4)()
        err = self.lib.graph_stats(ptr(graph.raw_cuda_graph()), counts)
        if err or counts[3] or not counts[1]:
            raise RuntimeError(f"unexpected topology code={err} counts={list(counts)}")
        return dict(nodes=counts[0], kernels=counts[1], memsets=counts[2])


class Policy:
    def __init__(self, folder, tokens, n, cap, kernels):
        self.ops = kernels
        w = load_file(str(folder / "model.safetensors"), device="cuda:0")
        self.embed = w["model.embed_tokens.weight"]
        assert self.embed.shape == (151936, 896) and self.embed.dtype == torch.bfloat16
        ids = torch.as_tensor(tokens.action.tolist() + [0, 0], device="cuda")
        self.head = self.embed.index_select(0, ids).float()
        self.norm = w["model.norm.weight"]
        self.layers = []
        for i in range(24):

            def get(key):
                return w[f"model.layers.{i}.{key}"]

            def cat(*keys):
                return torch.cat([get(k) for k in keys], dim=0)

            self.layers.append(
                (
                    get("input_layernorm.weight"),
                    cat(*(f"self_attn.{kind}_proj.weight" for kind in "qkv")),
                    cat(*(f"self_attn.{kind}_proj.bias" for kind in "qkv")),
                    get("self_attn.o_proj.weight"),
                    get("post_attention_layernorm.weight"),
                    cat("mlp.gate_proj.weight", "mlp.up_proj.weight"),
                    get("mlp.down_proj.weight"),
                )
            )
        self.cap = cap
        self.n = n
        self.kv = torch.empty(
            (24, 2, n, cap, 2, 64), device="cuda", dtype=torch.bfloat16
        )
        theta = torch.outer(
            torch.arange(cap, dtype=torch.float32, device="cuda"),
            1 / (1e6 ** (torch.arange(32, dtype=torch.float32, device="cuda") / 32)),
        )
        self.trig = torch.cat((theta.cos(), theta.sin()), dim=1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    def rms(self, x, w):
        y = torch.empty_like(x, memory_format=torch.contiguous_format)
        self.ops.call("bo_norm", len(x), x, w, y)
        return y

    def forward(self, ids, base):
        n, width = ids.shape
        rows = n * width
        end = base + width
        assert n == self.n and end <= self.cap
        x = torch.index_select(self.embed, 0, ids.reshape(-1))
        for i, (ln, qkv, bias, o, ln2, gu, down) in enumerate(self.layers):
            packed = torch.mm(self.rms(x, ln), qkv.T)
            q = torch.empty((n, width, 14, 64), device="cuda", dtype=torch.bfloat16)
            k, v = self.kv[i].unbind()
            self.ops.call(
                "rope", rows, width, base, self.cap, packed, bias, self.trig, q, k, v
            )
            att = torch.ops.aten._flash_attention_forward(
                q,
                k[:, :end],
                v[:, :end],
                None,
                None,
                width,
                end,
                0.0,
                True,
                False,
                num_splits=1,
            )[0]
            x = x + torch.mm(att.reshape(rows, 896), o.T)
            h = torch.mm(self.rms(x, ln2), gu.T)
            z = torch.empty((rows, 4864), device="cuda", dtype=torch.bfloat16)
            self.ops.call("gate", rows, h, z)
            x = x + torch.mm(z, down.T)
        last = x.reshape(n, width, 896)[:, -1].contiguous()
        return torch.mm(self.rms(last, self.norm).float(), self.head.T)
