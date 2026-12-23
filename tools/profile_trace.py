"""Account for every kernel in the separate, instrumented graph replay."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path


def category(name):
    family = name.split("(")[0]
    if "flash_fwd" in family:
        return "attention"
    if "gemm" in family.lower() or "cutlass" in family.lower():
        return "GEMM"
    if "CUDAFunctor_add" in family:
        return "residual"
    for keyword, tag in [
        ("swiglu_kernel", "SwiGLU"),
        ("norm_kernel", "normalization"),
        ("rope_kernel", "RoPE"),
        ("verify_kernel", "Wasm"),
        ("reduce_kernel", "Wasm"),
        ("sample_kernel", "sampler"),
        ("feedback_kernel", "feedback"),
        ("debug_kernel", "feedback"),
        ("stamp_kernel", "witness"),
    ]:
        if keyword in family:
            return tag
    return "other"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stop", type=Path)
    a = p.parse_args()
    meta = json.loads((a.stop / "meta.json").read_text())
    log = json.loads((a.stop / "launch.json").read_text())
    kernels = [e for e in log["traceEvents"] if e.get("cat") == "kernel"]
    info = meta["topologies"]["resident"]
    assert info["kernels"] == info["nodes"] == len(kernels)
    assert len({e["args"]["stream"] for e in kernels}) == 1
    duration = Counter()
    count = Counter()
    for e in kernels:
        family = category(e["name"])
        count[family] += 1
        duration[family] += e["dur"] * 1e-3
    total = math.fsum(duration.values())
    span = (
        max(e["ts"] + e["dur"] for e in kernels) - min(e["ts"] for e in kernels)
    ) * 1e-3
    print(meta["device"], meta["bits"], "bits")
    print("Profiled replay, separate from paired timing")
    print("category     kernels        ms     share")
    for key, ms in duration.most_common():
        print(f"{key:14s} {count[key]:5d} {ms:9.3f} {100 * ms / total:8.2f}%")
    print(
        "total kernels",
        len(kernels),
        "busy ms",
        round(total, 3),
        "span ms",
        round(span, 3),
    )
    print("Untraced, stepped CUDA event measurements on seed 786")
    for name, measured in meta["profile"].items():
        print(name, *(round(x, 3) for x in measured), "sum", round(sum(measured), 3))
    n = meta["n"]
    positions = meta["positions"] * 4 - 3 * 12
    dense = 2 * 24 * (896 * 1152 + 896**2 + 3 * 896 * 4864) * positions * n
    print("Dense BF16 projections per full graph", dense, "FLOP")
    print("SwiGLU input and output", 24 * 3 * 4864 * 2 * positions * n, "logical bytes")
    print("BF16 KV", meta["kv_bytes"], "bytes")


if __name__ == "__main__":
    main()
