"""Development checks, excluded from all timing panels."""

import time, sys
import numpy as np
import torch
import task, rollout
from model import Kernels, Policy


def calibrate(folder):
    from transformers import Qwen2ForCausalLM

    tok = task.Tokens(folder)
    ids = torch.as_tensor(
        tok.prompt(*task.generate(31, 4)[:3]), device="cuda", dtype=torch.int32
    )
    model = Policy(folder, tok, len(ids), ids.shape[1], Kernels())
    own = model.forward(ids, 0)
    model.forward(ids[:, :-1].contiguous(), 0)
    last = model.forward(ids[:, -1:], ids.shape[1] - 1)
    hf = (
        Qwen2ForCausalLM.from_pretrained(
            folder,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="eager",
        )
        .to("cuda")
        .eval()
    )
    ref = (
        hf(ids.long(), use_cache=False, logits_to_keep=1)
        .logits[:, 0, tok.action.tolist()]
        .float()
    )
    for x in [own, last]:
        diff = (x[:, :14] - ref).abs()
        print(
            "HF",
            diff.mean().item(),
            diff.max().item(),
            ref[:, 10:].argmax(1).tolist(),
            x[:, 10:14].argmax(1).tolist(),
            flush=True,
        )
        assert diff.max().item() < 2.0


@torch.inference_mode()
def run():
    folder = task.download()
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    bits = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    with torch.cuda.stream(torch.cuda.Stream()):
        calibrate(folder)
        torch.cuda.empty_cache()
        t = time.perf_counter()
        print("init", n, bits, flush=True)
        e = rollout.Engine(folder, n, bits)
        e.capture()
        print(
            "captured",
            time.perf_counter() - t,
            e.topologies,
            torch.cuda.max_memory_allocated(),
            flush=True,
        )
        seconds, data = e.run(987, "resident")
        print(
            "resident", seconds, np.bincount(data["first"] + 1, minlength=5), flush=True
        )
        for i in range(min(4, n)):
            print(
                "task",
                task.render(data["old"][i]),
                task.render(data["target"][i]),
                "got",
                [task.render(row[i]) for row in data["patch"] if row[i, 1] > 0],
            )
        seconds, ref = e.run(987, "stepped")
        rollout.equal(data, ref)
        print("stepped equal", seconds, rollout.observe(e, 987, ref))


if __name__ == "__main__":
    run()
