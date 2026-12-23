"""Compare presentations of unit tests, using identical keys and task sets."""

from pathlib import Path
import torch, task, rollout, lowering, numpy as np, sys
from reference import Oracle


@torch.inference_mode()
def run():
    e = rollout.Engine(task.download(), 128, 12, Oracle(sys.argv[2]), kind=20)
    for i in range(20, 24):
        try:
            lowering.table(e.tok, i)
        except ValueError as err:
            print(err)
    e.capture()
    for seed in (861,):
        for i in [
            20,
            21,
            22,
            23,
            24,
            28,
            32,
            36,
            40,
            25,
            29,
            33,
            37,
            26,
            30,
            34,
            38,
            27,
            31,
            35,
            39,
        ]:
            e.kind = i
            try:
                table = lowering.table(e.tok, i)
            except ValueError as err:
                print("unsupported width", i, err)
                continue
            e.table.copy_(torch.from_numpy(table))
            elapsed, d = e.run(seed, "resident")
            if i == 20:
                rollout.equal(d, e.run(seed, "host")[1])
                print("host exact", e.cap, flush=True)
            ok = (d["patch"] == d["target"]).reshape(4, e.n, 8, 2).all(-1)
            print(
                seed,
                i,
                np.bincount(d["first"] + 1, minlength=5),
                round(ok[0].mean(), 3),
                round(ok.sum(2).max(0).mean(), 3),
                round(elapsed, 3),
                [task.render(p[0]) for p in d["patch"]],
                task.render(d["target"][0]),
                flush=True,
            )
            np.savez_compressed(Path("evidence") / f"debug-{seed}-{i}.npz", **d)


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        run()
