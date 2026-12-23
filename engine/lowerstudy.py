"""Same modules and random keys across source languages. No host policy decisions."""

import torch, task, rollout, numpy as np


@torch.inference_mode()
def run():
    e = rollout.Engine(task.download(), 96, 12, kind=0)
    e.capture(False)
    for seed in (575, 576):
        for i in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19):
            e.kind = i
            elapsed, d = e.run(seed, "resident")
            ok = (d["patch"] == d["target"]).reshape(4, e.n, 8, 2).all(-1)
            print(
                seed,
                i,
                np.bincount(d["first"] + 1, minlength=5),
                round(ok[0].mean(), 3),
                round(ok.sum(2).max(0).mean(), 3),
                round(elapsed, 3),
                task.render(d["patch"][0, 0]),
                task.render(d["target"][0]),
                flush=True,
            )


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        run()
