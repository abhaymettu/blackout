"""Development control. Rotate test values between comparable live failures."""

import json

import numpy as np
import torch

import codec
import task, lowering, reference
from policy import Qwen
from training import batches
from recheck import check_trajectory
from types import SimpleNamespace


def scramble(t, turn, source, feedback):
    # Keep operator names, locations, untouched literals, token count and
    # test inputs. Swap expected outputs only within a given operator and probe.
    d = feedback["diagnosis"]
    q = d[:, :, 4]
    num = 0
    for op in range(4):
        for probe in (0, 1):
            b, j = np.nonzero((source[:, ::2] == op) & (q == probe) & (d[:, :, 0] != 0))
            values = d[b, j, 5]
            for i, k, y in zip(b, j, np.roll(values, 1)):
                num += int(y != d[i, k, 5])
                feedback["next_cues"][i, k] = lowering.unit_tokens(
                    t, op, probe, int(y), 23
                )
    live = np.flatnonzero(feedback["active"] & (feedback["reward"][:, 0] == 0))
    feedback["obs"][live, 1:] = feedback["obs"][np.roll(live, 1), 1:]
    print("sham", turn, "swapped unit outputs", num, "failures", len(live))


@torch.inference_mode()
def study():
    seed, n, bits = 17031, 32, 24
    t, o = codec.tok, codec.o
    model = Qwen(t)
    old, spec, sites, draws = task.generate(seed, n, wide=True)
    old, spec = o.validate(old), o.validate(spec)
    head, cues = lowering.encode(t, old, spec, sites, 23)
    print("development CPU only", seed, n, bits, torch.__version__)
    results = {}
    for sham in (False, True):
        h, c = head, cues
        first = np.full(n, -1, np.int32)
        visited = np.zeros((n, 8), bool)
        turns = []
        for turn in range(task.TURNS):
            x = h
            start = 0
            live = first < 0
            ids = np.zeros((n, 24), np.int32)
            logits = np.zeros((n, 24, 14), np.float32)
            lp = np.zeros((n, 24), np.float32)
            for j in range(24):
                if j % 3 == 0:
                    x = np.column_stack((x, c[:, j // 3]))
                lo, hi = [(10, 14), (1, 10), (0, 10)][j % 3]
                raw = model.forward(torch.from_numpy(x), start)[:, lo:hi]
                start += x.shape[1]
                logits[live, j, lo:hi] = raw.numpy()[live]
                logp = (raw / task.TEMP).log_softmax(-1)
                cdf = logp.exp().cumsum(1).numpy()
                z = (cdf <= draws[turn, :, j, None]).sum(1).clip(max=hi - lo - 1)
                ids[live, j] = t.action[z[live] + lo]
                lp[live, j] = logp.numpy()[np.arange(n), z][live]
                x = ids[:, j : j + 1]
            ret = reference.host_step(o, t, turn, bits, spec, first, ids)
            c = lowering.debug_step(t, 23, spec, ret, first, visited, c)
            if sham:
                scramble(t, turn, spec, ret)
            h = ret["obs"]
            ret.update(ids=ids, logits=logits, logp=lp)
            turns.append(ret)
            print(
                "sham" if sham else "real",
                turn + 1,
                np.bincount(first + 1, minlength=5).tolist(),
                flush=True,
            )
        tape = {k: np.stack([r[k] for r in turns]) for k in turns[0]}
        tape.update(target=spec, prompt=head, cues=cues, draws=draws, first=first)
        stats = check_trajectory(SimpleNamespace(tok=t, oracle=o, bits=bits), tape)
        print("checked", sham, json.dumps(stats), flush=True)
        if not sham:
            for batch in batches(tape, t):
                # Cross-check a full teacher-forced pass from reconstructed model
                # inputs with the autoregressive verifier in a different batch.
                for j in (0, 8, 23):
                    ctx = batch["input_ids"][:2, : batch["positions"][j] + 1]
                    scores = model.forward(torch.from_numpy(ctx), 0).numpy()
                    lo, hi = [(10, 14), (1, 10), (0, 10)][j % 3]
                    gap = np.abs(
                        scores[:, lo:hi]
                        - tape["logits"][batch["turn"], batch["lane"][:2], j, lo:hi]
                    )
                    print("teacher forced", batch["turn"], j, "max", gap.max())
                    assert float(gap.max()) < 2
        results[sham] = tape
    a, b = results[False], results[True]
    assert np.array_equal(a["ids"][0], b["ids"][0])
    print(
        "per-lane first passes, -1 exhausted", a["first"].tolist(), b["first"].tolist()
    )
    print(
        "live tokens",
        int(a["active"].sum()) * 24,
        "real only",
        int(((a["first"] > 0) & (b["first"] < 0)).sum()),
        "sham only",
        int(((b["first"] > 0) & (a["first"] < 0)).sum()),
    )


if __name__ == "__main__":
    study()
