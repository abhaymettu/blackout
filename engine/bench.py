"""Private Blackout evaluation driver, with explicit separation of pilots and panels."""

import argparse, json, os, platform, time, sys
from pathlib import Path
import numpy as np
import torch
import rollout, task
from reference import Oracle
from stop import Witness, supervise


from recheck import check_trajectory, panel_summary
import hashlib
import subprocess


def save(folder, seed, data):
    np.savez_compressed(folder / f"{seed}.npz", **data)
    passed = np.flatnonzero(data["first"] >= 0)
    with (folder / f"{seed}.wasm.jsonl").open("w") as f:
        for i in passed:
            r = data["first"][i]
            f.write(
                json.dumps([int(i), int(r), task.wasm(data["patch"][r, i]).hex()])
                + "\n"
            )
    later = np.flatnonzero(data["first"] > 0)
    if len(later):
        b = int(later[0])
        print(
            "repair",
            b,
            "old",
            task.render(data["old"][b]),
            [
                [
                    task.render(data["patch"][r, b]),
                    data["result"][r, b].view(np.uint32).tolist(),
                ]
                for r in range(int(data["first"][b]) + 1)
            ],
            flush=True,
        )


def trace(e, folder):
    e.load(347)
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as p:
        e.graphs["resident"].replay()
        torch.cuda.synchronize()
    path = folder / "launch.json"
    p.export_chrome_trace(str(path))
    events = json.loads(path.read_text())["traceEvents"]
    apis = [
        x["name"] for x in events if x.get("cat") in ("cuda_runtime", "cuda_driver")
    ]
    launches = [a for a in apis if "GraphLaunch" in a]
    copies = [a for a in apis if "Memcpy" in a or "LaunchHostFunc" in a]
    print("trace", launches, copies)
    if len(launches) != 1 or copies:
        raise RuntimeError("ambiguous CUDA launch trace")


@torch.inference_mode()
def execute(a, folder):
    cold = time.perf_counter()
    device = torch.cuda.get_device_properties(0)
    witness = Witness(*a.witness) if a.witness else None
    oracle = Oracle(a.oracle) if a.oracle else None
    panel = a.panel
    if panel:
        if not (
            a.kind in (20, 21, 22, 23)
            and a.n == 1024
            and a.bits in (24, 27)
            and oracle
            and len(a.seeds) == 20
            and len(set(a.seeds)) == 20
            and task.target_gpu(
                device.name, [device.major, device.minor], device.total_memory
            )
        ):
            raise ValueError("ineligible final panel")
    print("DEVICE", device, torch.__version__, torch.version.cuda, flush=True)
    quota = Path("/sys/fs/cgroup/cpu.max")
    cpu_limit = quota.read_text().strip() if quota.exists() else "unknown"
    cores = len(os.sched_getaffinity(0))
    if cpu_limit.split()[0].isdigit():
        us, per = map(int, cpu_limit.split())
        cores = min(cores, max(1, (us + per - 1) // per))
    os.environ.setdefault("RAYON_NUM_THREADS", str(cores))
    checkpoint = task.download()

    def digest(p):
        with open(p, "rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    manifest = {
        str(p): digest(p)
        for p in sorted(
            [*Path().glob("*.py"), Path("kernels.cu"), Path("libdevice.so")]
        )
    }
    if a.oracle:
        manifest["oracle"] = digest(a.oracle)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        manifest[name] = digest(checkpoint / name)
    if (
        manifest["tokenizer.json"]
        != "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
    ):
        raise ValueError("tokenizer file changed")
    (folder / "build.json").write_text(json.dumps(manifest, indent=2))
    e = rollout.Engine(
        checkpoint, a.n, a.bits, oracle, witness.page if witness else None, a.kind
    )
    e.capture()
    print("capture", e.topologies, flush=True)
    meta = dict(
        device=device.name,
        cc=[device.major, device.minor],
        cpu=len(os.sched_getaffinity(0)),
        platform=platform.platform(),
        cpu_limit=cpu_limit,
        rayon=os.environ["RAYON_NUM_THREADS"],
        memory=device.total_memory,
        kv_bytes=e.policy.kv.nbytes,
        positions=e.cap,
        gpu=subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,uuid,driver_version,memory.total,clocks.sm,clocks.mem,power.limit",
                "--format=csv",
            ],
            text=True,
        ),
        nvcc=subprocess.check_output(["nvcc", "--version"], text=True),
        kind=a.kind,
        witness=bool(witness),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        n=a.n,
        bits=a.bits,
        model=task.SHA,
        turns=task.TURNS,
        temp=task.TEMP,
        topologies=e.topologies,
        cold_s=time.perf_counter() - cold,
        peak_bytes=torch.cuda.max_memory_allocated(),
        seeds=a.seeds,
        panel=panel,
    )
    if oracle:
        meta["host_warmup_s"] = e.run(892, "host")[0]
    if a.profile:
        meta["profile"] = profile(e)
    meta["setup_s"] = time.perf_counter() - cold
    print("SETUP", meta["cold_s"], meta["peak_bytes"], flush=True)
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))
    trials = []
    if witness:
        witness.ready()
    for i, seed in enumerate(a.seeds):
        order = ["resident", "host"] if oracle else ["resident"]
        if i % 2 and not witness:
            order.reverse()
        data = {}
        row = dict(seed=seed, order=order)
        for mode in order:
            hook = (
                witness.launched if mode == "resident" and witness and not i else None
            )
            row[mode], data[mode] = e.run(seed, mode, on_launch=hook)
            print("TIME", seed, mode, row[mode], flush=True)
            if hook:
                d = data[mode]
                b = int(np.argmax(d["first"]))
                print("DEMO", b, "broken", task.render(d["old"][b]), flush=True)
                for r in range(int(d["first"][b]) + 1):
                    m, x, w, g = map(int, d["result"][r, b].view(np.uint32))
                    msg = (
                        "PASS"
                        if m == 1 << a.bits
                        else f"FAIL x={x} expected {w} got {g}"
                    )
                    print("turn", r + 1, task.render(d["patch"][r, b]), msg, flush=True)
        row["stepped"], data["stepped"] = e.run(seed, "stepped")
        for mode in order:
            try:
                rollout.equal(data[mode], data["stepped"])
            except Exception:
                for key, val in data.items():
                    np.savez_compressed(folder / f"{seed}.{key}.failed.npz", **val)
                raise
        tape = data["resident"]
        row.update(check_trajectory(e, tape))
        save(folder, seed, tape)
        if not i:
            row["intervention"] = rollout.observe(e, seed, tape)
        if a.control or panel:
            row["feedback_control"] = rollout.feedback_control(e, seed, tape)
        row["equal"] = True
        print("TRIAL", json.dumps(row), flush=True)
        trials.append(row)
        with (folder / "trials.jsonl").open("a") as out:
            out.write(json.dumps(row) + "\n")
    if a.trace:
        trace(e, folder)
    if a.rival:
        import controls

        rival = controls.baseline(oracle, e.tok, a.seeds[0], a.n, a.bits, a.kind)
        rival["contradiction"] = controls.contradiction(oracle)
        print("RIVAL", rival, flush=True)
        (folder / "rival.json").write_text(json.dumps(rival, indent=2))
    if panel:
        stats = panel_summary(trials)
        print("PANEL", stats)
        if (
            stats["p95"] > 10
            or stats["speedup"] < 5
            or not stats["post_feedback"]
            or stats["net_feedback"] <= 0
        ):
            raise RuntimeError("profile and iterate")


def profile(e):
    e.load(786)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2 * task.TURNS + 1)]
    events[0].record()
    for i in range(task.TURNS):
        for j, k in enumerate(("policy", "env")):
            e.graphs[f"{k}{i}"].replay()
            events[2 * i + j + 1].record()
    events[-1].synchronize()
    ms = [a.elapsed_time(b) for a, b in zip(events, events[1:])]
    stats = dict(policy_ms=ms[::2], verify_and_feedback_ms=ms[1::2])
    print("PROFILE", stats, flush=True)
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=1024)
    p.add_argument("--bits", type=int, default=24)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--oracle")
    p.add_argument("--panel", action="store_true")
    p.add_argument("--stop", action="store_true")
    p.add_argument("--kind", type=int, choices=range(68))
    p.add_argument("--rival", action="store_true")
    p.add_argument("--control", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--trace", action="store_true")
    p.add_argument("--witness", type=int, nargs=2)
    p.add_argument("--out", default="evidence")
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("assertions required")
    dst = Path(a.out)
    dst.mkdir(exist_ok=True)
    if a.stop:
        if a.witness or a.panel or len(a.seeds) != 1:
            raise ValueError("one dedicated STOP take")
        supervise([s for s in sys.argv[1:] if s != "--stop"], dst / "stop.json", a.n)
    else:
        if (dst / "meta.json").exists():
            raise FileExistsError(dst)
        with torch.cuda.stream(torch.cuda.Stream()):
            execute(a, dst)


if __name__ == "__main__":
    main()
