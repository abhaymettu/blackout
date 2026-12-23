"""On one Colab allocation keep the measurement, suspension and controls together."""

from pathlib import Path
import argparse, json, sys, subprocess, time


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--oracle", required=True)
    p.add_argument("--kind", type=int, required=True)
    p.add_argument("--n", type=int, default=1024)
    p.add_argument("--bits", type=int, default=24)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--extra", action="store_true")
    p.add_argument("--panel-seeds", nargs=20, type=int)
    p.add_argument("--nonce-hex")
    p.add_argument("--paired-width", action="store_true")
    a = p.parse_args()
    if a.panel_seeds:
        import hashlib

        nonce = bytes.fromhex(a.nonce_hex or "").decode()
        expected = [
            int.from_bytes(
                hashlib.sha256(f"blackout-v1/{i}/{nonce}".encode()).digest()[:8],
                "big",
            )
            for i in range(20)
        ]
        if not nonce or a.panel_seeds != expected:
            raise ValueError("inexact seed transport")
    out = Path("evidence")
    cmd = [
        sys.executable,
        "-u",
        "bench.py",
        "--oracle",
        a.oracle,
        "--kind",
        str(a.kind),
        "--n",
        str(a.n),
    ]
    stages = []

    def run(name, args):
        start = time.monotonic()
        print("STAGE", name, flush=True)
        rc = subprocess.run(args).returncode
        stages.append(dict(stage=name, exit=rc, seconds=time.monotonic() - start))
        (out / "stages.json").write_text(json.dumps(stages, indent=2))
        return rc == 0

    if not run(
        "verifier", [sys.executable, "-u", "verify_only.py", "--oracle", a.oracle]
    ):
        raise RuntimeError("device oracle mismatch")
    if a.extra:
        run("model", [sys.executable, "-u", "pilot.py", "16", "12"])
    demo = cmd + [
        "--bits",
        str(a.bits),
        "--seeds",
        str(a.seed),
        "--control",
        "--profile",
    ]
    ok = run("stop", demo + ["--out", "evidence/stop", "--stop", "--trace", "--rival"])
    if not ok and not (out / "stop" / "trials.jsonl").exists():
        run("paired", demo + ["--out", "evidence/paired"])
    if a.extra:
        run(
            "sensitivity",
            cmd
            + [
                "--out",
                "evidence/small",
                "--bits",
                "12",
                "--seeds",
                str(a.seed + 1),
                "--profile",
            ],
        )
    if a.panel_seeds:
        if (
            not ok
            or not a.extra
            or a.seed in a.panel_seeds
            or a.seed + 1 in a.panel_seeds
        ):
            raise RuntimeError("dedicated smoke, STOP, and fresh panel required")
        run(
            "panel",
            cmd
            + [
                "--out",
                "evidence/panel",
                "--bits",
                str(a.bits),
                "--panel",
                "--seeds",
                *map(str, a.panel_seeds),
            ],
        )
        if a.paired_width:
            second = 24 if a.bits == 27 else 27
            run(
                "other",
                cmd
                + [
                    "--out",
                    "evidence/other",
                    "--bits",
                    str(second),
                    "--panel",
                    "--seeds",
                    *map(str, a.panel_seeds),
                ],
            )
    if any(s["exit"] for s in stages):
        raise RuntimeError("inspect failed stage and all results")


if __name__ == "__main__":
    main()
