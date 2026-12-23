"""Freeze sources and derive the outsider seed panel after the tree is fixed."""

import argparse
import datetime
import hashlib
import json
from pathlib import Path
import secrets
import subprocess
import sys
from zoneinfo import ZoneInfo

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "engine"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def git(*args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def seeds(nonce):
    # An external party can supply any new text after reviewing the build.
    return [
        int.from_bytes(
            hashlib.sha256(f"blackout-v1/{i}/{nonce}".encode()).digest()[:8], "big"
        )
        for i in range(20)
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--oracle", type=Path, required=True)
    p.add_argument("--kind", type=int, required=True)
    p.add_argument("--nonce")
    p.add_argument("--bits", type=int, choices=(24, 27), default=24)
    p.add_argument("--paired-width", action="store_true")
    args = p.parse_args()
    if git("status", "--porcelain", "--untracked-files=all"):
        raise SystemExit("dirty build")
    submitted = {
        p.relative_to(root).as_posix(): sha(p)
        for p in sorted((root / "engine").iterdir())
        if p.suffix in {".py", ".cu"}
    }
    model = (root / "engine/task.py").read_text().split('SHA = "')[1].split('"')[0]
    freeze = dict(
        commit=git("rev-parse", "HEAD"),
        tree=git("rev-parse", "HEAD^{tree}"),
        source=submitted,
        oracle=sha(args.oracle),
        model=model,
        kind=args.kind,
        n=1024,
        bits=args.bits,
        paired_width=args.paired_width,
        turns=4,
        p95_limit=10,
        throughput_floor=5,
        ct=datetime.datetime.now(ZoneInfo("America/Chicago")).isoformat(),
    )
    nonce = args.nonce or secrets.token_hex(32)
    panel = seeds(nonce)
    assert len(set(panel)) == 20 and min(panel) > 1000000
    with args.file.open("x") as out:
        json.dump(
            dict(freeze=freeze, nonce=nonce, provided=bool(args.nonce), seeds=panel),
            out,
            indent=2,
        )
    print(*panel)


if __name__ == "__main__":
    main()
