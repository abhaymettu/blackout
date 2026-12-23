"""Use one short lease for layout checks and a full-size smoke run."""

from pathlib import Path
import numpy as np
import subprocess as sp
import sys
import json


def run(*args):
    sp.run([sys.executable, "-u", *args], check=True)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--oracle":
        raise ValueError("supply --oracle")
    run("diagnostics.py", *sys.argv[1:])
    count = {}
    for f in sorted(Path("evidence").glob("debug-861-*.npz")):
        i = int(f.stem.split("-")[-1])
        if i >= 24:
            continue
        with np.load(f) as d:
            count[i] = int(np.sum(d["first"] > 0))
    print("hidden constants", count, flush=True)
    kind = max(count, key=count.get)
    Path("evidence/selection.json").write_text(json.dumps(count))
    run(
        "campaign.py",
        "--n",
        "1024",
        "--seed",
        "12161",
        "--kind",
        str(kind),
        *sys.argv[1:],
    )
