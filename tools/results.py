"""Generate a portable, offline timing chart and a playback of real STOP events."""

import argparse
import json
from pathlib import Path

from audit import check_stop, read, summarize, trials


def card(folder, label):
    meta = read(folder / "meta.json")
    assert (label == "A100" and "A100" in meta["device"]) or (
        label == "G4" and "RTX PRO 6000 Blackwell" in meta["device"]
    )
    rows = trials(folder)
    assert len(rows) == len(set(meta["seeds"])) == 20
    assert [r["seed"] for r in rows] == meta["seeds"] and all(r["equal"] for r in rows)
    s = summarize(rows)
    data = dict(
        title=f"{label} · {meta['bits']} bit",
        cpu=meta["rayon"],
        p95=s["p95"],
        speedup=s["ratio"],
        seconds=[s["seconds"][k] / 20 for k in ("resident", "stepped", "host")],
        worst=s["worst"],
        seed=str(s["worst_seed"]),
        solved=sum(s["solves"]),
    )
    if folder.name == "panel":
        stop = folder.parent / "stop"
        witness = read(stop / "meta.json")
        assert witness["bits"] == meta["bits"] and witness["device"] == meta["device"]
        p = read(stop / "stop.json")
        (trial,) = trials(stop)
        check_stop(p, trial)
        start = p["start_ns"]
        tape = [(p["stop_ns"], f"SIGSTOP · all {p['threads_at_stop']} threads stopped")]
        for ns, step, row in p["samples"]:
            if step < 5:
                tape.append(
                    (ns, f"Turn {step - 1} · {row[1]} solved · {row[2]} failing")
                )
        _, ok, failed = p["completed"][1][-1]
        tape.extend(
            [
                (
                    p["ipc_complete_ns"],
                    f"Done · {ok} solved · {failed} exhausted · still stopped",
                ),
                (p["resume_ns"], "SIGCONT · launcher resumed"),
            ]
        )
        data["proof"] = [[(ns - start) / 1e9, line] for ns, line in tape]
        data["demoSeed"] = str(trial["seed"])
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--a100", type=Path)
    p.add_argument("--g4", type=Path)
    args = p.parse_args()
    records = []
    if args.a100:
        records.append(card(args.a100 / "panel", "A100"))
    if args.g4:
        records += [card(args.g4 / name, "G4") for name in ("panel", "other")]
    if not records:
        raise ValueError("supply at least one extracted guest evidence directory")
    template = Path(__file__).with_name("results.html.in").read_text()
    data = json.dumps(records, ensure_ascii=False).replace("<", r"\u003c")
    args.output.write_text(template.replace("/*DATA*/[]", data))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    main()
