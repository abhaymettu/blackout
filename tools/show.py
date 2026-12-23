"""Show the live supervisor's output, or play a labeled recording at original speed."""

import argparse
import json
import sys
import time
from pathlib import Path

from audit import check_stop, read, trials


def recording(evidence):
    proof = read(evidence / "stop/stop.json")
    meta = read(evidence / "stop/meta.json")
    (trial,) = trials(evidence / "stop")
    lines = (evidence / "run.log").read_text().splitlines()
    start = lines.index("STAGE stop")
    end = next(i for i in range(start, len(lines)) if lines[i].startswith("STOP {"))
    assert json.loads(lines[end].split(" ", 1)[1]) == proof
    check_stop(proof, trial)
    assert proof["n"] == meta["n"] and meta["witness"]
    assert trial["equal"] and [trial["seed"]] == meta["seeds"]
    print(
        f"RECORDING   {meta['device']}   {meta['bits']}-bit domain   seed {trial['seed']}",
        flush=True,
    )
    epoch = time.monotonic()

    def emit(ns, line):
        deadline = epoch + (ns - proof["start_ns"]) / 1e9
        time.sleep(max(0, deadline - time.monotonic()))
        print(f"{(ns - proof['start_ns']) / 1e9:5.3f}s   {line}", flush=True)

    emit(proof["start_ns"], f"1,024 live agents   launcher PID {proof['pid']}")
    emit(
        proof["stop_ns"],
        f"SIGSTOP   {proof['threads_at_stop']} stopped threads   IPC event pending",
    )
    for ns, step, row in proof["samples"]:
        assert proof["stop_ns"] <= ns <= proof["ipc_complete_ns"]
        assert row == proof["completed"][1][step - 1]
        emit(ns, f"Turn {step - 1}   {row[1]} solved   {row[2]} failing")
    _, solved, failed = proof["completed"][1][-1]
    assert solved == sum(trial["solved_by_turn"]) and failed == trial["exhausted"]
    emit(
        proof["ipc_complete_ns"],
        f"IPC complete   {solved} solved   {failed} exhausted   all threads still stopped",
    )
    emit(proof["resume_ns"], "SIGCONT   reading back the programs")
    for line in lines[start:end]:
        if line.startswith(("DEMO ", "turn ")):
            print(line)
    print(
        f"Exact paired trajectories   resident {trial['resident']:.3f}s   host {trial['host']:.3f}s"
    )


def live():
    print(
        "LIVE   Loading the model and warming the graph and CPU reference", flush=True
    )
    epoch = None
    complete = passed = False
    for line in sys.stdin:
        if line.startswith("READY "):
            epoch = time.monotonic()
        if epoch is not None and line.startswith(
            ("READY ", "STOPPED ", "GPU ", "COMPLETE ", "DEMO ", "turn ")
        ):
            print(f"{time.monotonic() - epoch:5.3f}s   {line.rstrip()}", flush=True)
        if line.startswith("COMPLETE "):
            complete = True
        if line.startswith("turn ") and line.rstrip().endswith(" PASS"):
            passed = True
            print(
                "Checking the CPU sandbox, feedback control and launch trace",
                flush=True,
            )
        if line.startswith("TRIAL "):
            trial = json.loads(line[6:])
            print(
                f"Exact trajectories {trial['equal']}   resident {trial['resident']:.3f}s   host {trial['host']:.3f}s",
                flush=True,
            )
        if line.startswith(
            (
                "trace ",
                "STOP ",
                "Traceback",
                "RuntimeError",
                "AssertionError",
                "ValueError",
            )
        ):
            print(line.rstrip(), flush=True)
    if not complete or not passed:
        raise RuntimeError("Incomplete demo. See run.log")


def main():
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--recording", type=Path, metavar="EVIDENCE_DIR")
    src.add_argument("--live", action="store_true")
    args = p.parse_args()
    if args.live:
        live()
    else:
        recording(args.recording)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    main()
