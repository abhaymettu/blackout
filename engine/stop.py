"""One independent Linux supervisor and one isolated workload launcher."""

import json, mmap, os, signal, socket, struct, subprocess, sys, time
from pathlib import Path

import task

PAGE = 4096
PACK = struct.Struct("<" + "Q" * (1 + 3 * (task.TURNS + 1)))


def stopped(pid):
    states = []
    for status in (Path("/proc") / str(pid) / "task").glob("*/status"):
        states.append(
            next(
                line.split()[1]
                for line in status.read_text().splitlines()
                if line.startswith("State:")
            )
        )
    if not states or set(states) != {"T"}:
        raise RuntimeError(f"launcher state {states}")
    return len(states)


def snapshot(page):
    raw = PACK.unpack_from(page)
    return raw[0], [list(raw[1 + 3 * i : 4 + 3 * i]) for i in range(raw[0])]


class Witness:
    def __init__(self, fd, memfd):
        self.sock = socket.socket(fileno=fd)
        self.sock.settimeout(120)
        self.page = mmap.mmap(memfd, PAGE)
        import torch

        self.done = torch.cuda.Event(interprocess=True, enable_timing=False)

    def ready(self):
        self.page[:] = bytes(PAGE)
        self.sock.sendall(self.done.ipc_handle())
        if self.sock.recv(5, socket.MSG_WAITALL) != b"ready":
            raise RuntimeError("missing event import")

    def launched(self):
        self.done.record()
        self.sock.sendall(b"queued")
        if self.sock.recv(4, socket.MSG_WAITALL) != b"done":
            raise RuntimeError("no completion witness")


def supervise(args, path, n):
    import contextlib
    import torch

    path = Path(path)
    fd = os.memfd_create("progress")
    os.ftruncate(fd, PAGE)
    a, b = socket.socketpair()
    with a, b, mmap.mmap(fd, PAGE) as page:
        a.settimeout(360)
        proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "bench.py",
                *args,
                "--witness",
                str(b.fileno()),
                str(fd),
            ],
            pass_fds=(b.fileno(), fd),
        )
        b.close()
        proof = dict(pid=proc.pid, n=n, supervisor=os.getpid())
        sent = False
        try:
            handle = a.recv(64, socket.MSG_WAITALL)
            if len(handle) != 64:
                raise RuntimeError("launcher failed before ready")
            torch.cuda.init()
            event = torch.cuda.Event.from_ipc_handle(0, handle)
            t = time.monotonic_ns()
            proof["start_ns"] = t
            print(f"READY    {n} agents, launcher PID {proc.pid}", flush=True)
            a.sendall(b"ready")
            if a.recv(6, socket.MSG_WAITALL) != b"queued":
                raise RuntimeError("launch error")
            while not snapshot(page)[0]:
                if time.monotonic_ns() - t > 30e9:
                    raise TimeoutError("no GPU start")
                time.sleep(0.0001)
            os.kill(proc.pid, signal.SIGSTOP)
            sent = True
            pid, status = os.waitpid(proc.pid, os.WUNTRACED)
            if (
                pid != proc.pid
                or not os.WIFSTOPPED(status)
                or os.WSTOPSIG(status) != signal.SIGSTOP
            ):
                raise RuntimeError("no stopped transition")
            proof["stop_ns"] = time.monotonic_ns()
            proof["threads_at_stop"] = stopped(proc.pid)
            proof["at_stop"] = snapshot(page)
            proof["ipc_pending"] = not event.query()
            if proof["at_stop"][0] != 1 or not proof["ipc_pending"]:
                raise RuntimeError("late stop")
            print(
                f"STOPPED  all {proof['threads_at_stop']} threads, graph pending, no completed turns",
                flush=True,
            )
            seen = 1
            proof["samples"] = []
            while not event.query():
                now = time.monotonic_ns()
                if now - t > 120e9:
                    raise TimeoutError("IPC event pending while stopped")
                step, rows = snapshot(page)
                if step > seen:
                    proof["samples"].append([now, step, rows[-1]])
                    print(
                        f"GPU      turn {step - 1}  solved {rows[-1][1]}  failed {rows[-1][2]}  elapsed {(now - t) / 1e9:.3f}s",
                        flush=True,
                    )
                    seen = step
                time.sleep(0.001)
            proof["ipc_complete_ns"] = time.monotonic_ns()
            proof["threads_at_completion"] = stopped(proc.pid)
            step, rows = snapshot(page)
            proof["completed"] = (step, rows)
            if step != task.TURNS + 1 or any(
                a[0] >= b[0] for a, b in zip(rows, rows[1:])
            ):
                raise RuntimeError("incomplete stamps")
            if sum(row[2] > 0 for row in rows[1:-1]) < 2:
                raise RuntimeError("insufficient feedback")
            if rows[-1][1] <= rows[1][1]:
                raise RuntimeError("no new solves after feedback")
            if rows[-1][1] + rows[-1][2] != n:
                raise RuntimeError("missing lanes")
            print(
                f"COMPLETE {rows[-1][1]} solved, {rows[-1][2]} exhausted, launcher still stopped",
                flush=True,
            )
            proof["verified"] = True
            os.kill(proc.pid, signal.SIGCONT)
            sent = False
            proof["resume_ns"] = time.monotonic_ns()
            a.sendall(b"done")
            if proc.wait() != 0:
                raise RuntimeError("launcher output failed")
            print("STOP", json.dumps(proof), flush=True)
        except BaseException as err:
            proof["verified"] = False
            proof["error"] = str(err)
            raise
        finally:
            if sent:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(proc.pid, signal.SIGCONT)
            a.close()
            if proc.poll() is None:
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait()
            path.write_text(json.dumps(proof, indent=2))
            os.close(fd)
