"""Real Linux process-control fixture. No GPU or launcher claim."""

import mmap
import os
import signal
import subprocess
import sys
import threading
import time

from stop import stopped


def idle():
    while True:
        time.sleep(0.1)


def child(fd):
    """Two threads, one of them ticking a shared byte until told to leave."""
    threading.Thread(target=idle, daemon=True).start()
    with mmap.mmap(fd, 4096) as page:
        while page[0] == 0:
            page[1] = (page[1] + 1) % 256
            time.sleep(0.001)


def accepted(pid):
    try:
        return stopped(pid) > 0
    except RuntimeError:
        return False


def main():
    fd = os.memfd_create("host-only-fixture")
    os.ftruncate(fd, 4096)
    argv = [sys.executable, __file__, str(fd)]
    with (
        mmap.mmap(fd, 4096) as page,
        subprocess.Popen(argv, pass_fds=(fd,)) as proc,
    ):
        pid = proc.pid
        try:
            while not page[1]:
                time.sleep(0.0002)
            assert not accepted(pid), "accepted running child"
            os.kill(pid, signal.SIGSTOP)
            _, status = os.waitpid(pid, os.WUNTRACED)
            assert os.WIFSTOPPED(status) and os.WSTOPSIG(status) == signal.SIGSTOP
            assert stopped(pid) == 2
            v = page[1]
            time.sleep(0.04)
            assert page[1] == v and stopped(pid) == 2
            print("two real Linux threads suspended, negative control rejected", v)
        finally:
            page[0] = 1
            os.kill(pid, signal.SIGCONT)
        assert proc.wait() == 0
    print("SIGCONT followed by clean exit. No GPU in this test.")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        child(int(sys.argv[1]))
    else:
        main()
