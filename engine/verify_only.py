"""Exercise the full verifier, oracle upload and artifact return without the policy."""

import argparse
from pathlib import Path
import ctypes as C
import numpy as np
import torch
from reference import Oracle
import task


def run():
    p = argparse.ArgumentParser()
    p.add_argument("--oracle", required=True)
    args = p.parse_args()
    o = Oracle(args.oracle)
    lib = C.CDLL("./libdevice.so")
    for bits in (12, 24, 27):
        n = 1024 if bits == 12 else 96
        a, b, _, _ = task.generate(5743, n)
        a[::6] = b[::6]
        # A late witness beyond the old cutoff. Seven XORs and rotations
        # place input bit 26 at bit 5 of the final instruction.
        a[1] = [2, 10] * 7 + [2, 32]
        b[1] = [2, 10] * 7 + [0, 32]
        a = o.validate(a)
        b = o.validate(b)
        res = torch.full((n, 4), -1, device="cuda", dtype=torch.int32)
        arrays = [torch.from_numpy(x).cuda() for x in (a, b, np.full(n, -1, np.int32))]
        arrays.extend([torch.empty(n, 256, 16, dtype=torch.int32, device="cuda"), res])
        assert (
            lib.verify(None, n, bits, 256, *[C.c_void_p(x.data_ptr()) for x in arrays])
            == 0
        )
        actual = res.cpu().numpy().view(np.uint32)
        expected = o.run(a, b, bits)
        np.testing.assert_array_equal(actual, expected)
        assert int(actual[1, 1]) == (1 << 26 if bits == 27 else 0xFFFFFFFF)
        assert int(actual[1, 0]) == 1 << min(bits, 26)
        print("boundary", bits, actual[1].tolist(), flush=True)
        np.savez(
            Path("evidence") / f"vm-{bits}.npz",
            a=a,
            b=b,
            actual=actual,
            expected=expected,
        )
        print("GPU vs Wasmtime exact", n, bits, flush=True)


if __name__ == "__main__":
    run()
