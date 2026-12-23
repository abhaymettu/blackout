"""Host-stepped Wasmtime environment. Identical policy kernels, separate control loop."""

import ctypes as C
import numpy as np
import task


class Oracle:
    def __init__(self, library):
        self.lib = C.CDLL(str(library))
        self.lib.bo_check.argtypes = [C.c_uint32, C.c_uint32] + [C.c_void_p] * 3
        self.lib.bo_check.restype = C.c_int
        self.lib.bo_validate.argtypes = [C.c_char_p, C.c_size_t, C.c_void_p]
        self.lib.bo_validate.restype = C.c_int

    def validate(self, programs):
        out = np.empty_like(programs)
        for idx, row in enumerate(programs):
            binary = task.wasm(row)
            if self.lib.bo_validate(binary, len(binary), out[idx].ctypes.data):
                raise ValueError(f"module {idx} rejected")
        np.testing.assert_array_equal(out, programs)
        return out

    def run(self, spec, patch, bits):
        if not (
            spec.shape == patch.shape
            and spec.shape[1] == 16
            and spec.dtype == patch.dtype == np.uint8
            and spec.flags.c_contiguous
            and patch.flags.c_contiguous
            and 1 <= bits <= 27
        ):
            raise ValueError("invalid oracle buffers")
        out = np.zeros((len(spec), 4), np.uint32)
        if len(spec):
            rc = self.lib.bo_check(
                len(spec), bits, spec.ctypes.data, patch.ctypes.data, out.ctypes.data
            )
            if rc:
                raise RuntimeError(f"bo_check returned {rc}")
        return out


def host_step(oracle, tok, turn, bits, spec, first, ids):
    live = first < 0
    lookup = np.full(151936, -1, np.int16)
    lookup[tok.action] = np.arange(len(tok.action))
    patch = np.zeros((len(first), 16), np.uint8)
    a = lookup[ids[live]]
    codes = a[:, 0::3] - 10
    hi = a[:, 1::3]
    lo = a[:, 2::3]
    if np.any((codes < 0) | (codes > 3) | (hi < 1) | (hi > 9) | (lo < 0) | (lo > 9)):
        raise ValueError("grammar")
    patch[live, 0::2] = codes
    patch[live, 1::2] = hi * 10 + lo
    result = np.zeros((len(first), 4), np.uint32)
    result[live] = oracle.run(spec[live], patch[live], bits)
    passed = result[:, 0] == (1 << bits)
    first[passed] = turn
    rewards = np.column_stack([passed, result[:, 0] / (1 << bits)]).astype(np.float32)
    obs = tok.observation(ids[:, -1], result, live & ~passed)
    return dict(
        active=live.astype(np.int32),
        obs=obs,
        result=result.view(np.int32),
        reward=rewards,
        patch=patch,
    )
