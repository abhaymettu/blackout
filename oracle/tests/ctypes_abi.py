"""Exercise both exported functions in a fresh Python host after a release build."""
import ctypes as C
import json
import subprocess
import tempfile
from pathlib import Path

build = Path(__file__).resolve().parents[1] / "target/release"
cli = build / "blackout"
lib = C.CDLL(str(build / "libblackout.so"))
byte, word = C.c_uint8, C.c_uint32
u8p, u32p = C.POINTER(byte), C.POINTER(word)
lib.bo_check.argtypes = [word, word, u8p, u8p, u32p]
lib.bo_validate.argtypes = [u8p, C.c_size_t, u8p]
lib.bo_check.restype = lib.bo_validate.restype = C.c_int
row = [0, 10, 1, 99, 2, 63, 3, 64, 1, 41, 0, 65, 3, 77, 2, 13]
packed = (byte * 16)(*row)
out = (word * 8)(*range(8))
decoded = (byte * 16)()


def run(*args):
    return subprocess.check_output([cli, *map(str, args)])


def validate(blob):
    buf = (byte * len(blob)).from_buffer_copy(blob)
    return lib.bo_validate(buf, len(buf), decoded)


with tempfile.TemporaryDirectory() as tmp:
    before, after = (Path(tmp) / name for name in ("before.wasm", "after.wasm"))
    run("compile", before, *row)
    assert json.loads(run("inspect", before)) == row
    code = before.read_bytes()
    assert validate(code) == 0 and list(decoded) == row
    for length in range(len(code)):
        assert validate(code[:length]) != 0
    for blob in (b"junk" + code[4:], code + b"\0", code[:-1] + b"\xff", code * 2):
        assert validate(blob) != 0
    assert lib.bo_validate(None, len(code), decoded) != 0
    assert lib.bo_validate(packed, 16, None) != 0
    assert list(decoded) == row
    run("patch", before, after, 2, 0, 64)
    changed = row.copy()
    changed[4:6] = [0, 64]
    updated = after.read_bytes()
    assert len(updated) == len(code) + 1
    assert validate(updated) == 0 and list(decoded) == changed
    assert json.loads(run("inspect", after)) == changed
    assert before.read_bytes() == code
    run("patch", before, after, *changed)
    assert after.read_bytes() == updated

assert lib.bo_check(0, 27, None, None, None) == 0
for bits in (0, 28, 0xFFFFFFFF):
    assert lib.bo_check(1, bits, packed, packed, out) != 0
assert lib.bo_check(1, 1, None, packed, out) != 0
assert lib.bo_check(1, 1, packed, None, out) != 0
assert lib.bo_check(1, 1, packed, packed, None) != 0
both = (byte * 32)(*row, *row)
for pos, bad in ((16, 4), (30, 255), (31, 100), (17, 9)):
    invalid = (byte * 32)(*both)
    invalid[pos] = bad
    assert lib.bo_check(2, 8, both, invalid, out) != 0
    assert lib.bo_check(2, 8, invalid, both, out) != 0
assert list(out) == list(range(8))
for bits in range(1, 28):
    assert lib.bo_check(2, bits, both, both, out) == 0
    assert list(out) == [1 << bits, 0xFFFFFFFF, 0, 0] * 2
print("ctypes, CLI, truncations, invalid batches, pass sentinels for bits 1..27 verified")
