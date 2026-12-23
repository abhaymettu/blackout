# Blackout Wasmtime oracle

Build in this directory with stable Rust (tested with 1.100.1) and a C linker.
On x86-64 Linux the build produces `target/release/libblackout.so` and the
`blackout` CLI. Wasmtime and its Cranelift backend are linked into the library.

```sh
cargo build --release --locked
bin=target/release/blackout
"$bin" compile before.wasm 0 10 1 99 2 63 3 64 1 41 0 65 3 77 2 13
"$bin" patch before.wasm after.wasm 2 0 64
"$bin" inspect after.wasm
# [0, 10, 1, 99, 0, 64, 3, 64, 1, 41, 0, 65, 3, 77, 2, 13]
```

A single edit takes a zero-based slot, opcode and constant. A complete patch
takes all 16 bytes after the two filenames. Both modes validate the input
module before writing. The compiler emits an import-free `mix(i32) -> i32`
function. `bo_validate` checks Wasm types, decodes the instructions and
requires byte equality with a canonical re-encoding. This rejects additional
exports, metadata, instructions and noncanonical LEB128 encodings.

## Host integration

[blackout.h](blackout.h) defines the C ABI. [tests/ctypes_abi.py](tests/ctypes_abi.py)
shows both calls. Pass live rows only, in matching order. A row consists of
eight interleaved byte pairs `(op, k)`, where `0,1,2,3` mean add, subtract,
xor and multiply and `10 <= k <= 99`. Each operation wraps modulo 2^32 and
rotates left by the corresponding distance in `[5,11,17,7,13,3,19,23]`.

Each call compiles one closed Wasm module per pair. The Wasm loop visits
every input, counts matches and returns the least failing input and both
outputs. It uses scalar instructions below 21 bits and four i32 lanes at
21–27 bits. The vector loop finds the first differing lane by counting
trailing zeros in the mismatch mask and recomputes the witness in scalar
Wasm. Only the engine and Rayon pool persist between calls.

Set `RAYON_NUM_THREADS` before the first call to control CPU parallelism.
Time the entire `bo_check` call, including per-pair compilation and the
single host-to-Wasm call per pair. Report CPU affinity and quota alongside
the thread count.

## Verify

```sh
cargo test --locked --release
python3 tests/ctypes_abi.py
gcc -std=c11 -O3 -Wall -Wextra -Werror -fopenmp tests/reference.c \
    -Ltarget/release -lblackout -o target/reference
LD_LIBRARY_PATH=target/release OMP_WAIT_POLICY=PASSIVE target/reference
```

The C executable exhaustively computes independent scalar answers outside the
timed region. By default it generates a deterministic mix of unchanged rows
and edits. To profile a specific batch, pass two raw files of exactly 1,024
packed rows each, specification first and patch second.
