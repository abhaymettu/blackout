# Working on Blackout

[README.md](README.md) explains the project, [REPORT.md](REPORT.md) the measurements, [SPEC.md](SPEC.md) the rules they were run under.

## Where things are

| Path | What it is |
|---|---|
| `engine/rollout.py`, `engine/kernels.cu` | The captured graph and its CUDA kernels |
| `engine/bench.py`, `engine/campaign.py` | One timed run, and the sequence of runs that makes a panel |
| `engine/stop.py` | The supervisor that suspends the launcher |
| `engine/task.py`, `engine/lowering.py`, `engine/reference.py` | Task generator, prompts and unit tests, CPU environment |
| `engine/recheck.py` | CPU replay of a saved tape. Imports no Torch or CUDA |
| `engine/training.py` | Turns a tape into training batches |
| `oracle/` | Rust and Wasmtime reference checker, C ABI and CLI. See [oracle/README.md](oracle/README.md) |
| `tools/` | Freezing, auditing, display. `tools/linux.sh` is the GPU entry point |
| `results/` | Recorded runs, read-only |

`engine/development.py`, `diagnostics.py`, `editstudy.py`, `lowerstudy.py`, `pilot.py`, `prompts.py` and `smoke.py` are development studies. They stay because the recorded source hashes cover them.

## Checks without a GPU

Any OS, Python 3.11+, standard library only, about a second:

```sh
python3 tools/test_audit.py    # 6 tests, OK
python3 tools/published.py     # tables, then "Every engine file matches ..."
```

Linux x86-64 with Rust, a C compiler, curl and network access. The first run compiles Wasmtime, which takes several minutes:

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-cpu.txt
bash tools/cpu/check.sh /tmp/blackout-check    # ends "ALL CPU CHECKS PASSED"
```

The output directory must be new. The script builds the oracle, runs `cargo test` and the C ABI test, downloads the pinned `tokenizer.json`, and replays `results/a100/stop` through Wasmtime. Expect `563` solves there: `[0, 121, 389, 53]` with 461 exhausted. It then runs the process-suspension, unit-test, deterministic-solver and corrupted-tape fixtures.

To run one piece again, reuse the build and tokenizer:

```sh
python3 engine/recheck.py results/a100/stop \
    --oracle oracle/target/release/libblackout.so --tokenizer /tmp/blackout-check
```

The oracle also builds on its own with `cargo build --release --locked` in `oracle/`. macOS can run the first block. The suspension fixture and the `.so` paths need Linux.

## Runs that need a GPU

Linux x86-64, CUDA 13 with nvcc, a BF16-capable device, and the Python packages listed in the README. The checkpoint download is about 1 GB. Every command needs a new output directory.

```sh
lib=$PWD/oracle/target/release/libblackout.so
bash tools/linux.sh demo /tmp/blackout-demo "$lib"       # suspension demo, 24-bit
bash tools/linux.sh panel OUT "$lib" FREEZE.json         # 20 seeds, A100, H100 or 96 GB Blackwell only
```

Audit a panel afterwards. Only the second command needs the tokenizer and oracle, and neither needs a GPU:

```sh
python3 tools/audit.py FREEZE.json OUT/evidence
python3 engine/recheck.py OUT/evidence/panel --oracle "$lib" --tokenizer TOKENIZER_DIR
```

`tools/audit.py` and the panel exit 1 when a run misses 10 s p95 or 5× speedup. That is a recorded result. A traceback means the evidence is invalid. `tools/repair_stats.py OUT/evidence/panel` counts what changed between attempts, and `tools/compare_widths.py OUT/evidence` compares a run made with `--paired-width`.

The demo sends `SIGSTOP` to its own child process and always resumes it. It never signals anything else.

## Invariants

- **`engine/` is frozen.** Every `.py` and `.cu` file there matches the hashes in `results/*/freeze.json`. Any edit, including formatting, makes `tools/published.py` fail and detaches the published numbers from the code. A change there needs a new freeze, new panels and new results.
- **`results/` is a record.** Add a new run beside the old ones. Never edit a recorded value.
- The three execution paths must agree byte for byte. Never loosen that comparison to make a run pass.
- Freeze from a clean checkout, before choosing the nonce. `tools/freeze.py` refuses a dirty tree. Keep every trial, including slow ones.
- Seeds are 64-bit integers. Pass them as decimal strings. A float round trip changes them.
- Python assertions are the checks. Never run with `-O`.

## Describing results

- Name the GPU, CPU thread count and input range beside any speedup.
- The stepped arm measures launch overhead. It reads nothing back between turns.
- The agents repair from unit-test results. Hiding the counterexample left the solve count almost unchanged.
- The device evaluates 16-byte rows with fixed rotations. It parses no Wasm.
- A pass covers the tested input range.
