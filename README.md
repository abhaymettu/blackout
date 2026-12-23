# Blackout

Blackout launches 1,024 coding agents on one GPU and lets them finish without the CPU. The language model, the tests, the feedback and the recorded trajectories share a single CUDA Graph. Linux can stop every thread of the process that launched it, and the agents still work through all four attempts.

![Linux stops all 16 launcher threads at 0.19 seconds. The GPU finishes four attempts at 4.06 seconds with 563 agents solved, before the launcher resumes.](docs/suspension.svg)

On an A100, a warm batch of 1,024 trajectories takes 4.09 seconds at p95. That is 7.34× the throughput of the same GPU policy tested by Wasmtime with 128-bit SIMD on all 12 CPU threads. Every attempt is tested on 16,777,216 inputs, and all 20,480 trajectories match the Wasmtime path byte for byte.

It is a systems experiment for reinforcement learning with verified rewards: what does a rollout look like when the environment lives next to the policy? Each batch comes back with tokens, log probabilities, masks, test results and rewards, ready for a trainer.

## Look at the runs

The measurements are in this repository. Python 3.11 or newer is enough to recompute every headline figure and replay the recorded suspension at its original speed.

```sh
python3 tools/published.py
python3 tools/show.py --recording results/a100
```

```text
0.190s   SIGSTOP   16 stopped threads   IPC event pending
1.209s   Turn 1   0 solved   1024 failing
2.178s   Turn 2   121 solved   903 failing
3.135s   Turn 3   510 solved   514 failing
4.056s   IPC complete   563 solved   461 exhausted   all threads still stopped
4.057s   SIGCONT   reading back the programs
turn 3 *10^29-30*66*89-97+21*14 FAIL x=1 expected 3815409713 got 3815739729
turn 4 *60^29-30*66*89-97+21*14 PASS
```

## What the agents do

Each agent gets a broken program of eight integer operations with six constants hidden. [Qwen2.5-Coder-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct) writes all eight operations as 24 sampled tokens. After a failure, the environment runs a small unit test at each instruction that went wrong and writes the result into the next prompt. Those unit tests carry the repair.

The device evaluates each program as a 16-byte row, eight opcode and constant pairs with fixed rotations, and its verdicts match Wasmtime bit for bit. The host encodes and validates the same programs as real Wasm modules. The GPU never parses Wasm.

## Check it on a CPU

On Linux x86-64 with Rust, a C compiler, curl and Python 3.11 or newer, one command builds the Wasmtime oracle, runs its tests, and replays a complete recorded trajectory batch through it.

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-cpu.txt
bash tools/cpu/check.sh /tmp/blackout-check
```

It ends with `ALL CPU CHECKS PASSED`.

## Run it on a GPU

Use Linux x86-64 with one visible CUDA device that supports BF16, CUDA 13 with nvcc and CUPTI, and Python 3.13 with a CUDA build of PyTorch 2.14.1, NumPy, Hugging Face Hub, Transformers, safetensors and tokenizers. The first run downloads the pinned checkpoint and checks its hash.

```sh
cargo build --locked --release --manifest-path oracle/Cargo.toml
lib=$PWD/oracle/target/release/libblackout.so
bash tools/linux.sh demo /tmp/blackout-demo "$lib"
```

The demo stops its own launcher, watches the GPU finish, then runs the slower CPU comparison and a control with feedback removed. Use `demo27` to test 134,217,728 inputs per attempt.

For a full benchmark, pick your own nonce. It fixes twenty seeds after the code and oracle are hashed. The checkout has to be clean, and the panel accepts an A100, an H100 or a 96 GB RTX PRO 6000 Blackwell.

```sh
work=$(mktemp -d)
python3 tools/freeze.py "$work/freeze.json" --kind 23 --oracle "$lib" --bits 24 --nonce "your own text"
bash tools/linux.sh panel "$work/run" "$lib" "$work/freeze.json"
```

The panel exits nonzero if p95 passes 10 seconds or the speedup falls below 5×, and keeps every trial either way.

## Limits

- The speed comes from testing on the GPU. The single graph has the same launch overhead as eight queued graphs, within 0.04% on A100. Reading results back to the host after every turn cost 2.5% at 24 bits and 1.0% at 27 on an L4.
- The ratio depends on the input range, GPU and CPU. A 48-CPU Blackwell machine measured 9.39× at 27 bits and 2.42× at 24, below the 5× target.
- This is one bounded task with eight instructions and informative tests. A deterministic solver with the same feedback beats the model, 920 to 563 on the demo seed. Passing means every input in the tested range.

[REPORT.md](REPORT.md) has the full measurements and controls. [SPEC.md](SPEC.md) has the rules fixed before the panels. [AGENTS.md](AGENTS.md) is for coding agents working in this repository. MIT licensed.
