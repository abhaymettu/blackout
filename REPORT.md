# Blackout technical report

One CUDA Graph runs 1,024 multi-turn repair trajectories, including model inference, exhaustive tests, feedback and recording. This report covers what was measured, what each control isolates, and how far the result reaches. `python3 tools/published.py` recomputes the tables marked † from [results/](results).

## Results

### A100, 24-bit range †

Twenty fresh batches of 1,024 distinct programs, one A100-SXM4-80GB, 12 CPU threads. Each attempt is tested on all 16,777,216 inputs. The two timed paths alternate order by seed.

| | Measured |
|---|---:|
| Single graph, summed seconds | 81.660 |
| Eight queued GPU graphs, summed seconds | 81.688 |
| Same GPU policy with CPU Wasmtime, summed seconds | 599.579 |
| Pooled speedup over Wasmtime / lowest batch | 7.342× / 7.194× |
| Single graph p95 / slowest batch, seconds | 4.094 / 4.103 |
| New solves on attempts 1 / 2 / 3 / 4 | 0 / 2,240 / 7,679 / 1,129 |
| Solved / exhausted after four attempts | 11,048 / 9,432 |
| Attempts tested | 69,761 |
| Sampled action tokens | 1,674,264 |

The p95 is the nearest rank, the 19th of 20 sorted batches. Every batch finished under 10 seconds and beat Wasmtime by more than 5×, the two targets set in [SPEC.md](SPEC.md).

### Other machines †

| | RTX PRO 6000 Blackwell | RTX PRO 6000 Blackwell | L4 replication |
|---|---:|---:|---:|
| Input range per attempt | 134,217,728 (27-bit) | 16,777,216 (24-bit) | 16,777,216 (24-bit) |
| CPU threads | 48 | 48 | 12 |
| Single graph, summed seconds | 59.501 | 47.967 | 315.636 |
| Eight queued graphs, summed seconds | 59.488 | 47.974 | 314.871 |
| CPU Wasmtime, summed seconds | 558.501 | 116.178 | 824.971 |
| Pooled speedup | 9.386× | 2.422× | 2.614× |
| p95, seconds | 2.980 | 2.401 | 15.999 |
| Solved / exhausted | 10,922 / 9,558 | 10,924 / 9,556 | 11,178 / 9,302 |

The Blackwell runs use the same twenty seeds at both widths, so they cover 20,480 tasks between them. The 24-bit run misses the 5× target: forty-eight CPU threads get through the smaller range quickly. The two widths are judged separately.

The L4 column is a separate blind replication on seeds from a fresh nonce. An L4 is below the hardware the targets were set for, so it speaks to correctness and to the controls below. All twenty batches were byte-equal across the three paths. The A100 and Blackwell timings come from one panel each and have not been repeated on that hardware with new seeds.

### The suspension †

A supervisor process sends `SIGSTOP` to the launcher after the GPU has started and before any attempt finishes. It confirms through procfs that every thread is stopped, then only reads timestamps, counts and a completion event.

| Recorded run, seed 12161 | A100, 24-bit | Blackwell, 27-bit |
|---|---:|---:|
| Launcher threads, all stopped | 16 | 52 |
| Stopped at | 0.190 s | 0.073 s |
| Solved after attempts 1 / 2 / 3 / 4 | 0 / 121 / 510 / 563 | 0 / 122 / 511 / 566 |
| GPU completion observed | 4.056 s | 2.965 s |
| Launcher resumed | 4.057 s | 2.966 s |

The clock starts when the model, graph and CPU reference are warm. An API trace of the same graph shows one `cudaGraphLaunch`, 26,005 kernel nodes, no host node and no intermediate copy. The replication repeated the test with a supervisor that never opens CUDA. The stopped launcher used 0 ns of CPU time over 15.3 seconds while the batch completed. A launcher that read results back each turn made no progress while stopped.

Drivers and kernel threads sit outside a process-level stop. The CPU prepares the inputs before launch and reads the arrays afterwards.

## Where the speed comes from

The GPU verifier provides the speedup. Two comparisons separate it from graph control.

**Launch overhead.** The stepped arm queues eight graphs, one policy graph and one environment graph per attempt, and never reads a result between them. It finished within 0.04% of the single graph on A100. That figure measures launch overhead.

**Per-turn round trips.** The replication added loops that read results back to the host after every attempt. Times are relative to the single graph on the same L4. †

| Control loop | 24-bit, 3 seeds | 27-bit, 1 seed |
|---|---:|---:|
| Eight queued graphs | 1.016× | 1.006× |
| Host reads results after every attempt | 1.025× | 1.010× |
| Eager PyTorch, no graph | 1.023× | 1.023× |
| Native AVX checker on CPU | 2.068× | 8.453× |
| Wasmtime on CPU | 2.632× | 11.660× |

**The CPU baseline.** The specified reference is Wasmtime 52 with a 128-bit SIMD loop inside the sandbox, Cranelift speed optimization and one worker per available CPU thread. It includes compilation for each new pair of programs. Vectorizing the surrounding host code changed its total by about 2%. A native AVX checker without a sandbox was about 1.4× faster at the checking step on the L4 machine. Applying that to the A100 timings suggests a speedup near 5.4× against native code. That is an estimate, and no A100 run has measured it.

In an instrumented A100 replay, matrix products took 2.076 s, attention 0.742 s, SwiGLU 0.608 s and program evaluation 0.228 s.

## What the feedback does

Every first attempt fails, because six constants are hidden. After a failure the environment finds the first failing input, traces it through both programs and runs a unit test at each instruction that disagrees, on input 0 and on a later visit input 1. The next prompt holds the failing input with its expected and actual words, plus one annotation per tested instruction. For add, subtract and xor a single unit test determines the constant. Multiply needs the second.

The replication hid each channel separately, on three fresh 24-bit seeds of 1,024 agents. †

| Feedback in the prompt | Seed A | Seed B | Seed C |
|---|---:|---:|---:|
| Everything | 561 | 568 | 596 |
| Failing input and words hidden | 554 | 549 | 586 |
| Unit tests hidden | 0 | 0 | 0 |
| Both hidden | 0 | 0 | 0 |

The model solves these tasks from the unit tests. Hiding the counterexample changes the count by 7, 19 and 10 agents. The environment still uses the failing input to decide which instructions get a test.

On the A100 panel, correct hidden constants rose from 1,221 of 122,880 on the first attempt to 86,306 on the second. Of the 11,048 solves, 10,929 came after unit tests had determined all six constants. The panel's own control hides both channels and solves zero.

A deterministic solver that keeps the smallest constant consistent with the same unit tests solved 920 of 1,024 on the demo seed, where the model solved 563 on A100 and 566 on Blackwell. The benchmark measures rollout execution. It is no evidence of general coding ability.

## The task

Each program has eight operations drawn from add, subtract, xor and multiply, a constant from 10 to 99 for each, and fixed rotations of 5, 11, 17, 7, 13, 3, 19 and 23. Six of the eight sites change between the broken program and the target. The prompt names every operator and hides the six constants, which leaves 89⁶ = 496,981,290,961 fillings. The model writes a complete program each turn, 24 tokens at temperature 0.65, under a grammar that fixes only syntax and range.

Passing means agreement on the whole tested range, which is a prefix of the 32-bit inputs. The range matters. Two programs that end in `ADD 32` and `XOR 32` agree on every input below 67,108,864 and differ there. On the Blackwell panels, two agents that passed at 24 bits failed at 27, one of them on only 89 inputs. At 24 bits, seven of the A100 solves used different bytes from the target.

## Implementation

- **Policy.** Qwen2.5-Coder-0.5B-Instruct at revision `ea3f2471cf1b1f0db85067f1ef93848e38e88c25`, 24 layers in BF16, with cuBLAS matrix products, PyTorch flash attention and custom kernels for the rest. Each of the 24 decisions scores only the 14 action tokens.
- **Device verifier.** A program is a 16-byte row of eight opcode and constant pairs. The kernel evaluates the rows with the fixed rotations, counts matches, finds the least failing input and recomputes both output words. It handles no other WebAssembly and reads no Wasm binaries.
- **Oracle.** The Rust library encodes and validates canonical `mix(i32) -> i32` modules and rejects everything else. It compiles one closed Wasmtime checker per pair.
- **Timing.** Warm times start at seed receipt and include task construction, validation, copies, execution and readback. Model download, compilation, capture and warmup are separate: 44.3 s of setup on the A100. Peak allocated memory was 6.86 GB.
- **Trajectories.** Each tape stores tokens, legal logits, log probabilities, masks, observations, test results and rewards. [engine/training.py](engine/training.py) turns a tape into causal contexts with action positions and support. No training was run.

## Checks

- The single graph, the eight queued graphs and the Wasmtime path produced identical arrays for every seed, including FP32 logits.
- A CPU replay regenerated every task, decoded the recorded tokens and re-ran all A100 and Blackwell tests through Wasmtime with no mismatch. It also recomputes the sampler and log probabilities within the tolerances in [engine/recheck.py](engine/recheck.py).
- The replication rechecked all 69,761 A100 attempts and its own 69,755 with a native checker that shares no code with Wasmtime or the GPU kernels. Both agreed on every count, failing input and output word.
- Logits compared with the Hugging Face implementation on four calibration prompts differed by at most 0.303 on A100 and 0.397 on Blackwell. Results are not bit-identical across GPU models.

## What is in this repository

| Path | Contents |
|---|---|
| `results/a100` | Panel trials, the nonce and source hashes, the run log, and the complete tape of the suspended batch |
| `results/g4` | Trials for both Blackwell widths and the suspension record |
| `results/l4` | Replication trials, extra control loops and the feedback ablation |

The full panel tapes total more than 200 MB and are kept out of the repository. `engine/` is byte-identical to the source hashed before all three runs, and `tools/published.py` fails if a file there changes.
