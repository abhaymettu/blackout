# Blackout: 1,024 agents keep working while their launcher is frozen

I wanted to see an agent rollout that never comes back to the CPU. The model, the tests, the feedback and the recording all sit on one GPU, inside a single CUDA Graph. Once it launches, Linux can stop every thread of the program that started it, and 1,024 agents still finish four attempts at their task.

On an A100, a warm batch takes 4.09 seconds at p95. That is 7.34 times the throughput of the same model on the same GPU with its tests run by Wasmtime across 12 CPU threads.

## Freezing the launcher

A second process watches. As soon as the GPU has started, it sends the launcher a stop signal and checks that all 16 threads are stopped. From there it only reads a clock, a few counts and a completion event.

| Seconds after the start | What the watcher sees |
|---|---|
| 0.190 | launcher stopped, no attempt finished |
| 1.209 | attempt 1 done, 0 agents solved |
| 2.178 | attempt 2 done, 121 solved |
| 3.135 | attempt 3 done, 510 solved |
| 4.056 | all four attempts done, 563 solved |
| 4.057 | launcher resumed |

The recording is in the repository, and it replays at its original speed on any machine with Python.

## The task

Each agent gets a broken program of eight integer operations with six constants hidden. Qwen2.5-Coder-0.5B-Instruct writes the whole program as 24 tokens, and the GPU runs it on 16,777,216 inputs. If it fails, the environment runs a small unit test at each instruction that went wrong and puts the result in the next prompt.

Nobody solves it on the first attempt, because the constants are hidden. Over 20 batches, 2,240 agents solved it on the second, 7,679 on the third and 1,129 on the fourth. The other 9,432 ran out of attempts.

## Is it the same computation?

The comparison runs the identical model on the same GPU and sends each program to a CPU checker built on Wasmtime. All 20,480 trajectories match byte for byte: tokens, scores, test results and rewards.

I also hashed the code before drawing the 20 seeds, so the seeds could not shape it. A blind replication on an L4 drew its own seeds, and all 20 of its batches matched the same way.

## Where the speed comes from

Testing on the GPU makes it fast. Launching one graph or eight takes the same time to within 0.04% on the A100. Reading results back to the CPU after every attempt cost 2.5% on the L4.

So the speedup depends on how much testing there is and how many CPU cores it competes with.

| Machine | Inputs per attempt | CPU threads | Speedup over Wasmtime | p95 per batch |
|---|---:|---:|---:|---:|
| A100 | 16,777,216 | 12 | 7.34× | 4.09 s |
| RTX PRO 6000 Blackwell | 134,217,728 | 48 | 9.39× | 2.98 s |
| RTX PRO 6000 Blackwell | 16,777,216 | 48 | 2.42× | 2.40 s |
| L4 replication | 16,777,216 | 12 | 2.61× | 16.00 s |

I had set a target of 5×. The Blackwell machine misses it on the smaller range, where its 48 CPU threads keep up well.

## What the agents learn from

The replication hid each kind of feedback in turn, on three batches of 1,024.

| Feedback the model sees | Solved, batch 1 | Batch 2 | Batch 3 |
|---|---:|---:|---:|
| Everything | 561 | 568 | 596 |
| Failing input hidden | 554 | 549 | 586 |
| Unit tests hidden | 0 | 0 | 0 |

The unit tests do the teaching. Seeing the failing input barely changes the count, although the environment uses it to choose which instructions to test.

## Limits

This is one bounded task. The programs have eight instructions, and a pass covers only the inputs that were tested. The GPU evaluates each program as a 16-byte row, so it runs no other WebAssembly.

The unit tests give a lot away. A deterministic solver using the same feedback got 920 of 1,024 on the demo seed, where the model got 563. That makes this a measurement of rollout machinery, with nothing to say about coding ability in general.

The 7.34× is against Wasmtime with 128-bit SIMD. A native AVX checker was about 1.4 times faster at the checking step on the L4 machine, which would put the A100 figure near 5.4×. That is an estimate. The A100 and Blackwell timings come from one panel each.

## Try it

`python3 tools/published.py` recomputes the tables from the recorded trials, and `python3 tools/show.py --recording results/a100` replays the freeze. The repository also has a one-command CPU check, the GPU demo, and the full [technical report](REPORT.md).
