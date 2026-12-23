One graph launch starts 1,024 agents on a GPU. Then Linux stops all 16 threads of the program that launched them. The agents keep writing programs, testing them and reading the results. 4.056 seconds in, all four attempts are done and 563 agents have solved their task. The launcher wakes up a millisecond later.

On an A100 that is 7.34 times the throughput of the same model with its tests run by Wasmtime on 12 CPU threads, at 4.09 seconds per batch (p95). All 20,480 trajectories match the CPU version byte for byte.

The speed comes from running the tests on the GPU, 16,777,216 inputs per attempt. With 48 CPU threads on the same range, the gain is 2.42×. The task is small and fixed: eight instructions, six hidden constants, and unit tests that reveal most of the answer.
