#!/bin/bash
# Every CPU check, from a clean checkout on Linux x86-64. No GPU needed.
# Needs Rust, a C compiler, curl and Python 3.11+ with requirements-cpu.txt.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
mkdir "${1:?new output directory}"
work=$(cd "$1" && pwd)
export ORACLE=$root/oracle/target/release/libblackout.so TOKENIZER_DIR=$work
export PYTHONPATH=$root/engine PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1

function step { printf '\n== %s\n' "$*"; "$@"; }

cd "$root/oracle"
step cargo build --release --locked
step cargo test --release --locked
step python3 tests/ctypes_abi.py

cd "$root"
rev=ea3f2471cf1b1f0db85067f1ef93848e38e88c25
curl -sSfL --retry 2 "https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct/resolve/$rev/tokenizer.json" \
  -o "$work/tokenizer.json"
echo "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539  $work/tokenizer.json" | sha256sum -c -

step python3 tools/test_audit.py
step python3 tools/published.py
step python3 engine/recheck.py results/a100/stop --oracle "$ORACLE" --tokenizer "$TOKENIZER_DIR"
for fixture in suspend units control_check fixtures; do
  step python3 "tools/cpu/$fixture.py"
done
printf '\nALL CPU CHECKS PASSED\n'
