#!/bin/bash
# Native Linux reproduction on a CUDA host.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
mode=${1:?demo or panel}
dest=${2:?new output directory}
oracle=$(realpath "${3:?libblackout.so}")
seedfile=${4:-}
test -s "$oracle"
case "$mode" in
  demo|demo27) ;;
  panel) seedfile=$(realpath "$seedfile"); test -s "$seedfile" ;;
  *) exit 2 ;;
esac
mkdir "$dest"
dest=$(realpath "$dest")
cp "$root"/engine/*.{cu,py} "$dest/"
cd "$dest"
export OMP_NUM_THREADS=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
exec > >(tee run.log) 2>&1
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap,power.limit --format=csv
nvcc --version
time nvcc -arch=native -O3 -std=c++17 -shared -Xcompiler=-fPIC kernels.cu -o libdevice.so
sha256sum "$oracle" libdevice.so
mkdir evidence
if [[ $mode == demo* ]]; then
  bits=24
  if [[ $mode == demo27 ]]; then bits=27; fi
  time python3 -u bench.py --kind 23 --n 1024 --bits "$bits" --seeds 12161 --stop \
    --oracle "$oracle" --out evidence/stop --control --profile --trace --rival 2>&1 | tee evidence/run.log | python3 -u "$root/tools/show.py" --live
else
  seeds=$(python3 - "$seedfile" "$oracle" "$root/tools" <<'PY'
from pathlib import Path
import sys,json
sys.path.insert(0,sys.argv[3])
import freeze
f=json.loads(Path(sys.argv[1]).read_text())
ref=f['freeze']
if ref['oracle']!=freeze.sha(Path(sys.argv[2])) or ref['kind']!=23:raise ValueError('wrong oracle or workload')
for p,h in ref['source'].items():
    if h!=freeze.sha(Path(Path(p).name)):raise ValueError(p)
if f['seeds']!=freeze.seeds(f['nonce']):raise ValueError('seed mismatch')
print(ref["bits"],f["nonce"].encode().hex(),int(ref.get("paired_width",False)),*f["seeds"])
PY
)
  read -r -a panel <<<"$seeds"
  paired=()
  if [[ ${panel[2]} == 1 ]]; then paired=(--paired-width); fi
  rc=0
  time python3 -u campaign.py --kind 23 --n 1024 --bits "${panel[0]}" --nonce-hex "${panel[1]}" --seed 12161 \
    --oracle "$oracle" --extra "${paired[@]}" --panel-seeds "${panel[@]:3}" 2>&1 | tee evidence/run.log || rc=$?
  python3 "$root/tools/audit.py" "$seedfile" evidence --csv trial-times.csv
  exit "$rc"
fi
