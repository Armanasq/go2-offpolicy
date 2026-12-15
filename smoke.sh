#!/bin/bash
# Smoke test, end to end (PREREG S1-S7). Run from the repository root on the laptop GPU with nothing else on it.
set -e
cd "$(dirname "$0")"
export GO2_NAV_SIM=${GO2_NAV_SIM:-$(realpath ../go2-nav-sim)} XLA_PYTHON_CLIENT_PREALLOCATE=false
RLPY=${RLPY:-../go2-estimator-policy/.venv-rl/bin/python}; CPUPY=${CPUPY:-../go2-nav-sim/.venv-modules/bin/python}
mkdir -p smoke
$RLPY -W default smoke.py gpu > smoke/smoke_gpu.log 2>&1
nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader -lms 500 > smoke/smoke_F1_gpumem.csv &
SMI=$!
$RLPY -W default td3.py --name smoke_F1 --cap_s 120 --ckpt_s 30 --cfg '{"buffer_per_env": 512}' > smoke/smoke_F1.log 2>&1
kill $SMI
$CPUPY -W default smoke.py cpu > smoke/smoke_cpu.log 2>&1
grep -h "S[0-9]_" smoke/smoke_gpu.log smoke/smoke_cpu.log
echo "GPU memory peak (MiB, whole device):" $(cut -d, -f2 smoke/smoke_F1_gpumem.csv | tr -dc '0-9\n' | sort -n | tail -1)
