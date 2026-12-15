#!/bin/bash
# Timed runs, one after another, each alone on the GPU. usage: run_queue.sh "ppo 0" "ppo 1" "f1 0 CAP_S" ...
# Logs: runs/<name>.log, GPU memory every 2 s: runs/<name>.gpumem.csv
cd "$(dirname "$0")"
export GO2_NAV_SIM=${GO2_NAV_SIM:-$(realpath ../go2-nav-sim)} XLA_PYTHON_CLIENT_PREALLOCATE=false
RLPY=${RLPY:-../go2-estimator-policy/.venv-rl/bin/python}
CENV=$($RLPY -c "import json,td3;print(json.dumps(td3.C_ENV))" 2>/dev/null)
mkdir -p runs
for job in "$@"; do
  set -- $job
  others=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  if [ "$others" != "0" ]; then echo "$(date) GPU busy ($others compute processes), stopping before $job"; exit 1; fi
  case $1 in
    ppo) name=P_s$2; cmd=(ppo_baseline.py --name $name --seed $2 --num_timesteps 103219200 --num_evals 46
                          --ppo '{"num_resets_per_eval": 1}' --graph_cache_max 2 --env "$CENV");;
    f1)  name=F1_s$2; cmd=(td3.py --name $name --seed $2 --cap_s $3);;
    f2)  name=F2_s$2; cmd=(td3.py --name $name --seed $2 --cap_s $3 --cfg '{"num_updates": 2}');;
  esac
  echo "$(date) start $name"
  nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 2 > runs/$name.gpumem.csv &
  smi=$!
  $RLPY -W default "${cmd[@]}" > runs/$name.log 2>&1
  echo "EXIT $?" >> runs/$name.log
  kill $smi
  echo "$(date) end $name $(tail -1 runs/$name.log)"
  grep -q "^EXIT 0" runs/$name.log || { echo "$(date) $name failed, stopping the queue"; exit 1; }
done
