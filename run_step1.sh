#!/bin/bash
# Step 1 runs (PREREG step 1), one at a time on this machine's GPU. usage: run_step1.sh RUN [RUN ...]
# RUN is one of: t6 ctl_s0 a_s0 a_s1 b_s0 b_s1 c_s0 c_s1. Logs runs/S1<run>.log; notes in runs/step1_notes.txt
cd "$(dirname "$0")"
export GO2_NAV_SIM=${GO2_NAV_SIM:-$(realpath ../go2-nav-sim)} XLA_PYTHON_CLIENT_PREALLOCATE=false
RLPY=${RLPY:-../go2-estimator-policy/.venv-rl/bin/python}
mkdir -p runs
for r in "$@"; do
  f=${r%_s*}; s=${r##*_s}; it=21744
  case $f in
    t6)  cfg='{"num_updates": 2}'; s=0; it=400;;
    ctl) cfg='{"num_updates": 2}';;
    a)   cfg='{"num_updates": 2, "clip_explore": true}';;
    b)   cfg='{"num_updates": 2, "v_min": -2.5, "v_max": 2.5}';;
    c)   cfg='{"num_updates": 2, "env": {"tracking_sigma_fine": 0.05}}';;
  esac
  name=S1$r
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i ${CUDA_VISIBLE_DEVICES:-0})
  if [ "$free" -lt 12000 ]; then echo "$(date '+%F %T %z') $(hostname -s | sed 's/.*/host/') $name not started: $free MiB free" >> runs/step1_notes.txt; exit 1; fi
  echo "$(date '+%F %T %z') start $name ($free MiB free)" >> runs/step1_notes.txt
  $RLPY -W default td3.py --name $name --seed $s --cap_s 1e9 --max_it $it --ckpt_it 376 --cfg "$cfg" > runs/$name.log 2>&1
  rc=$?; echo "EXIT $rc" >> runs/$name.log
  echo "$(date '+%F %T %z') end $name EXIT $rc $(grep -c 'iterations limit' runs/$name.log) solver warnings" >> runs/step1_notes.txt
  [ $rc = 0 ] || exit 1
done
