#!/bin/bash
# Step 4 phase B runs (PREREG step 4), one at a time on this machine's GPU. usage: run_step4.sh RUN [RUN ...]
# RUN is one of: d_s0 d_s1 e_s0 e_s1 a_s2 a_s3 k2 (k2: 400-iteration float32 smoke). Logs runs/S4<run>.log; notes in runs/step4_notes.txt
cd "$(dirname "$0")"
export GO2_NAV_SIM=${GO2_NAV_SIM:-$(realpath ../go2-nav-sim)} XLA_PYTHON_CLIENT_PREALLOCATE=false
RLPY=${RLPY:-../go2-estimator-policy/.venv-rl/bin/python}
mkdir -p runs
for r in "$@"; do
  f=${r%_s*}; s=${r##*_s}; it=21744
  case $f in
    k2)  cfg='{"num_updates": 2, "bf16": false}'; s=0; it=400;;
    d)   cfg='{"num_updates": 2, "weight_decay_actor": 0.0}';;
    e)   cfg='{"num_updates": 2, "bf16": false}';;
    a)   cfg='{"num_updates": 2, "clip_explore": true}';;
  esac
  name=S4$r
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i ${CUDA_VISIBLE_DEVICES:-0})
  if [ "$free" -lt 12000 ]; then echo "$(date '+%F %T %z') $(hostname -s | sed 's/.*/host/') $name not started: $free MiB free" >> runs/step4_notes.txt; exit 1; fi
  echo "$(date '+%F %T %z') start $name ($free MiB free)" >> runs/step4_notes.txt
  $RLPY -W default td3.py --name $name --seed $s --cap_s 1e9 --max_it $it --ckpt_it 376 --cfg "$cfg" > runs/$name.log 2>&1
  rc=$?; echo "EXIT $rc" >> runs/$name.log
  echo "$(date '+%F %T %z') end $name EXIT $rc $(grep -c 'iterations limit' runs/$name.log) solver warnings" >> runs/step4_notes.txt
  [ $rc = 0 ] || exit 1
done
