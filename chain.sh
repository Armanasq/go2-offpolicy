#!/bin/bash
# F1 then F2 timed runs back to back (PREREG amendment 3), with the K1 seed rule applied between seeds 1 and 2 of each arm.
cd "$(dirname "$0")"
export GO2_NAV_SIM=${GO2_NAV_SIM:-$(realpath ../go2-nav-sim)}
CPUPY=${CPUPY:-../go2-nav-sim/.venv-modules/bin/python}
note() { echo "$(date '+%F %T %z') $*" | tee -a runs/progress_notes.txt; }
for arm in f1 f2; do
  A=${arm^^}
  note "start $A seeds 0 and 1"
  ./run_queue.sh "$arm 0 900" "$arm 1 900" >> runs/queue_offpolicy.log 2>&1 || { note "queue stopped: $(tail -1 runs/queue_offpolicy.log)"; exit 1; }
  $CPUPY eval_p2.py runs/${A}_s0 runs/${A}_s1 > runs/${A}_p2_s01.log 2>&1
  python3 analyse.py > runs/${A}_analyse_s01.txt 2>&1
  note "$A seeds 0,1: $(grep -h "^${A}_s" runs/${A}_analyse_s01.txt | cut -c1-60 | tr '\n' ';')"
  if grep -E "^${A}_s[01] " runs/${A}_analyse_s01.txt | grep -q -v "T(0.015)    None"; then
    note "$A: at least one seed reached the target, running seed 2"
    ./run_queue.sh "$arm 2 900" >> runs/queue_offpolicy.log 2>&1 || { note "queue stopped"; exit 1; }
    $CPUPY eval_p2.py runs/${A}_s2 > runs/${A}_p2_s2.log 2>&1
  else
    note "$A: K1 met (seeds 0 and 1 both missed the target within 900 s), seed 2 not run"
  fi
done
python3 analyse.py > runs/analyse_final.txt 2>&1
note "chain done"
