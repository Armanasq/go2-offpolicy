#!/bin/bash
# Scores finished step 1 runs on the laptop CPU as they end: fetches server B's runs first. Loops until all 7 have p2.json.
cd "$(dirname "$0")"
export GO2_NAV_SIM=${GO2_NAV_SIM:-$(realpath ../go2-nav-sim)}
CPUPY=${CPUPY:-../go2-nav-sim/.venv-modules/bin/python}
RUNS="S1ctl_s0 S1a_s0 S1a_s1 S1b_s0 S1b_s1 S1c_s0 S1c_s1"
while true; do
  left=0
  for r in $RUNS; do
    [ -f runs/$r/p2.json ] && continue
    left=1
    if ! grep -q "^EXIT 0" runs/$r.log 2>/dev/null; then
      ssh -q llm "grep -q '^EXIT 0' go2-offpolicy/runs/$r.log" 2>/dev/null || continue
      mkdir -p runs/$r && rsync -aq llm:go2-offpolicy/runs/$r/ runs/$r/ && rsync -q llm:go2-offpolicy/runs/$r.log runs/ || continue
    fi
    $CPUPY eval_p2.py runs/$r > runs/$r.p2.log 2>&1 && echo "$(date '+%F %T %z') scored $r" >> runs/step1_notes.txt
    python3 step1_analyse.py > runs/step1_analyse.txt 2>&1
  done
  [ $left = 0 ] && break
  sleep 60
done
