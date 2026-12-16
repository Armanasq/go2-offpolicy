"""Step 4, for figures only (not part of a decision rule): the under-speed b and turn shortfall at every checkpoint from 10 M
env steps on, for the phase B runs, with d4_phaseA's scoring. Writes results/step4b_traj.json.
usage: GO2_NAV_SIM=... python d4_traj.py RUN [RUN ...]   (go2-nav-sim .venv-modules)"""
import json, sys
from multiprocessing import Pool
from d4_phaseA import job, ckpts, LO, HERE

if __name__ == '__main__':
    out_f = HERE / 'results' / 'step4b_traj.json'
    out = json.loads(out_f.read_text()) if out_f.exists() else {}
    jobs = [j for r in sys.argv[1:] for j in ckpts(r, LO)]
    with Pool(16) as p:
        res = p.map(job, jobs)
    for r in sys.argv[1:]:
        out[r] = sorted((v for rr, v in res if rr == r), key=lambda z: z['env_steps'])
        print(r, len(out[r]))
    out_f.write_text(json.dumps(out, indent=1))
