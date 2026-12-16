"""Step 4 phase B analysis (PREREG): plateau b, turn shortfall and P2 (medians over checkpoints in [15 M, 22.3 M] env steps)
for each phase B run, and the registered rule per arm against F2's three seeds (phase A values).
usage: GO2_NAV_SIM=... python d4_phaseB.py [--smoke] [RUN ...]   (go2-nav-sim .venv-modules)   -> results/step4b.json
--smoke re-scores S1a_s0 and must reproduce phase A's stored plateau b."""
import json, sys
from multiprocessing import Pool
import numpy as np
from d4_phaseA import job, ckpts, PLATEAU, HERE

ARMS = {'d': ['S4d_s0', 'S4d_s1'], 'e': ['S4e_s0', 'S4e_s1'], "a'": ['S4a_s2', 'S4a_s3']}
MDE = 0.0042
A = json.loads((HERE / 'results' / 'step4a.json').read_text())['runs']
F2 = np.array([A[r]['b_plateau'] for r in ('F2_s0', 'F2_s1', 'F2_s2')])


def plateau(runs):
    jobs = [j for r in runs for j in ckpts(r, PLATEAU[0]) if j[2] <= PLATEAU[1]]
    with Pool(16) as p:
        res = p.map(job, jobs)
    out = {}
    for r in runs:
        v = [x for rr, x in res if rr == r]
        out[r] = dict(n_plateau=len(v), b_plateau=float(np.median([x['b'] for x in v])),
                      turn_plateau=float(np.median([x['turn'] for x in v])), P2_plateau=float(np.median([x['P2'] for x in v])))
    return out


def verdict(b):
    b = np.asarray(b); diff = b.mean() - F2.mean()            # > 0 means closer to zero (b is negative)
    sp = np.sqrt(((len(b) - 1) * b.var(ddof=1) + (len(F2) - 1) * F2.var(ddof=1)) / (len(b) + len(F2) - 2))
    se = sp * np.sqrt(1 / len(b) + 1 / len(F2))
    if diff > 2 * se and diff >= MDE:
        v = 'removes the shortfall' if abs(b.mean()) <= 0.005 else 'causes part of the shortfall'
    elif -diff > 2 * se and -diff >= MDE:
        v = 'makes it worse'
    else:
        v = 'no detectable effect'
    return dict(mean_b=float(b.mean()), diff_toward_zero=float(diff), se=float(se), verdict=v)


def main(runs):
    old = json.loads((HERE / 'results' / 'step4b.json').read_text()) if (HERE / 'results' / 'step4b.json').exists() else {}
    runs_out = old.get('runs', {}) | plateau(runs)
    for r in runs:
        print(r, json.dumps(runs_out[r]))
    arms = {a: verdict([runs_out[r]['b_plateau'] for r in rs]) | dict(runs=rs) for a, rs in ARMS.items()
            if all(r in runs_out for r in rs)}
    for a, v in arms.items():
        print('arm', a, json.dumps(v))
    (HERE / 'results' / 'step4b.json').write_text(json.dumps(dict(F2_b=F2.tolist(), mde=MDE, runs=runs_out, arms=arms), indent=1))


if __name__ == '__main__':
    if '--smoke' in sys.argv:
        r = plateau(['S1a_s0'])['S1a_s0']; d = abs(r['b_plateau'] - A['S1a_s0']['b_plateau'])
        print(f'B-S1 S1a_s0 plateau b {r["b_plateau"]:.15f} phase A {A["S1a_s0"]["b_plateau"]:.15f} |diff| {d:.1e} '
              f'{"PASS" if d < 1e-12 and r["n_plateau"] == A["S1a_s0"]["n_plateau"] else "FAIL"}')
        v = verdict([A['S1a_s0']['b_plateau'], A['S1a_s1']['b_plateau']])
        print('B-S2 rule on step 1 clipping seeds (exploratory, not a verdict):', json.dumps(v))
    else:
        main([a for a in sys.argv[1:] if not a.startswith('--')])
