"""Step 4 phase A (PREREG): the under-speed b (mean signed along-command error over the 7 moving commands) and the turn
shortfall at every checkpoint from 10 M env steps on, for F2_s0-s2 and the step 1 runs, via d1_decompose on the CPU harness.
usage: GO2_NAV_SIM=... python d4_phaseA.py [--smoke]   (go2-nav-sim .venv-modules)   -> results/step4a.json"""
import json, sys
from multiprocessing import Pool
import numpy as np
import d1_decompose
HERE = d1_decompose.HERE
RUNS = ['F2_s0', 'F2_s1', 'F2_s2', 'S1a_s0', 'S1a_s1', 'S1b_s0', 'S1b_s1', 'S1c_s0', 'S1c_s1', 'S1ctl_s0']
LO, PLATEAU = 10e6, (15e6, 22.3e6)


def bias(rows):
    mv = [r for r in rows if np.hypot(*r['cmd'][:2]) > 0]
    tw = [r for r in rows if r['cmd'][0] == 0 and r['cmd'][1] == 0 and r['cmd'][2] != 0]
    return float(np.mean([r['e_par'] for r in mv])), float(np.mean([-np.sign(r['cmd'][2]) * r['e_wz'] for r in tw]))


def job(a):
    run, it, steps = a
    _, res = d1_decompose.decompose((run, HERE / 'runs' / run / f'ckpt_{it:07d}.npz'))
    b, t = bias(res['rows'])
    return run, dict(it=it, env_steps=steps, b=b, turn=t, P2=res['P2'])


def ckpts(run, lo):
    out = []
    for l in open(HERE / 'runs' / run / 'progress.jsonl'):
        x = json.loads(l)
        if x['env_steps'] >= lo and (HERE / 'runs' / run / f'ckpt_{x["it"]:07d}.npz').exists():
            out.append((run, x['it'], x['env_steps']))
    return out


def slope(x, y):
    X = np.c_[np.ones_like(x), x]; c, res, *_ = np.linalg.lstsq(X, y, rcond=None)
    s2 = np.sum((y - X @ c) ** 2) / (len(x) - 2); se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
    return float(c[1]), float(se), float(-c[0] / c[1]) if c[1] != 0 else None


def smoke():
    fin = ckpts('F2_s0', 22.2e6)[-1]
    _, r = job(fin)
    ref = json.loads((HERE / 'results' / 'd1.json').read_text())['F2_s0']
    b_ref = bias(ref['rows'])[0]
    k1 = abs(r['b'] - b_ref); assert ref['npz'] == f'ckpt_{fin[1]:07d}.npz'
    win = json.loads((HERE / 'results' / 'd1_window.json').read_text())
    mine = {r_: sorted(f'ckpt_{it:07d}.npz' for _, it, s in ckpts(r_, PLATEAU[0]) if s <= PLATEAU[1]) for r_ in RUNS[:3]}
    k2 = all(mine[r_] == sorted(x['npz'] for x in win[r_]) for r_ in RUNS[:3])
    print(f'A-K1 b {r["b"]:.15f} ref {b_ref:.15f} |diff| {k1:.1e} {"PASS" if k1 < 1e-12 else "FAIL"}')
    print(f'A-K2 plateau checkpoints match d1_window.json: {"PASS" if k2 else "FAIL"} ({[len(v) for v in mine.values()]})')
    print('SMOKE', 'PASS' if k1 < 1e-12 and k2 else 'FAIL')


def main():
    jobs = [j for r in RUNS for j in ckpts(r, LO)]
    with Pool(16) as p:
        res = p.map(job, jobs)
    traj = {}
    for r, v in res:
        traj.setdefault(r, []).append(v)
    out = dict(traj=traj, runs={})
    for r, v in traj.items():
        v.sort(key=lambda z: z['env_steps'])
        x = np.array([z['env_steps'] for z in v]); b = np.array([z['b'] for z in v]); t = np.array([z['turn'] for z in v])
        pl = (x >= PLATEAU[0]) & (x <= PLATEAU[1])
        s, se, x0 = slope(x / 1e6, b)
        out['runs'][r] = dict(n=len(v), n_plateau=int(pl.sum()), b_plateau=float(np.median(b[pl])),
                              turn_plateau=float(np.median(t[pl])), slope_per_M=s, slope_se=se, b_zero_at_M=x0)
        print(r, json.dumps(out['runs'][r]))
    F = [out['runs'][r]['b_plateau'] for r in RUNS[:3]]
    sd = float(np.std(F, ddof=1)); mde = 4.16 * sd * np.sqrt(1 / 2 + 1 / 3)
    sl = [out['runs'][r] for r in RUNS[:3]]
    closing = all(z['slope_per_M'] > 2 * z['slope_se'] and z['b_zero_at_M'] is not None and z['b_zero_at_M'] < 44.6 for z in sl)
    out['A1'] = 'still closing' if closing else 'a fixed point'
    out['A3'] = dict(F2_mean_b=float(np.mean(F)), sd=sd, mde=float(mde), runs_phase_B=bool(mde <= abs(np.mean(F)) / 2))
    print('A1', out['A1']); print('A3', json.dumps(out['A3']))
    (HERE / 'results' / 'step4a.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    smoke() if '--smoke' in sys.argv else main()
