"""Step 3 (PREREG): P2 on the CPU harness with the command the policy observes scaled by s; scored against the true command.
usage: GO2_NAV_SIM=... python scale_p2.py [--smoke]   (go2-nav-sim .venv-modules)   -> results/step3.json"""
import json, sys
from multiprocessing import Pool
import numpy as np
import eval_p2
from eval_p2 import EV, HERE

S = 1.03
POLICIES = dict(P_s0='runs/P_s0/np/ckpt_00103219200.npz', P_s1='runs/P_s1/np/ckpt_00103219200.npz',     # step 1 D1's
                P_s2='runs/P_s2/np/ckpt_00103219200.npz', F1_s0='runs/F1_s0/ckpt_0007064.npz',             # final checkpoints
                F1_s1='runs/F1_s1/ckpt_0007096.npz', F2_s0='runs/F2_s0/ckpt_0021744.npz',
                F2_s1='runs/F2_s1/ckpt_0021696.npz', F2_s2='runs/F2_s2/ckpt_0021800.npz')


def score(job):
    name, s = job
    m, d = EV.sim.load(); ctrl = eval_p2.controller(str(HERE / POLICIES[name]), d)
    obs, seen = ctrl.pi.obs, []

    def scaled(d_, a, cmd):
        o = obs(d_, a, np.asarray(cmd, float) * s)
        if len(seen) < 2000:
            seen.append((np.asarray(cmd, float).copy(), o[-3:].copy()))
        return o
    ctrl.pi.obs = scaled
    sm = EV.V16.summarise(EV.V16.evaluate(m, d, dict(type='policy', net=ctrl), EV.V16.EVAL_CMDS))
    return name, s, float(sm['exy_mean']), int(sm['falls']), seen


def smoke():
    with Pool(2) as p:
        (_, _, p1, f1, _), (_, _, _, _, seen) = p.map(score, [('F2_s0', 1.0), ('F2_s0', S)])
    q1 = abs(p1 - 0.014626163021548805)
    moving = [(c, o) for c, o in seen if np.hypot(*c[:2]) > 0.1]
    c, o = moving[0]; q2 = float(np.max(np.abs(o - S * c)))
    print(f'Q1 P2(s=1) {p1:.15f} falls {f1} |diff| {q1:.1e} {"PASS" if q1 < 1e-12 else "FAIL"}')
    print(f'Q2 first moving command {c} -> observed {o} max|obs - {S} cmd| {q2:.1e} {"PASS" if q2 < 1e-12 else "FAIL"}')
    print('SMOKE', 'PASS' if q1 < 1e-12 and q2 < 1e-12 else 'FAIL')


def main():
    jobs = [(n, s) for n in POLICIES for s in (1.0, S)]
    with Pool(min(16, len(jobs))) as p:
        res = p.map(score, jobs)
    out = {}
    for n, s, p2, falls, _ in res:
        out.setdefault(n, {})[str(s)] = dict(P2=p2, falls=falls)
    F = [n for n in out if n.startswith('F')]
    diff = np.array([out[n][str(S)]['P2'] - out[n]['1.0']['P2'] for n in F])
    mean_s = float(np.mean([out[n][str(S)]['P2'] for n in F])); se = float(diff.std(ddof=1) / np.sqrt(len(diff)))
    ppo_max = max(out[n]['1.0']['P2'] for n in out if n.startswith('P'))
    sig = diff.mean() < -2 * se
    verdict = ('the shortfall is the gap' if sig and mean_s <= ppo_max else 'part of the gap' if sig else 'not the gap')
    out['summary'] = dict(s=S, offpolicy_mean_at_s=mean_s, mean_diff=float(diff.mean()), se=se, ppo_max_at_1=ppo_max, verdict=verdict)
    (HERE / 'results' / 'step3.json').write_text(json.dumps(out, indent=1))
    for n in POLICIES:
        print(n, ' '.join(f's={k} P2 {v["P2"]:.5f} falls {v["falls"]}' for k, v in out[n].items()))
    print(json.dumps(out['summary']))


if __name__ == '__main__':
    smoke() if '--smoke' in sys.argv else main()
