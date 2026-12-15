"""Step 1 D1 (PREREG): where does a policy's P2 come from? For each of module 16's 10 fixed commands, from the same rollout
module 16's evaluate() uses (go2-rl evaluate.py path, eval_p2.controller):
  e_par, e_perp  signed mean error of heading-frame v_xy over the 2 s scoring window, along / across the command direction
                 (x / y for commands with no xy part); e_par < 0 means slower than commanded
  e_wz           signed mean yaw-rate error
  sd_x, sd_y     within-window SD of v_x, v_y
  drift          |mean over the window's second half - mean over its first half| (xy norm)
|(e_par, e_perp)| is exactly the command's P2 term; the mean over commands must equal eval_p2's P2 (known-answer check).
usage: python d1_decompose.py NAME=NPZ [...]   -> results/d1.json"""
import json, pathlib, sys
from multiprocessing import Pool
import numpy as np
import eval_p2
EV = eval_p2.EV; V16 = EV.V16; Lr = EV.Lr
HERE = pathlib.Path(__file__).resolve().parent


def decompose(job):
    name, npz = job
    m, d = EV.sim.load(); ctrl = eval_p2.controller(str(npz), d)
    Lr.set_friction(m, Lr.FOOT_MU); rows = []
    for c in V16.EVAL_CMDS:
        ep = V16.run_spec(m, d, dict(type='policy', net=ctrl), Lr.rate_limited([(V16.EVAL_DUR, c)]), V16.EVAL_DUR)
        n = max(1, int(round(V16.EVAL_WIN / Lr.CTRL_DT))); v = ep['vel'][-n:]; cmd = ep['cmd'][-1]
        e = v.mean(0) - cmd
        sp = np.hypot(*cmd[:2]); u = cmd[:2] / sp if sp > 0 else np.array([1.0, 0.0])
        h = n // 2
        rows.append(dict(cmd=list(map(float, c)), fallen=bool(ep['fallen']), exy=float(np.hypot(*e[:2])),
                         e_par=float(e[:2] @ u), e_perp=float(u[0] * e[1] - u[1] * e[0]), e_wz=float(e[2]),
                         sd_x=float(v[:, 0].std()), sd_y=float(v[:, 1].std()),
                         drift=float(np.hypot(*(v[h:, :2].mean(0) - v[:h, :2].mean(0))))))
    p2 = float(np.mean([r['exy'] for r in rows])); _, p2_ref, _ = eval_p2.score(npz)
    return name, dict(npz=pathlib.Path(npz).name, P2=p2, P2_eval_p2=p2_ref, rows=rows)


if __name__ == '__main__':
    jobs = [a.split('=', 1) for a in sys.argv[1:]]
    with Pool(min(16, len(jobs))) as p:
        res = dict(p.map(decompose, jobs))
    out = HERE / 'results' / 'd1.json'
    old = json.loads(out.read_text()) if out.exists() else {}
    out.write_text(json.dumps(old | res, indent=1))
    for k, r in res.items():
        print(k, 'P2', round(r['P2'], 6), 'check', abs(r['P2'] - r['P2_eval_p2']))
