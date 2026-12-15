"""Step 1 D2 decision (PREREG step 1). Plateau P2 = median P2 over checkpoints with env steps in [15 M, 22.3 M].
Base: F2_s0-2 (step 0). Per factor: 2-seed mean minus base mean, SE from the pooled SD of base and factor seeds,
explains part if lower by > 2 SE and >= MDE 0.0032; worse if higher by the same margins.
usage: python3 step1_analyse.py -> results/step1.json"""
import json, math, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
MDE = 0.0032


def plateau(run):
    p2 = json.loads((HERE / 'runs' / run / 'p2.json').read_text())
    rows = [json.loads(l) for l in open(HERE / 'runs' / run / 'progress.jsonl')]
    w = [p2[f'ckpt_{r["it"]:07d}.npz'] for r in rows if 15e6 <= r['env_steps'] <= 22.3e6 and f'ckpt_{r["it"]:07d}.npz' in p2]
    return float(np.median([e for e, f in w])), len(w), int(sum(f for e, f in w)), max(r['env_steps'] for r in rows)


res = {r: plateau(r) for r in ('F2_s0', 'F2_s1', 'F2_s2')}
for r in ('S1ctl_s0', 'S1a_s0', 'S1a_s1', 'S1b_s0', 'S1b_s1', 'S1c_s0', 'S1c_s1'):
    try:
        res[r] = plateau(r)
    except FileNotFoundError:
        pass
for k, v in res.items():
    print(f'{k:9s} plateau P2 {v[0]:.5f} over {v[1]} checkpoints, falls {v[2]}, last step {v[3] / 1e6:.2f} M')
base = np.array([res[f'F2_s{i}'][0] for i in range(3)])
out = dict(runs=res, base_mean=base.mean(), base_sd=base.std(ddof=1))
if 'S1ctl_s0' in res:
    d = res['S1ctl_s0'][0] - res['F2_s0'][0]
    out['control'] = dict(diff_vs_F2_s0=d, kill=abs(d) > MDE)
    print(f'control - F2_s0 = {d:+.5f} -> {"KILL (exceeds MDE)" if abs(d) > MDE else "within MDE"}')
for f, name in (('a', 'clip'), ('b', 'support'), ('c', 'kernel')):
    x = [res[f'S1{f}_s{i}'][0] for i in range(2) if f'S1{f}_s{i}' in res]
    if len(x) < 2:
        continue
    x = np.array(x); diff = x.mean() - base.mean()
    sp = math.sqrt(((len(base) - 1) * base.var(ddof=1) + (len(x) - 1) * x.var(ddof=1)) / (len(base) + len(x) - 2))
    se = sp * math.sqrt(1 / len(base) + 1 / len(x))
    v = ('explains part' if diff < -2 * se and diff <= -MDE else 'makes it worse' if diff > 2 * se and diff >= MDE
         else 'no detectable effect')
    out[name] = dict(plateaus=x.tolist(), mean=x.mean(), diff=diff, se=se, verdict=v)
    print(f'({f}) {name:8s} plateau {x.round(5)} mean {x.mean():.5f}  diff {diff:+.5f} +- {se:.5f}  -> {v}')
(HERE / 'results' / 'step1.json').write_text(json.dumps(out, indent=1))
