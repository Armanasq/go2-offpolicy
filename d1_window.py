"""Exploratory addition to D1 (not registered): the same decomposition over every plateau checkpoint instead of only the
final one, because single-checkpoint P2 varies (SD 0.0024 on PPO's plateau). Windows: F2 checkpoints in [15 M, 22.3 M] env
steps, PPO checkpoints from 600 s of training on. Writes results/d1_window.json."""
import json, pathlib
from multiprocessing import Pool
import numpy as np
import analyse, d1_decompose
HERE = pathlib.Path(__file__).resolve().parent
jobs = []
for r in ('F2_s0', 'F2_s1', 'F2_s2'):
    for l in open(HERE / 'runs' / r / 'progress.jsonl'):
        x = json.loads(l)
        if 15e6 <= x['env_steps'] <= 22.3e6:
            jobs.append((r, HERE / 'runs' / r / f'ckpt_{x["it"]:07d}.npz'))
for r in ('P_s0', 'P_s1', 'P_s2'):
    for l in open(HERE / 'runs' / r / 'progress.jsonl'):
        x = json.loads(l)
        if 'eval/episode_reward' in x and x['wall_s'] - x['eval/walltime'] >= 600:
            jobs.append((r, HERE / 'runs' / r / 'np' / f'ckpt_{x["step"]:011d}.npz'))
if __name__ == '__main__':
    with Pool(16) as p:
        out = p.map(d1_decompose.decompose, [(f'{r}', str(f)) for r, f in jobs])
    res = {}
    for name, r in out:
        res.setdefault(name, []).append(r)
    (HERE / 'results' / 'd1_window.json').write_text(json.dumps(res, indent=1))
    for g, ks in (('PPO', ['P_s0', 'P_s1', 'P_s2']), ('F2', ['F2_s0', 'F2_s1', 'F2_s2'])):
        rows = [row for k in ks for r in res[k] for row in r['rows']]
        mv = [row for row in rows if np.hypot(*row['cmd'][:2]) > 0]
        print(g, 'checkpoints', sum(len(res[k]) for k in ks), 'P2 %.4f' % np.mean([r['P2'] for k in ks for r in res[k]]),
              '| moving cmds: mean e_par %+.4f, frac e_par<0 %.2f, mean |e_perp| %.4f, sd %.4f, drift %.4f' % (
                  np.mean([x['e_par'] for x in mv]), np.mean([x['e_par'] < 0 for x in mv]), np.mean([abs(x['e_perp']) for x in mv]),
                  np.mean([(x['sd_x'] + x['sd_y']) / 2 for x in mv]), np.mean([x['drift'] for x in mv])),
              '| turn cmds |e_wz| %.3f' % np.mean([abs(x['e_wz']) for x in rows if x['cmd'][0] == 0 and x['cmd'][1] == 0 and x['cmd'][2] != 0]),
              '| stand exy %.4f' % np.mean([x['exy'] for x in rows if x['cmd'] == [0.0, 0.0, 0.0]]))
