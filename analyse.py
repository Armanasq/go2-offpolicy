"""Time-to-target per run and the registered decision (PREREG step 0). Reads runs/<name>/progress.jsonl and the P2 files
written by eval_p2.py (runs/P_s*/np/p2.json for PPO, runs/F*_s*/p2.json for the off-policy runs).
usage: python3 analyse.py  -> prints the table, writes results/summary.json"""
import json, math, pathlib, re
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent


def curve(run):
    """[(train_s, env_steps, P2, falls, eval_reward)] in checkpoint order."""
    rows = [json.loads(l) for l in open(run / 'progress.jsonl')]
    if run.name.startswith('P_'):
        p2 = json.loads((run / 'np' / 'p2.json').read_text())
        ev = [r for r in rows if 'eval/episode_reward' in r]
        out = []
        for r in ev:
            k = f'ckpt_{r["step"]:011d}.npz'
            if k in p2:
                out.append((r['wall_s'] - r['eval/walltime'], r['step'], *p2[k], r['eval/episode_reward']))
        return out
    p2 = json.loads((run / 'p2.json').read_text())
    return [(r['train_s'], r['env_steps'], *p2[f'ckpt_{r["it"]:07d}.npz'], r['eval_reward']) for r in rows
            if f'ckpt_{r["it"]:07d}.npz' in p2]


def time_to(c, thr):
    ok = [e <= thr and f == 0 for _, _, e, f, _ in c]
    for i in range(len(c) - 1):
        if ok[i] and ok[i + 1]:
            return c[i][0], c[i][1]
    return None, None


def main():
    res = {}
    for run in sorted((HERE / 'runs').iterdir()):
        if not re.match(r'(P|F1|F2)_s\d+$', run.name) or not (run / 'progress.jsonl').exists():
            continue
        try:
            c = curve(run)
        except FileNotFoundError:
            continue
        t15, s15 = time_to(c, 0.015); t12, s12 = time_to(c, 0.012)
        res[run.name] = dict(T_015_s=t15, steps_015=s15, T_012_s=t12, steps_012=s12, n_ckpt=len(c), last_train_s=c[-1][0],
                             last_P2=c[-1][2], last_falls=c[-1][3], last_eval_reward=c[-1][4],
                             best_P2=min(x[2] for x in c), curve=c)
        ms15 = '-' if s15 is None else f'{s15 / 1e6:.2f}'
        print(f'{run.name:6s} T(0.015) {t15 if t15 is None else round(t15, 1)!s:>7} s at {ms15} M | '
              f'T(0.012) {t12 if t12 is None else round(t12, 1)!s:>7} s | last ckpt {c[-1][0]:.0f} s P2 {c[-1][2]:.4f} falls {c[-1][3]} '
              f'R {c[-1][4]:.1f} | best P2 {res[run.name]["best_P2"]:.4f}')
    ppo = [v['T_015_s'] for k, v in res.items() if k.startswith('P_')]
    for arm in ('F1', 'F2'):
        off = [v['T_015_s'] for k, v in res.items() if k.startswith(arm + '_')]
        if not off or not ppo or None in ppo:
            continue
        if None in off:
            verdict = 'not faster (a seed missed the target within its cap)'
            lr = None
        else:
            lr = np.log(off).mean() - np.log(ppo).mean()
            se = math.sqrt(np.var(np.log(off), ddof=1) / len(off) + np.var(np.log(ppo), ddof=1) / len(ppo)) if min(len(off), len(ppo)) > 1 else None
            verdict = ('faster' if max(off) < min(ppo) else 'not faster' if np.median(off) >= np.median(ppo) else 'inconclusive')
            res[f'{arm}_log_ratio'] = dict(mean=lr, se=se)
        res[f'{arm}_verdict'] = verdict
        print(arm, 'vs PPO:', verdict, '' if lr is None else f'mean log(T_{arm}/T_PPO) {lr:.3f} (ratio {math.exp(lr):.2f})')
    (HERE / 'results').mkdir(exist_ok=True)
    (HERE / 'results' / 'summary.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
