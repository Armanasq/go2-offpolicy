"""P2 and falls on module 16's 10 fixed commands for policy npz files, on CPU MuJoCo through go2-rl's evaluate.py (the path
that produced run C's P2 on server A). npz files with act='relu' (td3.py exports) run through ReluPolicy, everything else
through go2-rl's policy_np unchanged.
usage: GO2_NAV_SIM=... python eval_p2.py runs/<name> [more run dirs or npz files]   (go2-nav-sim .venv-modules)
Writes runs/<name>/p2.json: {npz file name: [P2, falls]}."""
import json, os, pathlib, sys
from multiprocessing import Pool
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
RL = pathlib.Path(os.environ.get('GO2_RL', HERE.parent / 'go2-estimator-policy' / 'third_party' / 'go2-rl'))
os.environ.setdefault('GO2_NAV_SIM', str(HERE.parent / 'go2-nav-sim'))
sys.path.insert(0, str(RL))
import evaluate as EV  # noqa: E402
import policy_np  # noqa: E402


class ReluPolicy(policy_np.NumpyPolicy):
    def __call__(self, obs):
        h = (np.asarray(obs, np.float64) - self.mean) / self.std
        for i in range(3):
            h = np.maximum(h @ self.W[i] + self.b[i], 0.0)
        return np.tanh(h @ self.W[3] + self.b[3])


def controller(npz, d):
    ctrl = policy_np.HarnessController(npz, d)
    with np.load(npz) as z:
        relu = 'act' in z.files and str(z['act']) == 'relu'
    if relu:
        ctrl.pi = ReluPolicy(npz)
    return ctrl


def score(npz):
    m, d = EV.sim.load()
    s = EV.V16.summarise(EV.V16.evaluate(m, d, dict(type='policy', net=controller(str(npz), d)), EV.V16.EVAL_CMDS))
    return str(npz), float(s['exy_mean']), int(s['falls'])


def main(args):
    groups = {}
    for a in map(pathlib.Path, args):
        files = sorted(a.glob('*.npz')) if a.is_dir() else [a]
        assert files, f'no checkpoints in {a}'
        groups[a] = files
    with Pool(min(16, os.cpu_count())) as pool:
        res = dict((f, (e, fl)) for f, e, fl in pool.map(score, [f for fs in groups.values() for f in fs]))
    for a, fs in groups.items():
        out = {pathlib.Path(f).name: res[str(f)] for f in fs}
        if a.is_dir():
            (a / 'p2.json').write_text(json.dumps(out, indent=1))
        for k, v in out.items():
            print(a.name if a.is_dir() else '', k, round(v[0], 6), v[1])


if __name__ == '__main__':
    main(sys.argv[1:])
