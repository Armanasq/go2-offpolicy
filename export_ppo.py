"""Export every brax PPO checkpoint runs/<name>/ckpt_*.pkl to runs/<name>/np/ckpt_*.npz with go2-rl's policy_np.export.
usage: .venv-rl/bin/python export_ppo.py P_s0 [P_s1 ...]"""
import os, pathlib, sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(pathlib.Path(os.environ.get('GO2_RL', HERE.parent / 'go2-estimator-policy' / 'third_party' / 'go2-rl'))))
import policy_np  # noqa: E402
for name in sys.argv[1:]:
    run = HERE / 'runs' / name; (run / 'np').mkdir(exist_ok=True)
    for p in sorted(run.glob('ckpt_*.pkl')):
        policy_np.export(p, run / 'np' / (p.stem + '.npz'))
    print(name, len(list((run / 'np').glob('*.npz'))))
