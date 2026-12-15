"""PPO baseline on this GPU: go2-rl train.py unchanged (brax 0.14.2 PPO, run C's recipe), writing to this repository's runs/.
usage: GO2_NAV_SIM=... .venv-rl/bin/python ppo_baseline.py --name P_s0 --seed 0 --num_timesteps 103219200 --num_evals 46
       --ppo '{"num_resets_per_eval": 1}' --graph_cache_max 2 --env "$(C environment JSON)"   (see run_ppo.sh)"""
import os, pathlib, sys
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(pathlib.Path(os.environ.get('GO2_RL', HERE.parent / 'go2-estimator-policy' / 'third_party' / 'go2-rl'))))
import train as T  # noqa: E402
T.HERE = HERE
if __name__ == '__main__':
    T.main()
