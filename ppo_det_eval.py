"""Secondary metric (PREREG amendment 1): deterministic in-loop evaluation reward of every PPO checkpoint, with td3.py's
evaluation function (128 environments, 1000 steps), so PPO and the off-policy agent are scored by the same code.
Run after the timed runs. usage: .venv-rl/bin/python ppo_det_eval.py P_s0 [P_s1 ...] -> runs/<name>/np/det_eval.json"""
import json, sys
import numpy as np
import jax, jax.numpy as jnp
import td3

run_eval = td3.make_eval()


@jax.jit
def score(W, b, mean, std, key):
    def pi(o, _):
        h = (o - mean) / std
        for i in range(3):
            h = jax.nn.swish(h @ W[i] + b[i])
        return jnp.tanh((h @ W[3] + b[3])[..., :12])
    return run_eval(pi, key)


for name in sys.argv[1:]:
    d = td3.HERE / 'runs' / name / 'np'; out = {}
    for f in sorted(d.glob('ckpt_*.npz')):
        z = np.load(f); step = int(z['step'])
        args = ([jnp.asarray(z[f'W{i}'], jnp.float32) for i in range(4)], [jnp.asarray(z[f'b{i}'], jnp.float32) for i in range(4)],
                jnp.asarray(z['mean'], jnp.float32), jnp.asarray(z['std'], jnp.float32))
        r, rs, ln = [float(x) for x in score(*args, jax.random.fold_in(jax.random.PRNGKey(1000), step))]
        out[f.name] = dict(step=step, eval_reward=r, eval_reward_std=rs, eval_len=ln); print(name, f.name, round(r, 2), round(ln, 1), flush=True)
    (d / 'det_eval.json').write_text(json.dumps(out, indent=1))
