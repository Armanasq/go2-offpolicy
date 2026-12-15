"""Finding: MuJoCo Warp printed "solver iterations limit reached" (and "linesearch iterations limit reached") 3-8 times in each
F1/F2 training log and never in the three PPO logs. wp.printf prints once per world and physics step that hits the limit.
Hypothesis: FastTD3's exploration is unclipped (tanh output + N(0, sigma), sigma up to 0.8), so joint targets go far
outside what PPO's tanh-bounded actions reach, and the extreme torques and contacts make the constraint solver hit 100
iterations. Test: step go2_env (run C settings, 1024 envs, brax autoreset as in td3.py) under three action laws and count
(a) envs whose last physics substep used all 100 solver iterations (d._impl.solver_niter), (b) non-finite states:
  bounded   a ~ U(-1, 1), the range PPO's tanh actions live in
  explore   a = N(0, sigma_i), sigma_i ~ U(0.2, 0.8) per env, unclipped: FastTD3's rollout around a zero-mean actor
  clipped   explore, clipped to [-1, 1]
Second round (after the first found 1 warning in 18 M random-action env steps against about 0.5 per M in training): the
same three laws around a trained actor, a = actor(o) [+ noise], loaded from a td3.py checkpoint given as NPZ:
  actor_det, actor_explore (unclipped noise, as in training), actor_clipped
usage: python tests/diag_solver_warn.py LAW STEPS [NPZ]   (one law per process, so printed warnings can be counted per law)"""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import jax, jax.numpy as jnp
import td3

law, steps, N = sys.argv[1], int(sys.argv[2]), 1024
env = td3.make_env(N)


if law.startswith('actor'):
    z = np.load(sys.argv[3]); W = [jnp.asarray(z[f'W{i}'], jnp.float32) for i in range(4)]
    B = [jnp.asarray(z[f'b{i}'], jnp.float32) for i in range(4)]; MU, SD = jnp.asarray(z['mean'], jnp.float32), jnp.asarray(z['std'], jnp.float32)


def actor(o):
    h = (o - MU) / SD
    for i in range(3):
        h = jax.nn.relu(h @ W[i] + B[i])
    return jnp.tanh(h @ W[3] + B[3])


def act(k, sig, o=None):
    if law.startswith('actor'):
        a = actor(o)
        if law == 'actor_det':
            return a
        a = a + jax.random.normal(k, (N, 12)) * sig
        return jnp.clip(a, -1.0, 1.0) if law == 'actor_clipped' else a
    if law == 'bounded':
        return jax.random.uniform(k, (N, 12), minval=-1.0, maxval=1.0)
    a = jax.random.normal(k, (N, 12)) * sig
    return jnp.clip(a, -1.0, 1.0) if law == 'clipped' else a


@jax.jit
def run(st, key, sig):
    def f(st, k):
        st = env.step(st, act(k, sig, st.obs['state']))
        q = st.pipeline_state.qpos
        return st, (st.pipeline_state._impl.solver_niter, jnp.all(jnp.isfinite(q), -1), st.done)
    return jax.lax.scan(f, st, jax.random.split(key, steps))


k0, k1, k2 = jax.random.split(jax.random.PRNGKey(0), 3)
st = jax.jit(env.reset)(jax.random.split(k0, N))
sig = jax.random.uniform(k2, (N, 1), minval=0.2, maxval=0.8)
st, (niter, finite, done) = run(st, k1, sig)
niter, finite, done = map(np.asarray, (niter, finite, done))
res = dict(law=law, npz=pathlib.Path(sys.argv[3]).name if len(sys.argv) > 3 else None, env_steps=int(niter.size), niter_max=int(niter.max()), niter_mean=float(niter.mean()),
           at_limit=int((niter >= 100).sum()), nonfinite=int((~finite).sum()), done_frac=float(done.mean()))
print('RESULT', json.dumps(res), flush=True)
