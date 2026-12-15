"""Step 1 smoke test (PREREG step 1, T1-T5; T6 is a short run on server B, see run_step1.sh).
  gpu (.venv-rl): T3 clipping reaches the buffer, T4 support and projection, T5 kernel override and hand value
  cpu (go2-nav-sim venv): T1 C's P2 through eval_p2, T2 D1 decomposition of C reproduces P2
Writes smoke/step1_<half>.json."""
import json, pathlib, sys
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
res = {}


def check(name, ok, **kw):
    res[name] = dict(kw, result='PASS' if ok else 'FAIL'); print(name, res[name], flush=True)


def gpu():
    import jax, jax.numpy as jnp
    import td3
    # T4: support [-2.5, 2.5], 101 atoms; r = 0.125, no bootstrap -> 0.5 on z = 0.10 (index 52) and 0.5 on z = 0.15 (53)
    z = jnp.linspace(-2.5, 2.5, 101)
    p = jnp.zeros((1, 101)).at[0, 10].set(1.0)
    out = np.asarray(td3.project(p, jnp.array([0.125]), jnp.array([0.0]), 0.97, z, -2.5, 2.5))[0]
    want = np.zeros(101); want[52] = want[53] = 0.5
    sp = float(np.diff(np.asarray(z)).max() - 0.05), float(np.diff(np.asarray(z)).min() - 0.05)
    check('T4_support', max(map(abs, sp)) < 1e-6 and np.abs(out - want).max() < 1e-4, spacing_err=sp,
          proj_err=float(np.abs(out - want).max()))
    # T5: kernel override reaches the environment; fine tracking term at a 0.1 m/s error = exp(-0.01 / 0.05)
    env = td3.go2_env.Go2Joystick(num_envs=1, **(td3.C_ENV | dict(tracking_sigma_fine=0.05)))
    v = float(td3.go2_env.r_tracking_lin_vel(jnp.array([0.5, 0.0, 0.0]), jnp.array([0.4, 0.0, 0.0]), env.cfg['tracking_sigma_fine']))
    check('T5_kernel', env.cfg['tracking_sigma_fine'] == 0.05 and abs(v - np.exp(-0.2)) < 1e-6, sigma=env.cfg['tracking_sigma_fine'],
          term=v, want=float(np.exp(-0.2)))
    # T3: 20 iterations of the real F2 step with and without clipping; inspect the stored actions
    envb = td3.make_env(1024)
    for clip in (False, True):
        cfg = td3.F1 | dict(num_updates=2, buffer_per_env=32, clip_explore=clip)
        lr, chunk = td3.make_trainer(cfg, envb)
        st = jax.jit(envb.reset)(jax.random.split(jax.random.PRNGKey(0), 1024)); p = lr.init(jax.random.PRNGKey(1))
        cp = lambda t: jax.tree_util.tree_map(jnp.copy, t)  # noqa: E731
        carry = (cp(st), td3.buffer_init(1024, 32, 48, lr.n_cobs, 12), jnp.zeros((), jnp.int32), p | dict(q_targ=cp(p['q_targ'])),
                 dict(o=td3.norm_init(48), co=td3.norm_init(lr.n_cobs)),
                 jax.random.uniform(jax.random.PRNGKey(2), (1024, 1), minval=0.2, maxval=0.8), jax.random.PRNGKey(3))
        carry, _ = chunk(carry, 20)
        a = np.asarray(carry[1]['a'][:, :20]); res[f'T3_clip_{clip}'] = dict(max_abs=float(np.abs(a).max()),
                                                                             frac_outside=float((np.abs(a) > 1).mean()))
        print('T3', clip, res[f'T3_clip_{clip}'], flush=True)
    check('T3_clip', res['T3_clip_True']['max_abs'] <= 1.0 and res['T3_clip_False']['frac_outside'] > 0,
          clipped=res['T3_clip_True'], base=res['T3_clip_False'])


def cpu():
    import eval_p2, d1_decompose
    C = eval_p2.RL / 'runs' / 'C' / 'final.npz'
    _, e, f = eval_p2.score(C)
    check('T1_PPO_C_P2', abs(e - 0.011955) <= 0.0006 and f == 0, P2=e, falls=f)
    _, r = d1_decompose.decompose(('C', C))
    check('T2_D1_reproduces_P2', abs(r['P2'] - 0.011955225858588329) < 1e-12 and abs(r['P2'] - e) < 1e-12, P2_d1=r['P2'],
          diff=abs(r['P2'] - e))


if __name__ == '__main__':
    {'gpu': gpu, 'cpu': cpu}[sys.argv[1]]()
    (HERE / 'smoke' / f'step1_{sys.argv[1]}.json').write_text(json.dumps(res, indent=1))
