"""Smoke test (PREREG step 0, criteria S1-S7 fixed there). Two halves, because the GPU learner and the CPU harness live in
different environments:
  gpu  (.venv-rl):           S3 brax-convention eval reward of PPO C, S4 export (writes smoke/s4.npz), S5 C51 projection,
                             S6 buffer byte accounting
  cpu  (go2-nav-sim venv):   S1 PPO C P2 through eval_p2.py, S4 numpy side, S2 and S7 P2 of the tiny F1 run's checkpoints
S7's training run itself is td3.py (see smoke.sh). Results go to smoke/smoke_<half>.json, one PASS/FAIL per check."""
import json, os, pathlib, sys
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / 'smoke'; OUT.mkdir(exist_ok=True)
res = {}


def check(name, ok, **kw):
    res[name] = dict(kw, result='PASS' if ok else 'FAIL'); print(name, res[name], flush=True)


def gpu():
    import jax, jax.numpy as jnp
    import td3
    # S5: hand-computed projection. Support [-10, 10], 101 atoms, spacing 0.2: z[51] = 0.2, z[52] = 0.4, z[50] = 0
    z = jnp.linspace(-10.0, 10.0, 101)
    p = jnp.zeros((2, 101)).at[:, 70].set(1.0)
    out = np.asarray(td3.project(p, jnp.array([0.25, 0.0]), jnp.array([0.0, 1.0]), 0.97, z, -10.0, 10.0))
    want0 = np.zeros(101); want0[51], want0[52] = 0.75, 0.25
    # second row: r 0, bootstrap 1, all mass at z[70] = 4.0 -> 3.88 = -10 + 0.2 * 69.4 -> 0.6 on z[69], 0.4 on z[70]
    want1 = np.zeros(101); want1[69], want1[70] = 0.6, 0.4
    err = max(np.abs(out[0] - want0).max(), np.abs(out[1] - want1).max())
    check('S5_projection', err < 1e-4, max_abs_err=float(err))
    # S6: byte accounting of the replay buffer
    buf = td3.buffer_init(16, 32, 48, 81, 12)
    check('S6_buffer_bytes', td3.buffer_bytes(buf) == 16 * 32 * 1086, bytes=td3.buffer_bytes(buf), want=16 * 32 * 1086)
    del buf
    # S4: export of a random actor with a non-trivial normaliser; JAX on CPU in float32, no bf16
    cfg = td3.F1 | dict(bf16=False, init_scale=1.0)
    lr = td3.Learner(cfg, 48, 81)
    with jax.default_device(jax.devices('cpu')[0]):
        params = lr.init(jax.random.PRNGKey(3))
        k1, k2, k3 = jax.random.split(jax.random.PRNGKey(4), 3)
        nst = dict(o=dict(mean=jax.random.normal(k1, (48,)), var=jnp.exp(jax.random.normal(k2, (48,))), count=jnp.float32(10)))
        o = np.asarray(jax.random.normal(k3, (1000, 48)) * 2.0, np.float32)
        a = np.asarray(lr.actor.apply(params['actor'], td3.norm(nst['o'], o, cfg['norm_eps'])))
    td3.export(OUT / 's4_policy.npz', params, nst, cfg, 0)
    np.savez(OUT / 's4.npz', obs=o, act=a)
    check('S4_export_written', bool(np.isfinite(a).all() and np.abs(a).max() > 0.1), act_abs_max=float(np.abs(a).max()))
    # S3: brax-convention in-loop evaluation of PPO C's final policy, stochastic as brax PPO evaluates by default
    #     (deterministic_eval=False in brax 0.14.2 ppo.train), against brax's last logged evaluation of C: 45.6
    zc = np.load(td3.RL / 'runs' / 'C' / 'final.npz')
    W = [jnp.asarray(zc[f'W{i}'], jnp.float32) for i in range(4)]; b = [jnp.asarray(zc[f'b{i}'], jnp.float32) for i in range(4)]
    mean, std = jnp.asarray(zc['mean'], jnp.float32), jnp.asarray(zc['std'], jnp.float32)

    def ppo_pi(o, k, stochastic=True):
        h = (o - mean) / std
        for i in range(3):
            h = jax.nn.swish(h @ W[i] + b[i])
        y = h @ W[3] + b[3]
        loc, sc = y[..., :12], jax.nn.softplus(y[..., 12:]) + 0.001
        return jnp.tanh(loc + (sc * jax.random.normal(k, loc.shape) if stochastic else 0.0))
    run = td3.make_eval()
    r, rs, ln = [float(x) for x in jax.jit(lambda k: run(ppo_pi, k))(jax.random.PRNGKey(0))]
    check('S3_eval_reward_PPO_C_stochastic', abs(r - 45.6) <= 1.5, measured=r, sd=rs, length=ln, want='45.6 +- 1.5')
    rd, rsd, lnd = [float(x) for x in jax.jit(lambda k: run(lambda o, kk: ppo_pi(o, kk, False), k))(jax.random.PRNGKey(0))]
    res['S3_info_deterministic'] = dict(measured=rd, sd=rsd, length=lnd); print('S3 deterministic (info)', rd, rsd, lnd)


def cpu():
    import eval_p2
    from multiprocessing import Pool
    C = eval_p2.RL / 'runs' / 'C' / 'final.npz'
    _, e, f = eval_p2.score(C)
    check('S1_PPO_C_P2', abs(e - 0.011955) <= 0.0006 and f == 0, P2=e, falls=f, want='0.011955 +- 0.0006, 0 falls')
    z = np.load(OUT / 's4.npz'); pol = eval_p2.ReluPolicy(OUT / 's4_policy.npz')
    err = float(np.abs(pol(z['obs']) - z['act']).max())
    check('S4_export_matches_jax', err <= 1e-5, max_abs_err=err)
    run = HERE / 'runs' / 'smoke_F1'
    files = sorted(run.glob('ckpt_*.npz'))
    with Pool(16) as p:
        sc = p.map(eval_p2.score, files)
    (run / 'p2.json').write_text(json.dumps({pathlib.Path(f).name: [e, fl] for f, e, fl in sc}, indent=1))
    f0, e0, fl0 = sc[0]
    check('S2_untrained_actor_P2', abs(e0 - 0.280) <= 0.01 and fl0 == 0, ckpt=pathlib.Path(f0).name, P2=e0, falls=fl0,
          want='0.280 +- 0.01, 0 falls')
    ok = all(np.isfinite(e) for _, e, _ in sc)
    check('S7_checkpoints_scored', ok and len(sc) >= 3, n=len(sc), last=[pathlib.Path(sc[-1][0]).name, sc[-1][1], sc[-1][2]])


if __name__ == '__main__':
    {'gpu': gpu, 'cpu': cpu}[sys.argv[1]]()
    (OUT / f'smoke_{sys.argv[1]}.json').write_text(json.dumps(res, indent=1))
