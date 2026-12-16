"""FastTD3 (Seo et al. 2025, github.com/younggyoseo/FastTD3 at 229ed59) in JAX, trained directly on go2-rl's MJX Go2 joystick
environment with PPO run C's environment settings. PREREG.md lists the settings (arm F1) and every deviation.

What follows FastTD3's train.py and fast_td3.py, line for line in intent:
  rollout   a = actor(norm(o)) + N(0, sigma_i), sigma_i ~ U(std_min, std_max) per environment, redrawn when its episode ends;
            the action is not clipped (FastTD3 passes it to the environment as is)
  buffer    per-environment ring of length L; sample batch/num_envs indices per environment, uniform over what is filled
  critic    two C51 critics, target action = clip(actor(norm(o')) + clip(N(0, 0.2), +-0.5), +-1) from the ONLINE actor,
            bootstrap = truncation or not done, target distribution taken from the critic with the lower mean (clipped
            double Q), cross-entropy loss summed over both critics
  actor     loss -min(Q1, Q2) with Q = sum softmax(logits) z, updated when update index i % policy_frequency == 1
  target    Polyak update after every critic update, tau 0.1
  optim     AdamW lr 3e-4, weight decay 0.1, no gradient clipping; matmuls in bf16 with float32 parameters (FastTD3 amp bf16)
Differences in implementation detail (PREREG amendment 1): normaliser statistics are updated from the rollout observations
only (FastTD3 also updates them from replay samples); dense-layer biases start at zero (PyTorch draws them uniformly).

Episodes: brax's EpisodeWrapper and AutoResetWrapper, exactly as brax PPO wraps the environment, with one pass-through
wrapper in between that keeps the observation before the reset, so a time-limit truncation bootstraps from the true next
state.

Outputs runs/<name>/: config.json, progress.jsonl (one line per checkpoint), ckpt_<iteration>.npz (actor + normaliser in
go2-rl's policy_np layout plus act='relu').
usage: GO2_NAV_SIM=... .venv-rl/bin/python td3.py --name F1_s0 --seed 0 --cap_s 1200"""
import argparse, functools, json, os, pathlib, sys, time
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
import numpy as np
import jax
import jax.numpy as jnp
import flax.linen as nn
import optax

HERE = pathlib.Path(__file__).resolve().parent
RL = pathlib.Path(os.environ.get('GO2_RL', HERE.parent / 'go2-estimator-policy' / 'third_party' / 'go2-rl'))
sys.path.insert(0, str(RL))
import go2_env  # noqa: E402
from brax.envs.base import Wrapper  # noqa: E402
from brax.envs.wrappers.training import VmapWrapper, EpisodeWrapper, AutoResetWrapper  # noqa: E402

C_ENV = json.loads(json.loads((RL / 'runs' / 'C' / 'config.json').read_text())['args']['env'])
F1 = dict(num_envs=1024, buffer_per_env=5120, batch=32768, num_updates=8, policy_frequency=2, tau=0.1, gamma=0.97,
          std_min=0.2, std_max=0.8, policy_noise=0.2, noise_clip=0.5, num_atoms=101, v_min=-10.0, v_max=10.0,
          critic_hidden=1024, actor_hidden=512, init_scale=0.01, lr=3e-4, weight_decay=0.1, learning_starts=10,
          bf16=True, norm_eps=1e-2, episode_length=1000,
          clip_explore=False,   # step 1 factor (a): clip the exploration action to [-1, 1] (FastTD3 does not)
          weight_decay_actor=None,   # step 4 factor (d): actor-only AdamW weight decay; None = weight_decay (unchanged)
          env={})               # step 1 factor (c): go2_env overrides on top of run C's settings


class KeepNextObs(Wrapper):
    """Stores the step's observation in info before AutoResetWrapper swaps in the start observation."""

    def reset(self, rng):
        s = self.env.reset(rng); s.info['next_obs'] = s.obs; return s

    def step(self, state, action):
        s = self.env.step(state, action); s.info['next_obs'] = s.obs; return s


def make_env(n, **over):
    return AutoResetWrapper(KeepNextObs(EpisodeWrapper(VmapWrapper(go2_env.Go2Joystick(num_envs=n, **(C_ENV | over))), 1000, 1)))


# ---------------------------------------------------------------- networks
_torch_like = nn.initializers.variance_scaling(1 / 3, 'fan_in', 'uniform')   # PyTorch nn.Linear default weight init


class Actor(nn.Module):
    hidden: int; n_act: int; init_scale: float; dtype: object

    @nn.compact
    def __call__(self, x):
        for k in (self.hidden, self.hidden // 2, self.hidden // 4):
            x = nn.relu(nn.Dense(k, dtype=self.dtype, kernel_init=_torch_like)(x))
        x = nn.Dense(self.n_act, dtype=self.dtype, kernel_init=nn.initializers.normal(self.init_scale))(x)
        return jnp.tanh(x.astype(jnp.float32))


class QNet(nn.Module):
    hidden: int; atoms: int; dtype: object

    @nn.compact
    def __call__(self, obs, act):
        x = jnp.concatenate([obs, act], -1)
        for k in (self.hidden, self.hidden // 2, self.hidden // 4):
            x = nn.relu(nn.Dense(k, dtype=self.dtype, kernel_init=_torch_like)(x))
        return nn.Dense(self.atoms, dtype=self.dtype, kernel_init=_torch_like)(x).astype(jnp.float32)


def project(next_probs, r, boot, gamma, z, v_min, v_max):
    """C51 projection of r + boot gamma z onto the support z, as FastTD3's DistributionalQNetwork.projection."""
    A = z.shape[0]; dz = (v_max - v_min) / (A - 1)
    tz = jnp.clip(r[:, None] + boot[:, None] * gamma * z[None], v_min, v_max)
    b = (tz - v_min) / dz
    l = jnp.floor(b).astype(jnp.int32); u = jnp.ceil(b).astype(jnp.int32)
    is_int = l == u
    l2 = jnp.where(is_int & (l > 0), l - 1, l); u2 = jnp.where(is_int & (l == 0), u + 1, u)
    rows = jnp.arange(r.shape[0])[:, None]
    out = jnp.zeros_like(next_probs)
    out = out.at[rows, l2].add(next_probs * (u2 - b)).at[rows, u2].add(next_probs * (b - l2))
    return out


# ---------------------------------------------------------------- normaliser (FastTD3 EmpiricalNormalization)
def norm_init(d):
    return dict(mean=jnp.zeros(d), var=jnp.ones(d), count=jnp.zeros((), jnp.float32))


def norm_update(s, x):
    n = x.shape[0]; bm = x.mean(0); bv = x.var(0); tot = s['count'] + n
    mean = s['mean'] + (bm - s['mean']) * (n / tot)
    d2 = bm - mean                                  # FastTD3 uses the updated mean here
    var = (s['var'] * s['count'] + bv * n + d2 ** 2 * (s['count'] * n / tot)) / tot
    return dict(mean=mean, var=var, count=tot)


def norm(s, x, eps):
    return (x - s['mean']) / (jnp.sqrt(s['var']) + eps)


# ---------------------------------------------------------------- learner
class Learner:
    def __init__(self, cfg, n_obs=48, n_cobs=None, n_act=12):
        self.c = c = cfg
        dt = jnp.bfloat16 if c['bf16'] else jnp.float32
        self.actor = Actor(c['actor_hidden'], n_act, c['init_scale'], dt)
        self.q = QNet(c['critic_hidden'], c['num_atoms'], dt)
        self.z = jnp.linspace(c['v_min'], c['v_max'], c['num_atoms'])
        self.opt = optax.adamw(c['lr'], weight_decay=c['weight_decay'])
        wda = c.get('weight_decay_actor')
        self.opt_actor = self.opt if wda is None else optax.adamw(c['lr'], weight_decay=wda)
        self.n_obs, self.n_cobs, self.n_act = n_obs, n_cobs, n_act

    def init(self, key):
        ka, kq = jax.random.split(key)
        pa = self.actor.init(ka, jnp.zeros((1, self.n_obs)))
        pq = jax.vmap(lambda k: self.q.init(k, jnp.zeros((1, self.n_cobs)), jnp.zeros((1, self.n_act))))(jax.random.split(kq))
        return dict(actor=pa, q=pq, q_targ=pq, opt_a=self.opt_actor.init(pa), opt_q=self.opt.init(pq))

    def qs(self, pq, o, a):
        return jax.vmap(self.q.apply, in_axes=(0, None, None))(pq, o, a)          # (2, B, atoms)

    def critic_update(self, p, batch, key):
        c = self.c; o, co, a, r, d, tr, o2, co2 = batch
        noise = jnp.clip(jax.random.normal(key, a.shape) * c['policy_noise'], -c['noise_clip'], c['noise_clip'])
        a2 = jnp.clip(self.actor.apply(p['actor'], o2) + noise, -1.0, 1.0)
        boot = jnp.maximum(tr, 1.0 - d)
        lt = self.qs(p['q_targ'], co2, a2)
        proj = jax.vmap(lambda lg: project(jax.nn.softmax(lg), r, boot, c['gamma'], self.z, c['v_min'], c['v_max']))(lt)
        vals = (proj * self.z).sum(-1)              # (2, B): FastTD3 compares the values of the projected distributions
        tgt = jax.lax.stop_gradient(jnp.where((vals[0] < vals[1])[:, None], proj[0], proj[1]))

        def loss(pq):
            lg = self.qs(pq, co, a)
            return -(tgt[None] * jax.nn.log_softmax(lg)).sum(-1).mean(-1).sum(), vals[0]
        (l, v1), g = jax.value_and_grad(loss, has_aux=True)(p['q'])
        upd, opt_q = self.opt.update(g, p['opt_q'], p['q'])
        q = optax.apply_updates(p['q'], upd)
        q_targ = jax.tree_util.tree_map(lambda t, s: t * (1 - c['tau']) + s * c['tau'], p['q_targ'], q)
        return p | dict(q=q, q_targ=q_targ, opt_q=opt_q), dict(qf_loss=l, qf_max=v1.max(), qf_min=v1.min())

    def actor_update(self, p, batch):
        o, co = batch[0], batch[1]

        def loss(pa):
            v = (jax.nn.softmax(self.qs(p['q'], co, self.actor.apply(pa, o))) * self.z).sum(-1)
            return -jnp.minimum(v[0], v[1]).mean()
        l, g = jax.value_and_grad(loss)(p['actor'])
        upd, opt_a = self.opt_actor.update(g, p['opt_a'], p['actor'])
        return p | dict(actor=optax.apply_updates(p['actor'], upd), opt_a=opt_a), l


def buffer_init(N, L, n_obs, n_cobs, n_act):
    f = lambda *s: jnp.zeros((N, L) + s, jnp.float32)  # noqa: E731
    return dict(o=f(n_obs), o2=f(n_obs), co=f(n_cobs), co2=f(n_cobs), a=f(n_act), r=f(), d=jnp.zeros((N, L), jnp.uint8),
                tr=jnp.zeros((N, L), jnp.uint8))


def buffer_bytes(buf):
    return sum(int(x.size) * x.dtype.itemsize for x in buf.values())


def make_trainer(cfg, env):
    c = cfg; N = c['num_envs']; L = c['buffer_per_env']; per_env = max(1, c['batch'] // N)
    n_obs = env.observation_size['state']; n_cobs = env.observation_size['privileged_state']
    lr = Learner(c, n_obs, n_cobs)

    def iteration(carry, _):
        st, buf, ptr, p, nst, sig, key = carry
        key, k_sig, k_act, k_upd = jax.random.split(key, 4)
        sig = jnp.where(st.done[:, None] > 0, jax.random.uniform(k_sig, (N, 1), minval=c['std_min'], maxval=c['std_max']), sig)
        o, co = st.obs['state'], st.obs['privileged_state']
        nst = dict(o=norm_update(nst['o'], o), co=norm_update(nst['co'], co))
        a = lr.actor.apply(p['actor'], norm(nst['o'], o, c['norm_eps'])) + jax.random.normal(k_act, (N, lr.n_act)) * sig
        if c['clip_explore']:
            a = jnp.clip(a, -1.0, 1.0)
        st = env.step(st, a)
        nx = st.info['next_obs']; i = ptr % L
        put = lambda b, x: jax.lax.dynamic_update_index_in_dim(b, x.astype(b.dtype), i, 1)  # noqa: E731
        buf = dict(o=put(buf['o'], o), o2=put(buf['o2'], nx['state']), co=put(buf['co'], co),
                   co2=put(buf['co2'], nx['privileged_state']), a=put(buf['a'], a), r=put(buf['r'], st.reward),
                   d=put(buf['d'], st.done), tr=put(buf['tr'], st.info['truncation']))
        ptr = ptr + 1

        def updates(p):
            def one(p, xs):
                j, k = xs; k1, k2 = jax.random.split(k)
                idx = jax.random.randint(k1, (N, per_env), 0, jnp.minimum(ptr, L))
                g = lambda x: jnp.take_along_axis(x, idx.reshape(idx.shape + (1,) * (x.ndim - 2)), 1).reshape((N * per_env,) + x.shape[2:])  # noqa: E731
                eo = c['norm_eps']
                batch = (norm(nst['o'], g(buf['o']), eo), norm(nst['co'], g(buf['co']), eo), g(buf['a']), g(buf['r']),
                         g(buf['d']).astype(jnp.float32), g(buf['tr']).astype(jnp.float32),
                         norm(nst['o'], g(buf['o2']), eo), norm(nst['co'], g(buf['co2']), eo))
                p, m = lr.critic_update(p, batch, k2)
                p, la = jax.lax.cond(j % c['policy_frequency'] == 1, lambda p: lr.actor_update(p, batch),
                                     lambda p: (p, jnp.float32(jnp.nan)), p)
                return p, m | dict(actor_loss=la)
            p, m = jax.lax.scan(one, p, (jnp.arange(c['num_updates']), jax.random.split(k_upd, c['num_updates'])))
            return p, jax.tree_util.tree_map(jnp.nanmean, m)
        zero = dict(qf_loss=jnp.float32(jnp.nan), qf_max=jnp.float32(jnp.nan), qf_min=jnp.float32(jnp.nan),
                    actor_loss=jnp.float32(jnp.nan))
        p, m = jax.lax.cond(ptr > c['learning_starts'], updates, lambda p: (p, zero), p)
        m = m | dict(env_reward=st.reward.mean(), done_frac=st.done.mean())
        return (st, buf, ptr, p, nst, sig, key), m

    def chunk(carry, n):
        carry, m = jax.lax.scan(iteration, carry, None, length=n)
        return carry, jax.tree_util.tree_map(jnp.nanmean, m)
    return lr, jax.jit(chunk, static_argnums=1, donate_argnums=0)


# ---------------------------------------------------------------- evaluation (brax PPO's in-loop convention)
def make_eval(n=128, steps=1000, **over):
    env = EpisodeWrapper(VmapWrapper(go2_env.Go2Joystick(num_envs=n, **(C_ENV | over))), steps, 1)

    def run(pi, key):
        """pi(obs_state, key) -> action. Returns mean over environments of the episode reward (sum while not yet done) and
        mean episode length, as brax's EvalWrapper does."""
        k0, k1 = jax.random.split(key)
        st = env.reset(jax.random.split(k0, n))

        def f(c, k):
            st, ret, alive, length = c
            st = env.step(st, pi(st.obs['state'], k))
            ret = ret + jnp.where(alive > 0, st.reward, 0.0); length = length + alive
            return (st, ret, alive * (1 - st.done), length), None
        (st, ret, alive, length), _ = jax.lax.scan(f, (st, jnp.zeros(n), jnp.ones(n), jnp.zeros(n)), jax.random.split(k1, steps))
        return ret.mean(), ret.std(), length.mean()
    return run


def export(path, p, nst, cfg, step):
    """Actor + observation normaliser in go2-rl policy_np's npz layout (W0..W3, b0..b3, mean, std), act='relu'.
    std holds sqrt(var) + eps so that policy_np's (o - mean) / std equals FastTD3's normalisation."""
    pa = jax.device_get(p['actor'])['params']; s = jax.device_get(nst['o'])
    e = C_ENV | {k: go2_env.DEFAULTS[k] for k in ('kp', 'kd', 'action_scale', 'ctrl_dt', 'pd_dt')}
    arrs = dict(mean=np.asarray(s['mean'], np.float64), std=np.sqrt(np.asarray(s['var'], np.float64)) + cfg['norm_eps'])
    for i in range(4):
        arrs[f'W{i}'] = np.asarray(pa[f'Dense_{i}']['kernel'], np.float64); arrs[f'b{i}'] = np.asarray(pa[f'Dense_{i}']['bias'], np.float64)
    arrs |= dict(kp=e['kp'], kd=e['kd'], action_scale=e['action_scale'], ctrl_dt=e['ctrl_dt'], pd_dt=e['pd_dt'], step=step,
                 obs_linvel=True, obs_history=1, act='relu')
    np.savez(path, **arrs)


def cap_graphs(n=2):   # go2-rl train.py's Warp CUDA-graph cap (its DECISIONS D7), same value as run C
    try:
        from warp._src.jax import ffi as wffi
        for cl in list(wffi._FFI_CALLABLE_REGISTRY.values()):
            if cl.graph_cache_max is None or cl.graph_cache_max > n:
                cl.graph_cache_max = n
    except Exception as e:  # noqa: BLE001
        print('cap_graphs failed', repr(e), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--cap_s', type=float, default=1200.0, help='training wall-clock cap (eval time excluded)')
    ap.add_argument('--ckpt_s', type=float, default=15.0, help='checkpoint every this many seconds of training')
    ap.add_argument('--chunk', type=int, default=8, help='iterations per jitted call')
    ap.add_argument('--cfg', type=str, default='{}', help='JSON overrides of F1')
    ap.add_argument('--max_it', type=int, default=None, help='stop after this many iterations (step 1)')
    ap.add_argument('--ckpt_it', type=int, default=None, help='checkpoint every this many iterations instead of ckpt_s')
    a = ap.parse_args()
    cfg = F1 | json.loads(a.cfg)
    out = HERE / 'runs' / a.name; out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(dict(args=vars(a), cfg=cfg, env=C_ENV, jax=jax.__version__, devices=str(jax.devices()),
                                                     cuda_visible=os.environ.get('CUDA_VISIBLE_DEVICES'),
                                                     date_u=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())), indent=1))
    env = make_env(cfg['num_envs'], **cfg['env'])
    run_eval = make_eval(**cfg['env'])
    t0 = time.time()        # after building both environments, as go2-rl train.py sets its t0 (PREREG amendment 1)
    lr, chunk = make_trainer(cfg, env)
    key = jax.random.PRNGKey(a.seed); key, k_env, k_p, k_sig, k_ev = jax.random.split(key, 5)
    st = jax.jit(env.reset)(jax.random.split(k_env, cfg['num_envs']))
    p = lr.init(k_p)
    buf = buffer_init(cfg['num_envs'], cfg['buffer_per_env'], lr.n_obs, lr.n_cobs, lr.n_act)
    nst = dict(o=norm_init(lr.n_obs), co=norm_init(lr.n_cobs))
    sig = jax.random.uniform(k_sig, (cfg['num_envs'], 1), minval=cfg['std_min'], maxval=cfg['std_max'])
    # donation rejects aliased leaves: q_targ starts as q, and info['next_obs'] / ['first_obs'] alias obs. Copy only those; a
    # copy of the whole carry doubled the 5.7 GB buffer at start-up and F1_s0 ran out of memory (tests/diag_oom.py)
    cp = lambda t: jax.tree_util.tree_map(jnp.copy, t)  # noqa: E731
    carry = (cp(st), buf, jnp.zeros((), jnp.int32), p | dict(q_targ=cp(p['q_targ'])), nst, sig, key)
    nb = buffer_bytes(buf); del st, buf, p
    print(f'buffer {nb / 2 ** 30:.3f} GiB = {cfg["num_envs"]} x {cfg["buffer_per_env"]} x '
          f'{nb / (cfg["num_envs"] * cfg["buffer_per_env"]):.1f} B', flush=True)
    eval_jit = jax.jit(lambda pa, ns, k: run_eval(lambda o, _: lr.actor.apply(pa, norm(ns, o, cfg['norm_eps'])), k))
    log = open(out / 'progress.jsonl', 'a'); it = 0; eval_s = 0.0

    def checkpoint(carry, m):
        nonlocal eval_s
        p, nst = carry[3], carry[4]
        export(out / f'ckpt_{it:07d}.npz', p, nst, cfg, it * cfg['num_envs'])
        train_s = time.time() - t0 - eval_s
        te = time.time()
        r, rs, ln = jax.device_get(eval_jit(p['actor'], nst['o'], jax.random.fold_in(k_ev, it)))
        eval_s += time.time() - te
        mem = jax.local_devices()[0].memory_stats() or {}
        rec = dict(it=it, env_steps=it * cfg['num_envs'], train_s=train_s, eval_s_cum=eval_s, wall_s=time.time() - t0,
                   eval_reward=float(r), eval_reward_std=float(rs), eval_len=float(ln), **{k: float(v) for k, v in m.items()},
                   peak_GB=mem.get('peak_bytes_in_use', 0) / 1e9, in_use_GB=mem.get('bytes_in_use', 0) / 1e9)
        log.write(json.dumps(rec) + '\n'); log.flush()
        g = lambda k: m.get(k, np.nan)  # noqa: E731
        print(f'[{time.strftime("%H:%M:%S")}] it {it:6d} steps {it * cfg["num_envs"] / 1e6:6.2f}M train {train_s:7.1f}s '
              f'eval R {r:6.2f} len {ln:6.1f} | qf {g("qf_loss"):.3f} q[{g("qf_min"):.2f},{g("qf_max"):.2f}] '
              f'actor {g("actor_loss"):.3f} envR {g("env_reward"):.4f} peak {rec["peak_GB"]:.2f} GB', flush=True)
        if it > cfg['learning_starts'] + a.chunk and not all(np.isfinite(v) for v in m.values()):
            print('WARNING non-finite metrics', m, flush=True)
        return train_s

    last_ck = checkpoint(carry, {}); last_it = 0
    while True:
        carry, m = chunk(carry, a.chunk); it += a.chunk
        m = jax.device_get(m)
        if it == a.chunk:
            cap_graphs()
        train_s = time.time() - t0 - eval_s
        stop = train_s >= a.cap_s or (a.max_it is not None and it >= a.max_it)
        due = (it - last_it >= a.ckpt_it) if a.ckpt_it else (train_s - last_ck >= a.ckpt_s)
        if due or stop:
            last_ck = checkpoint(carry, m); last_it = it
            if stop:
                break
    log.close()
    print(f'done: {it} iterations, {it * cfg["num_envs"] / 1e6:.2f} M env steps, train {last_ck:.0f} s, eval {eval_s:.0f} s',
          flush=True)


if __name__ == '__main__':
    main()
