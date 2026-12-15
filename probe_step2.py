"""Step 2 (PREREG): is the off-policy under-speed what the reward prefers? Evaluation only.
Each of the 10 fixed P2 commands is held for 10 s in 32 environments of the training environment (run C's settings, kicks and
friction randomisation off). The policy sees the command scaled by s; the reward is computed against the true command.
R_s = per-environment reward summed over steps 250-499, averaged over the 9 non-zero commands; D_s = R_s - R_1 is paired
across s (same keys). --smoke runs the smoke checks K1-K4 instead.
usage: .venv-rl/bin/python probe_step2.py [--smoke]   -> results/step2.json"""
import json, sys
import numpy as np
import jax, jax.numpy as jnp
import td3
from td3 import go2_env, C_ENV, HERE
from brax.envs.wrappers.training import VmapWrapper, EpisodeWrapper

CMDS = np.array([r['cmd'] for r in json.loads((HERE / 'results' / 'd1.json').read_text())['F2_s0']['rows']], np.float32)
PER, STEPS, W0, VWIN = 32, 500, 250, 100          # envs per command, steps (10 s), reward window start, velocity window (2 s)
SCALES = [1.00, 1.02, 1.04, 1.06, 1.08, 1.10, 1.15, 1.20]
POLICIES = dict(P_s0='runs/P_s0/np/ckpt_00103219200.npz', P_s1='runs/P_s1/np/ckpt_00103219200.npz',
                P_s2='runs/P_s2/np/ckpt_00103219200.npz', F1_s0='runs/F1_s0/ckpt_0007064.npz', F1_s1='runs/F1_s1/ckpt_0007096.npz',
                F2_s0='runs/F2_s0/ckpt_0021744.npz', F2_s1='runs/F2_s1/ckpt_0021696.npz', F2_s2='runs/F2_s2/ckpt_0021800.npz')
N = PER * len(CMDS)
ENV = EpisodeWrapper(VmapWrapper(go2_env.Go2Joystick(num_envs=N, **(C_ENV | dict(dr_kick=None, dr_friction=None)))), 1000, 1)
TERMS = list(ENV.env.env.scales)
CMD = jnp.asarray(np.repeat(CMDS, PER, 0))       # env i holds command i // PER


def load(path):
    z = np.load(HERE / path); relu = 'act' in z.files and str(z['act']) == 'relu'
    p = tuple(jnp.asarray(z[k], jnp.float32) for k in ['W0', 'W1', 'W2', 'W3', 'b0', 'b1', 'b2', 'b3', 'mean', 'std'])
    return p, relu


def make_run(relu):
    act = jax.nn.relu if relu else jax.nn.swish   # td3.py actors: relu; go2-rl PPO: swish (ppo_det_eval.py)

    @jax.jit
    def run(p, s, key):
        W, b, mean, std = p[:4], p[4:8], p[8], p[9]

        def pi(o):
            h = (o.at[:, 45:48].set(CMD * s) - mean) / std
            for i in range(3):
                h = act(h @ W[i] + b[i])
            return jnp.tanh((h @ W[3] + b[3])[:, :12])
        st = ENV.reset(jax.random.split(key, N))
        st = st.replace(info=st.info | dict(command=CMD, steps_until_next_cmd=jnp.full((N,), 10 ** 6, jnp.int32)))

        def f(c, _):
            st, alive = c
            st = ENV.step(st, pi(st.obs['state']))
            d = st.pipeline_state
            out = dict(r=st.reward * alive, alive=alive, done=st.done, qpos=d.qpos, qvel=d.qvel,
                       terms=jnp.stack([st.metrics[f'reward/{k}'] for k in TERMS], -1))
            return (st, alive * (1 - st.done)), out
        _, out = jax.lax.scan(f, (st, jnp.ones(N)), None, STEPS)
        return out
    return run


def body_vel(qpos, qvel):
    """Body-frame linear velocity by hand: R(q)^T v, MuJoCo quaternion (w, x, y, z)."""
    w, x, y, z = np.moveaxis(qpos[..., 3:7], -1, 0)
    R = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                  np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                  np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)
    return np.einsum('...ji,...j->...i', R, qvel[..., :3])


def summarise(o):
    o = jax.device_get(o)
    v = body_vel(o['qpos'], o['qvel']); wz = o['qvel'][..., 5]           # free-joint angular velocity is body frame
    R_env = o['r'][W0:].sum(0).reshape(len(CMDS), PER)                    # (command, env)
    nz = np.any(CMDS != 0, 1); mv = np.hypot(CMDS[:, 0], CMDS[:, 1]) > 0; tw = ~mv & nz
    vm = v[-VWIN:].mean(0).reshape(len(CMDS), PER, 3).mean(1); wm = wz[-VWIN:].mean(0).reshape(len(CMDS), PER).mean(1)
    u = CMDS[:, :2] / np.maximum(np.hypot(CMDS[:, 0], CMDS[:, 1]), 1e-9)[:, None]
    e_par = ((vm[:, :2] - CMDS[:, :2]) * u).sum(1)
    terms = o['terms'][W0:].sum(0).reshape(len(CMDS), PER, -1)[nz].mean((0, 1)) * td3.go2_env.DEFAULTS['ctrl_dt']
    return dict(R=R_env[nz].mean(0), falls=int(o['done'].max(0).sum()), e_par_moving=float(e_par[mv].mean()),
                turn_short=float(np.mean(-np.sign(CMDS[tw, 2]) * (wm[tw] - CMDS[tw, 2]))),
                terms=dict(zip(TERMS, map(float, terms)))), o, v


def smoke():
    td3.cap_graphs(); key = jax.random.PRNGKey(2); ok = True
    cpu = dict(F2_s0=-0.0167, P_s0=0.0089)
    for name in ['F2_s0', 'P_s0']:
        p, relu = load(POLICIES[name]); run = make_run(relu)
        s1, o, v = summarise(run(p, 1.0, key)); s2, _, _ = summarise(run(p, 1.04, key))
        t = 300; k = TERMS.index('tracking_lin_vel_fine')
        hand = np.exp(-np.sum((np.asarray(CMD)[:, :2] - v[t, :, :2]) ** 2, -1) / C_ENV['tracking_sigma_fine'])
        k1 = float(np.max(np.abs((o['terms'][t, :, k] - hand) * o['alive'][t])))
        acc = np.clip(o['terms'].sum(-1) * go2_env.DEFAULTS['ctrl_dt'], 0, 1e4) * o['alive']
        k3 = float(np.max(np.abs(acc - o['r'])))
        dD = s2['R'] - s1['R']; se = float(dD.std(ddof=1) / np.sqrt(len(dD)))
        k2 = abs(s1['e_par_moving'] - cpu[name]) <= 0.008 and (name != 'F2_s0' or s1['e_par_moving'] < 0)
        print(f'{name}: K1 max|term-hand| {k1:.2e} {"PASS" if k1 < 1e-4 else "FAIL"} | K2 e_par {s1["e_par_moving"]:+.4f} '
              f'(CPU {cpu[name]:+.4f}) {"PASS" if k2 else "FAIL"} | K3 max|r-acc| {k3:.2e} {"PASS" if k3 < 1e-6 else "FAIL"} | '
              f'D_1.04 {dD.mean():+.4f} SE {se:.4f} turn_short {s1["turn_short"]:.4f} falls {s1["falls"]}', flush=True)
        ok &= k1 < 1e-4 and k2 and k3 < 1e-6
        if name == 'F2_s0':
            print(f'K4 SE(D_1.04) {se:.4f} {"PASS" if se <= 0.03 else "FAIL: raise PER"}'); ok &= se <= 0.03
    print('SMOKE', 'PASS' if ok else 'FAIL')


def main():
    td3.cap_graphs(); key = jax.random.PRNGKey(2); res = {}
    for name, path in POLICIES.items():
        p, relu = load(path); run = make_run(relu); base = None; res[name] = {}
        for s in SCALES:
            r, _, _ = summarise(run(p, s, key))
            base = r['R'] if base is None else base
            dD = r['R'] - base; se = float(dD.std(ddof=1) / np.sqrt(len(dD))) if s != 1.0 else 0.0
            res[name][str(s)] = dict(R=float(r['R'].mean()), D=float(dD.mean()), SE=se, falls=r['falls'],
                                     e_par_moving=r['e_par_moving'], turn_short=r['turn_short'], terms=r['terms'])
            print(f'{name} s={s:.2f} R {r["R"].mean():.4f} D {dD.mean():+.4f} SE {se:.4f} e_par {r["e_par_moving"]:+.4f} '
                  f'turn_short {r["turn_short"]:+.4f} falls {r["falls"]}', flush=True)
    (HERE / 'results' / 'step2.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    smoke() if '--smoke' in sys.argv else main()
