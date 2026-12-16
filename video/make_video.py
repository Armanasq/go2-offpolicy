"""Off-policy video: PPO, FastTD3 (F2) and the same F2 policy shown its command x1.03, replayed side by side in MuJoCo.

Real rollouts only, on the CPU harness that defines P2 (go2-rl's HarnessController on go2-nav-sim's model, module 16's
settled stand, 4 ms torque hold and rate-limited commands). Seed 0 of each method, fixed before rendering. Each panel's
camera follows a ghost marker that moves at the commanded velocity from the robot's start pose, so a robot that walks
slower than commanded falls behind its marker. The bottom plot is the accumulated lag behind the commanded motion.
usage: GO2_NAV_SIM=... python video/make_video.py OUT.mp4   (go2-nav-sim .venv-modules; MUJOCO_GL=egl)
Writes OUT.mp4 and OUT.json (per-scene lag and speed numbers)."""
import json, pathlib, subprocess, sys
import numpy as np
import mujoco
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import eval_p2  # noqa: E402
Lr, sim = eval_p2.EV.Lr, eval_p2.EV.sim

FPS, W, H = 30, 1280, 720
PW, PH, GAP, HEAD, PLOT = 424, 456, 4, 44, 220             # 3 x 424 + 2 x 4 = 1280; 44 + 456 + 220 = 720
POLICIES = [('PPO', 'runs/P_s0/np/ckpt_00103219200.npz', 1.0, (40, 40, 40)),
            ('FastTD3 (F2)', 'runs/F2_s0/ckpt_0021744.npz', 1.0, (33, 102, 172)),
            ('F2, shown command x1.03', 'runs/F2_s0/ckpt_0021744.npz', 1.03, (178, 24, 43))]
SCENES = [dict(key='walk', title='Walk forward at 0.5 m/s  ·  the camera follows the commanded position (green)',
               profile=[(16.0, (0.5, 0.0, 0.0))], dur=16.0),
          dict(key='turn', title='Turn in place at 0.8 rad/s  ·  green: commanded heading, white: actual heading',
               profile=[(9.0, (0.0, 0.0, 0.8))], dur=9.0)]
SANS = font_manager.findfont('DejaVu Sans'); SERIF = font_manager.findfont('DejaVu Serif')
STYLE = {'font.family': 'serif', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
         'figure.constrained_layout.use': False}


def font(size, serif=False):
    return ImageFont.truetype(SERIF if serif else SANS, size)


def yaw(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def controller(path, s, d):
    ctrl = eval_p2.controller(str(HERE / path), d)
    if s != 1.0:
        obs = ctrl.pi.obs
        ctrl.pi.obs = lambda d_, a, cmd: obs(d_, a, np.asarray(cmd, float) * s)
    return ctrl


def rollout(path, s, profile, dur, frame_cb=None):
    """Module 16's rollout loop (as go2-estimator-policy video/make_video.drive). Integrates the commanded motion from the
    start pose: ghost position (x, y) and heading. Calls frame_cb(d, ghost) at FPS of sim time. Returns per-frame records."""
    m, d = sim.load(); Lr.set_friction(m, Lr.FOOT_MU)
    ctrl = controller(path, s, d); Lr.reset(m, d)
    cmd_fn = Lr.rate_limited(profile); lo, hi = m.actuator_ctrlrange.T; act = sim.index(m).act
    dec = round(Lr.CTRL_DT / m.opt.timestep)
    g = dict(x=d.qpos[0], y=d.qpos[1], th=yaw(d.qpos[3:7])); th_prev = g['th']; th_unw = g['th']
    rec, n = [], 0
    for _ in range(round(dur / Lr.CTRL_DT)):
        cmd = np.asarray(cmd_fn(d.time), float)
        o = np.zeros(42); o[34:37] = cmd
        d.ctrl[act] = np.clip(ctrl(o), lo[act], hi[act])
        for _ in range(dec):
            mujoco.mj_step(m, d)
        c, sn = np.cos(g['th']), np.sin(g['th'])                 # commanded body-frame velocity, applied to the ghost
        g['x'] += (c * cmd[0] - sn * cmd[1]) * Lr.CTRL_DT; g['y'] += (sn * cmd[0] + c * cmd[1]) * Lr.CTRL_DT
        g['th'] += cmd[2] * Lr.CTRL_DT
        th = yaw(d.qpos[3:7]); th_unw += (th - th_prev + np.pi) % (2 * np.pi) - np.pi; th_prev = th
        while n / FPS <= d.time + 1e-9 and n < round(dur * FPS):
            u = np.array([np.cos(g['th']), np.sin(g['th'])])
            along = float(u @ (np.array([g['x'], g['y']]) - d.qpos[:2]))           # > 0: robot behind its ghost
            R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            rec.append(dict(t=d.time, cmd=cmd.tolist(), lag=along, yaw_lag=float(g['th'] - th_unw),
                            v=(R.T @ d.qvel[:2]).tolist(), wz=float(d.qvel[5]), fallen=bool(Lr.fallen(d))))
            if frame_cb:
                frame_cb(d, dict(g))
            n += 1
    return rec, d.qpos.copy()


class Panel:
    def __init__(self, m):
        self.r = mujoco.Renderer(m, PH, PW); self.cam = mujoco.MjvCamera(); self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.opt = mujoco.MjvOption()

    def render(self, d, g, scene):
        if scene == 'walk':        # camera rides with the ghost: a robot on command stays centred
            az = 112.0 + 40.0 * min(d.time / 16.0, 1.0)                 # slow orbit around the ghost
            self.cam.lookat[:] = (g['x'], g['y'], 0.26); self.cam.distance, self.cam.azimuth, self.cam.elevation = 2.4, az, -15.0
        else:                      # turn: fixed camera above the start point, looking down at an angle
            self.cam.lookat[:] = (d.qpos[0], d.qpos[1], 0.2); self.cam.distance, self.cam.azimuth, self.cam.elevation = 1.6, 90.0, -55.0
        self.r.update_scene(d, camera=self.cam, scene_option=self.opt); scn = self.r.scene
        def add(typ, size, pos, rgba, mat=np.eye(3)):
            if scn.ngeom < scn.maxgeom:
                mujoco.mjv_initGeom(scn.geoms[scn.ngeom], typ, np.asarray(size, float), np.asarray(pos, float),
                                    np.asarray(mat, float).ravel(), np.asarray(rgba, np.float32)); scn.ngeom += 1
        if scene == 'walk':        # ghost: translucent green disc and post at the commanded position
            add(mujoco.mjtGeom.mjGEOM_CYLINDER, (0.07, 0.002, 0), (g['x'], g['y'], 0.003), (0.1, 0.75, 0.3, 0.55))
            add(mujoco.mjtGeom.mjGEOM_CAPSULE, (0.006, 0.17, 0), (g['x'], g['y'], 0.17), (0.1, 0.75, 0.3, 0.6))
        else:                      # commanded heading (green) and actual heading (white) as arrows on the floor
            for th, rgba in ((g['th'], (0.1, 0.75, 0.3, 0.8)), (yaw(d.qpos[3:7]), (1, 1, 1, 0.85))):
                c, s = np.cos(th), np.sin(th)
                mat = np.array([[0, -s, c], [0, c, s], [-1, 0, 0]])     # capsule z axis along the heading
                add(mujoco.mjtGeom.mjGEOM_CAPSULE, (0.008, 0.22, 0), (d.qpos[0] + 0.22 * c, d.qpos[1] + 0.22 * s, 0.01), rgba, mat)
        return self.r.render()


def label(img, name, s, col, rec, scene):
    im = Image.fromarray(img); dr = ImageDraw.Draw(im); f, fb = font(17), font(19)
    dr.rectangle((0, 0, PW, 6), fill=col)
    dr.text((10, 12), name, font=fb, fill=(255, 255, 255), stroke_width=3, stroke_fill=(0, 0, 0))
    k = max(1, int(2.0 * FPS)); win = rec[-k:]
    if scene == 'walk':
        v = np.mean([r['v'][0] for r in win]); txt = [f'command 0.50 m/s', f'2 s mean {v:.3f} m/s', f'behind command {100 * rec[-1]["lag"]:.1f} cm']
    else:
        w = np.mean([r['wz'] for r in win]); txt = ['command 0.80 rad/s', f'2 s mean {w:.3f} rad/s', f'heading lag {np.degrees(rec[-1]["yaw_lag"]):.1f} deg']
    for i, t in enumerate(txt):
        dr.text((10, PH - 78 + 24 * i), t, font=f, fill=(255, 255, 255), stroke_width=3, stroke_fill=(0, 0, 0))
    if rec[-1]['fallen']:
        dr.text((PW - 80, 12), 'fallen', font=fb, fill=(255, 90, 90), stroke_width=3, stroke_fill=(0, 0, 0))
    return np.asarray(im)


def plot(recs, scene, upto, dur):
    plt.rcParams.update(STYLE)      # module 16's figstyle import switches on constrained layout
    fig, ax = plt.subplots(figsize=(W / 100, PLOT / 100), dpi=100)
    for (name, _, _, col), rec in zip(POLICIES, recs):
        t = np.array([r['t'] for r in rec]); y = np.array([100 * r['lag'] if scene == 'walk' else np.degrees(r['yaw_lag']) for r in rec])
        c = np.array(col) / 255
        ax.plot(t, y, color=c, lw=1, alpha=0.25); ax.plot(t[:upto + 1], y[:upto + 1], color=c, lw=2, label=name)
        ax.plot(t[upto], y[upto], 'o', color=c, ms=5)
    ax.axhline(0, color='#999999', lw=0.8); ax.set_xlim(0, dur)
    ax.set_ylabel('behind command (cm)' if scene == 'walk' else 'heading lag (deg)'); ax.set_xlabel('time (s)')
    ax.legend(frameon=False, loc='upper left', fontsize=9)
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.24, top=0.95)
    fig.canvas.draw(); img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy(); plt.close(fig)
    return img


def card(lines, bg=(250, 250, 248)):
    im = Image.new('RGB', (W, H), bg); dr = ImageDraw.Draw(im)
    y = H / 2 - sum(ft.size + gap for _, ft, gap, _ in lines) / 2
    for s, ft, gap, c in lines:
        dr.text(((W - dr.textlength(s, font=ft)) / 2, y), s, font=ft, fill=c); y += ft.size + gap
    return np.asarray(im)


def header(title):
    im = Image.new('RGB', (W, HEAD), (250, 250, 248)); dr = ImageDraw.Draw(im); f = font(22, True)
    dr.text(((W - dr.textlength(title, font=f)) / 2, 9), title, font=f, fill=(20, 20, 20))
    return np.asarray(im)


def main(out, figure=None, phase_b=None):
    m, _ = sim.load(); panel = Panel(m)
    proc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS),
                             '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                             str(out)], stdin=subprocess.PIPE)
    n = 0

    def put(img, k=1):
        nonlocal n
        for _ in range(k):
            proc.stdin.write(np.ascontiguousarray(img, np.uint8).tobytes()); n += 1
    dark, grey = (20, 20, 20), (100, 100, 100)
    put(card([('Where the off-policy learner stops short', font(36, True), 26, dark),
              ('Unitree Go2 in MuJoCo · same reward, same environment · seed 0 of each method', font(21, True), 14, grey),
              ('PPO   |   FastTD3 (F2)   |   the same F2 policy shown its command scaled by 1.03', font(21, True), 14, grey),
              ('Real rollouts on the evaluation harness, real time. Green marks the commanded motion.', font(19, True), 0, grey)]),
        round(4.5 * FPS))
    meta = {}
    for sc in SCENES:
        frames = [[] for _ in POLICIES]; recs = []
        for i, (name, path, s, col) in enumerate(POLICIES):
            rec, _ = rollout(path, s, sc['profile'], sc['dur'], lambda d, g, i=i: frames[i].append(panel.render(d, g, sc['key'])))
            recs.append(rec)
        hd = header(sc['title']); sep = np.full((PH, GAP, 3), 250, np.uint8)
        for j in range(len(recs[0])):
            row = [label(frames[i][j], p[0], p[2], p[3], recs[i][:j + 1], sc['key']) for i, p in enumerate(POLICIES)]
            put(np.vstack([hd, np.hstack([row[0], sep, row[1], sep, row[2]]), plot(recs, sc['key'], j, sc['dur'])]))
        k = int(2 * FPS)
        meta[sc['key']] = {p[0]: dict(final_lag_m=r[-1]['lag'], final_yaw_lag_deg=float(np.degrees(r[-1]['yaw_lag'])),
                                      mean_vx_last2s=float(np.mean([x['v'][0] for x in r[-k:]])),
                                      mean_wz_last2s=float(np.mean([x['wz'] for x in r[-k:]])), fell=any(x['fallen'] for x in r))
                           for p, r in zip(POLICIES, recs)}
        put(np.vstack([hd, np.hstack([row[0], sep, row[1], sep, row[2]]), plot(recs, sc['key'], j, sc['dur'])]), round(1.0 * FPS))
    if figure:                     # the reward probe behind the scale 1.03 (go2-offpolicy step 2), as a still
        im = Image.open(figure).convert('RGB'); im.thumbnail((W - 80, H - 170))
        base = Image.new('RGB', (W, H), (255, 255, 255)); base.paste(im, ((W - im.width) // 2, 110)); dr = ImageDraw.Draw(base)
        for y, s, f in ((22, 'Why 1.03: the reward rises toward zero bias, then falls', font(26, True)),
                        (62, 'go2-offpolicy step 2 (left: speed error per command; right: reward change against the command scale)', font(17, True))):
            dr.text(((W - dr.textlength(s, font=f)) / 2, y), s, font=f, fill=dark)
        put(np.asarray(base), round(6 * FPS))
    w, t = meta['walk'], meta['turn']; P, F, S = (p[0] for p in POLICIES)
    put(card([('What the rollouts show', font(30, True), 24, dark),
              (f"Walking 16 s at 0.5 m/s: PPO ends {100 * -w[P]['final_lag_m']:.0f} cm ahead of the command, F2 {100 * w[F]['final_lag_m']:.0f} cm behind, "
               f"F2 shown x1.03 {100 * w[S]['final_lag_m']:.0f} cm behind.", font(20, True), 12, grey),
              (f"Turning 9 s at 0.8 rad/s: heading lag PPO {t[P]['final_yaw_lag_deg']:.0f} deg, F2 {t[F]['final_yaw_lag_deg']:.0f} deg, "
               f"F2 shown x1.03 {t[S]['final_yaw_lag_deg']:.0f} deg.", font(20, True), 12, grey),
              ('A 3 % higher command removes F2\'s walking lag and part of its turning lag: the reward prefers tracking,', font(20, True), 8, grey),
              ('and the off-policy learner stops short of it. Code and data: github.com/Armanasq/go2-offpolicy', font(20, True), 0, grey)]),
        round(7 * FPS))
    if phase_b:                    # go2-offpolicy step 4 phase B verdicts, read from results/step4b.json
        B = json.loads(pathlib.Path(phase_b).read_text()); names = {'d': 'actor weight decay 0', 'e': 'float32 instead of bf16',
                                                                   "a'": 'clipped exploration (new seeds)'}
        lines = [('Why does it stop short? One factor at a time, 2 seeds each', font(28, True), 22, dark),
                 (f"F2 plateau speed error {np.mean(B['F2_b']):+.4f} m/s (3 seeds); smallest detectable change {B['mde']:.4f}", font(19, True), 18, grey)]
        for k, v in B['arms'].items():
            lines.append((f"{names[k]}: {v['mean_b']:+.4f} m/s, change {v['diff_toward_zero']:+.4f} ± {v['se']:.4f}  →  {v['verdict']}", font(20, True), 12, grey))
        cl = B['arms']["a'"]['diff_toward_zero'] / abs(np.mean(B['F2_b']))
        lines.append((f"Clipping the exploration noise explains about {cl:.0%} of the under-speed; the rest is not explained by any factor tested.",
                      font(19, True), 0, dark))
        put(card(lines), round(8 * FPS))
    proc.stdin.close(); assert proc.wait() == 0
    panel.r.close()                # before interpreter exit, or EGL frees the context after its display is gone
    meta.update(fps=FPS, frames=n, seconds=n / FPS, policies=[p[:3] for p in POLICIES], scenes=SCENES)
    pathlib.Path(out).with_suffix('.json').write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == '__main__':
    fig = next((a.split('=', 1)[1] for a in sys.argv if a.startswith('--figure=')), None)
    pb = next((a.split('=', 1)[1] for a in sys.argv if a.startswith('--phase-b=')), None)
    main(sys.argv[1], fig, pb)
