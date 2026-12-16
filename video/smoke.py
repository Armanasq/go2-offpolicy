"""Smoke test of the off-policy video (criteria written before running):
V1 the video's rollout loop ends in the same state as module 16's own rollout (F2_s0, 0.5 m/s for 4 s): final qpos to 1e-12
V2 known answer from step 1 D1: in the walk scene, the lag grows over 6-16 s at F2_s0's published shortfall at 0.5 m/s
   (0.0138 m/s) and P_s0's (−0.0156 m/s, it overshoots) within ±0.006 m/s; in the turn scene F2_s0's heading lag grows at its
   published 0.0828 rad/s within ±0.03
V3 the video is 1280x720, 30 fps, (4.5 + 16 + 1 + 9 + 1 + 7) s = 38.5 s = 1155 frames without --figure or --phase-b (ffprobe)
usage: GO2_NAV_SIM=... MUJOCO_GL=egl python video/smoke.py"""
import json, pathlib, subprocess, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import make_video as V  # noqa: E402

ok = True
prof = [(4.0, (0.5, 0.0, 0.0))]
_, q = V.rollout(V.POLICIES[1][1], 1.0, prof, 4.0)
m, d = V.sim.load(); V.Lr.set_friction(m, V.Lr.FOOT_MU)
V.Lr.rollout(m, d, V.controller(V.POLICIES[1][1], 1.0, d), V.Lr.rate_limited(prof), 4.0)
dq = float(np.abs(q - d.qpos).max()); c1 = dq < 1e-12; ok &= c1
print(f'V1 final qpos difference {dq:.2e}: {"PASS" if c1 else "FAIL"}')


def rate(path, s, sc, key):
    rec, _ = V.rollout(path, s, sc['profile'], sc['dur'])
    t = np.array([r['t'] for r in rec]); y = np.array([r[key] for r in rec]); w = t >= 6.0
    return float(np.polyfit(t[w], y[w], 1)[0])


walk, turn = V.SCENES
rF = rate(V.POLICIES[1][1], 1.0, walk, 'lag'); rP = rate(V.POLICIES[0][1], 1.0, walk, 'lag'); rT = rate(V.POLICIES[1][1], 1.0, turn, 'yaw_lag')
c2 = abs(rF - 0.0138) <= 0.006 and abs(rP - (-0.0156)) <= 0.006 and abs(rT - 0.0828) <= 0.03; ok &= c2
print(f'V2 lag rates: F2_s0 {rF:+.4f} m/s (published 0.0138), P_s0 {rP:+.4f} (published -0.0156), F2_s0 turn {rT:+.4f} rad/s '
      f'(published 0.0828): {"PASS" if c2 else "FAIL"}')

out = V.HERE / 'smoke' / 'video_smoke.mp4'
subprocess.run([sys.executable, '-W', 'error', str(V.HERE / 'video' / 'make_video.py'), str(out)], check=True, capture_output=True)
pr = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames', '-show_entries',
                                'stream=width,height,r_frame_rate,nb_read_frames', '-of', 'json', str(out)],
                               capture_output=True, text=True, check=True).stdout)['streams'][0]
c3 = (pr['width'], pr['height'], pr['r_frame_rate'], int(pr['nb_read_frames'])) == (1280, 720, "30/1", 1155); ok &= c3
print(f'V3 {pr}: {"PASS" if c3 else "FAIL"}')
print('SMOKE', 'PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
