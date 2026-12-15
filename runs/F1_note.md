# F1 finished (K1), 2026-12-15 23:34 local

Target: P2 ≤ 0.015 m/s with 0 falls at two consecutive checkpoints. Cap 900 s of training wall-clock per seed.

| Run | T to target | Cap hit | Env steps at cap | P2 at last checkpoint | Best single-checkpoint P2 | Falls |
|---|---|---|---|---|---|---|
| F1_s0 | not reached | yes | 7.23 M | 0.0165 | 0.0132 | 0 at every checkpoint |
| F1_s1 | not reached | yes | 7.2 M | 0.0162 | 0.0152 | 0 at every checkpoint |
| PPO P_s0, P_s1, P_s2 | 238, 300, 274 s | no | 34-44 M at T | 0.0138, 0.0119, 0.0113 at 655 s | 0.0063, 0.0055, 0.0053 | 0 |

K1 is met, so F1 seed 2 was not run. Verdict under the registered rule: F1 is not faster than PPO.

F1's P2 drops to about 0.017-0.02 within 330-400 s, about 1.5 times PPO's T, and then stays between 0.015 and 0.031 until the cap. It learns quickly at first but stalls short of the target. Its deterministic in-loop evaluation reward at the cap (51.0, 51.7) is higher than brax's stochastic number for PPO (44-45). These were scored differently, so the deterministic re-evaluation of the PPO checkpoints (`ppo_det_eval.py`) is needed before comparing them.
