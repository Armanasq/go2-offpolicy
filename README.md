# go2-offpolicy

A timed comparison of an off-policy learner (FastTD3, re-implemented in JAX) against brax PPO on the Unitree Go2 joystick task of go2-rl-locomotion, on one laptop GPU (RTX 4090 Laptop, 16 GiB). The question, the target, the minimum detectable effect, the budget and the kill conditions were fixed in `PREREG.md` before any code ran. Results and errors are in `REPORT.md`.

The deciding measurement is training wall-clock until a policy tracks module 16's 10 fixed commands with P2 ≤ 0.015 m/s and no falls at two consecutive checkpoints. P2 comes from go2-nav-sim's CPU MuJoCo harness, the same code that scored PPO run C on server A.

## Files
- `td3.py` is the FastTD3 learner on go2-rl's MJX/Warp environment: replay buffer on the GPU, C51 twin critics, rollout and updates fused into one jitted scan, checkpoints exported in go2-rl's numpy policy layout
- `ppo_baseline.py` runs go2-rl `train.py` unchanged (run C's recipe) and writes here
- `eval_p2.py` scores checkpoints on CPU (P2, falls), `export_ppo.py` converts PPO checkpoints for it
- `ppo_det_eval.py` re-evaluates PPO checkpoints with `td3.py`'s deterministic evaluation, for the secondary reward curves
- `analyse.py` computes time-to-target and applies the registered decision rule
- `smoke.py`, `smoke.sh` are the smoke test (S1-S7 in `PREREG.md`), with outputs in `smoke/`
- `run_queue.sh` runs the timed jobs one at a time and refuses to start if anything else is on the GPU
- `runs/<name>/` holds `config.json`, `progress.jsonl` and `p2.json` per run. Checkpoints are not committed

## Dependencies
Nothing is vendored. The scripts expect two sibling checkouts, overridable with environment variables:
- `GO2_RL`, a copy of go2-rl-locomotion's `go2_env.py`, `train.py`, `policy_np.py`, `evaluate.py` and `runs/C/` (default `../go2-estimator-policy/third_party/go2-rl`)
- `GO2_NAV_SIM`, go2-nav-sim at commit 83fcb85 (default `../go2-nav-sim`)

GPU scripts run in go2-rl's JAX environment (JAX 0.12.1, brax 0.14.2, flax 0.12, optax 0.2.9, MuJoCo Warp 1.20); `eval_p2.py` runs in go2-nav-sim's CPU environment (MuJoCo 3.3).

```
./smoke.sh
./run_queue.sh "ppo 0" "ppo 1" "ppo 2"
python export_ppo.py P_s0 P_s1 P_s2 && python eval_p2.py runs/P_s0/np runs/P_s1/np runs/P_s2/np
./run_queue.sh "f1 0 990" "f1 1 990" "f1 2 990"
python eval_p2.py runs/F1_s0 runs/F1_s1 runs/F1_s2 && python3 analyse.py
```
