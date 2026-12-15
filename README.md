# go2-offpolicy

A timed comparison of an off-policy learner (FastTD3, re-implemented in JAX) against brax PPO on the Unitree Go2 joystick task of go2-rl-locomotion, on one laptop GPU (RTX 4090 Laptop, 16 GiB). The question, the target, the minimum detectable effect, the budget and the kill conditions were fixed in `PREREG.md` before any code ran. The study is finished. The answer is no: on this GPU neither FastTD3 configuration reached the tracking target faster than PPO.

The deciding measurement is training wall-clock until a policy tracks module 16's 10 fixed commands with P2 ≤ 0.015 m/s and no falls at two consecutive checkpoints. P2 comes from go2-nav-sim's CPU MuJoCo harness, the same code that scored PPO run C on server A.

The full write-up, with the errors, the smoke test, the solver-warning finding and the limits, is `REPORT.md`.

## Status

Both registered arms are finished, and both are not faster than PPO under the registered rule. Numbers from `results/summary.json`:

| Run | Time to target (training s) | Env steps at cap | P2 at 900 s (m/s) | Median P2, 600-900 s | Best checkpoint P2 | Falls |
|---|---|---|---|---|---|---|
| F1 seeds 0, 1 (FastTD3 Go1 settings) | not reached in 900 s | 7.2 M | 0.0165, 0.0162 | 0.0233, 0.0190 | 0.0132, 0.0152 | 0 |
| F2 seeds 0, 1, 2 (2 updates per step) | not reached, 596, not reached | 22.3 M | 0.0146, 0.0186, 0.0188 | 0.0171, 0.0171, 0.0187 | 0.0136, 0.0083, 0.0140 | 0 |
| PPO seeds 0, 1, 2 (run C's recipe) | 238, 300, 274 | 34-44 M at the target | 0.0083, 0.0095, 0.0087 (median from 600 s) | | 0.0063, 0.0055, 0.0053 | 0 |

F1 met kill condition K1, so its seed 2 was not run. Both off-policy arms bring P2 to about 0.02 m/s within 330-375 s and then plateau at 0.017-0.023 m/s, about twice PPO's plateau of 0.008-0.0095 m/s. On the deterministic in-loop reward, PPO reaches 45 after 238-260 s, F2 after 347-390 s and F1 after 437-469 s. F2 ends marginally above PPO (53.1-53.4 against 52.5-52.7) while still tracking the fixed commands about twice as coarsely. `runs/F1_note.md` has the F1 verdict.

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
./run_queue.sh "f1 0 900" "f1 1 900" "f1 2 900"
python eval_p2.py runs/F1_s0 runs/F1_s1 runs/F1_s2 && python3 analyse.py
```

## Citation

See `CITATION.cff`. Related repositories: [go2-rl-locomotion](https://github.com/Armanasq/go2-rl-locomotion) (PPO run C and the environment), [go2-nav-sim](https://github.com/Armanasq/go2-nav-sim) (CPU evaluation harness). FastTD3: Seo et al., "FastTD3: Simple, fast, and capable reinforcement learning for humanoid control", arXiv:2505.22642, 2025.

## License

MIT, see `LICENSE`.
