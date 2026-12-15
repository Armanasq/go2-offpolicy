# Off-policy RL against PPO on the Go2 joystick task (2026-12-15/16)

Laptop RTX 4090 Laptop GPU only. The registered plan is `PREREG.md` (sha256 in `PREREG.sha256`, step 0 plus amendments 1-3, each written before the results it affects). My own errors come first, then the smoke test, then the results.

The answer to the registered question is no. On this GPU neither FastTD3 configuration reached the tracking target faster than PPO. F1 (FastTD3's Go1 settings) never reached it within 900 s. F2 (2 updates per step) reached it in one of three seeds, at 596 s against PPO's 238-300 s.

## Self-reported errors
1. The first two commits had a `.gitignore` naming local tool configuration files, which should not be published. I rewrote those commits and force-pushed while the repository was private and minutes old. The exclusions now live in `.git/info/exclude`
2. The smoke run S7 used a 512-step buffer, so the full 5120-step buffer was never tested. The first F1 launch ran out of GPU memory 40 s in. `tests/diag_oom.py` found two causes. The start-up `jnp.copy` of the whole training state briefly held the 5.7 GB buffer twice (XLA peak 10.8 GB under a 12 GiB limit). The compiled step also needs temporary memory that grows at 0.21 × buffer size, about one extra observation array, which was the 960 MiB allocation that failed. The fix copies only the leaves that alias. A full-size smoke run then peaked at 6.66 GB of XLA memory, 9.5 GiB on the device. The failed run is in `runs/failed/` and none of its output was used
3. `analyse.py` crashed when formatting a run that missed the target. I fixed it before it decided anything and added an assert check of `time_to`
4. I did not notice MuJoCo Warp's "solver iterations limit reached" and "linesearch iterations limit reached" in the F1 and F2 logs, because my log filter looked only for WARN and Error. They were pointed out to me after the runs and are investigated below
5. Step 0's "does not learn at all" line (eval reward 10) came from brax's stochastic evaluation. A deterministic untrained actor scores 18.3. Step 0 also timed from process start, while go2-rl's PPO starts its clock after building the environments. Amendments 2 and 1 corrected both before any timed run

## Smoke test (`smoke.sh`)

| Check | Criterion | Measured | Result |
|---|---|---|---|
| S1, known answer from server A | PPO C P2 = 0.011955 ± 0.0006, 0 falls | 0.0119552258586, 0 falls | PASS |
| S2, known answer by hand | untrained actor P2 = 0.280 ± 0.01, 0 falls | 0.28056, 0 falls | PASS |
| S3, known answer from brax's evaluator | C's stochastic eval reward 45.6 ± 1.5 | 45.56 | PASS |
| S4, export consistency | numpy = JAX actor to 1e-5 | 2.6e-6 | PASS |
| S5, hand-computed C51 projection | 0.75 / 0.25 and 0.6 / 0.4 splits | max error 6.1e-6 | PASS |
| S6, byte accounting | N × L × 1086 B | 556032 = 16 × 32 × 1086 | PASS |
| S7, tiny end-to-end F1 run | finite, scored, peak ≤ 4.6 GiB | 5 checkpoints, 2.8 GiB | PASS |
| S7b, full buffer (added after error 2) | fits in 16 GiB | XLA 6.66 GB, device 9.5 GiB | PASS |

Smoke-run warnings: a jaxopt deprecation notice from brax's import, and an XLA note that a fusion pass skipped the Warp FFI call. Both appear in every go2-rl PPO log too and concern performance or packaging only. An unclosed-file ResourceWarning in `td3.py` was my bug and is fixed.

## Answerability, forecast against measurement
- Memory. The estimate was 8.5 GiB; the device peak measured 9.5-9.8 GiB, about 170 MiB of which is the desktop. FastTD3's default 10240-step buffer (10.6 GiB) would not have fitted
- Compute. The forecast was 7 iterations/s for F1 and about 28k env steps/s for F2. Measured: 7.9 iterations/s (8.0k env steps/s) and 24.7k env steps/s. PPO trains at 165-167k env steps/s
- To beat PPO, F1 needed the target within about 2.3 M env steps and F2 within about 9 M. F1's P2 first fell below 0.02 at 2.5-3 M steps but never stayed under 0.015. F2's one success came at 14.4 M
- The MDE is about 2.1× in T. F2's one success is 2.2× PPO's median, but two of its three seeds never reached the target, so the rule's "not faster" applies without the MDE

## PPO baseline on the laptop GPU (go2-rl `train.py` unchanged, run C's recipe, 8192 envs)

| Seed | T to P2 ≤ 0.015 (s) | Env steps at T | T to P2 ≤ 0.012 (s) | Median P2 from 600 s | Falls |
|---|---|---|---|---|---|
| 0 | 238.3 | 34.4 M | 252.0 | 0.0083 | 0 |
| 1 | 299.7 | 43.6 M | 299.7 | 0.0095 | 0 |
| 2 | 274.0 | 39.0 M | 288.0 | 0.0087 | 0 |

Median T is 274 s, so the cap is 900 s (amendment 3). The laptop runs these about 2.2× faster than server A's GPU (590-681 s there).

## Results (registered decision rule)

| Run | T to target | Env steps at cap | P2 at 900 s | Median P2, 600-900 s | Checkpoints ≤ 0.015 in 600-900 s | Best checkpoint | Falls |
|---|---|---|---|---|---|---|---|
| F1 seed 0 | not reached | 7.23 M | 0.0165 | 0.0233 | 0 % | 0.0132 | 0 |
| F1 seed 1 | not reached | 7.2 M | 0.0162 | 0.0190 | 0 % | 0.0152 | 0 |
| F2 seed 0 | not reached | 22.3 M | 0.0146 | 0.0171 | 10 % | 0.0136 | 0 |
| F2 seed 1 | 595.6 s (14.4 M) | 22.3 M | 0.0186 | 0.0171 | 35 % | 0.0083 | 0 |
| F2 seed 2 | not reached | 22.3 M | 0.0188 | 0.0187 | 10 % | 0.0140 | 0 |

- F1: K1 was met, so seed 2 was not run. Verdict: not faster
- F2: seed 1 reached the target, so seed 2 ran. Verdict: not faster, because two of three seeds missed. The mean log ratio cannot be formed because two seeds are censored
- No checkpoint of any run fell

The methods differ less in early learning speed than in where they settle. Every off-policy run brings P2 to about 0.02 m/s within 330-375 s (PPO reaches 0.02 at 225-246 s) and then plateaus at 0.017-0.023 m/s. PPO plateaus at 0.008-0.0095. F2 ran 22 M env steps without settling below 0.015.

Secondary, the deterministic in-loop reward from the same evaluation function for both methods (`ppo_det_eval.py`). PPO reaches 45 after 238-260 s, F2 after 347-390 s and F1 after 437-469 s. At 274 s PPO scores 47.6-48.8, F2 33.5-39.3 and F1 33.8-34.4. At the cap F2 ends marginally above PPO's maximum (53.1-53.4 against 52.5-52.7) while tracking the fixed commands about twice as coarsely, so a higher in-loop reward here does not mean better P2.

## Finding: MuJoCo Warp solver-iteration warnings in the off-policy runs only
Warp prints a line for each world and physics step in which the constraint solver used all 100 iterations or the line search all 50. Counts (solver / line search): F1_s0 2/1, F1_s1 3/2, F2_s0 4/2, F2_s1 4/4, F2_s2 8/4. That is about 0.5 per million env steps, against 0 in 310 M PPO env steps. `tests/diag_solver_warn.py` stepped the training environment, 1024 envs, under six action laws:

| Action law | Env steps | Warnings | Max last-substep iterations | Non-finite states |
|---|---|---|---|---|
| U(-1, 1) | 3.1 M | 0 | 14 | 0 |
| N(0, σ ~ U(0.2, 0.8)), unclipped | 18.4 M | 1 | 17 | 0 |
| the same, clipped to ±1 | 18.4 M | 0 | 15 | 0 |
| trained F2 actor + unclipped noise (as in training) | 15.4 M | 3 | 19 | 0 |
| trained F2 actor + noise clipped to ±1 | 15.4 M | 0 | 15 | 0 |
| trained F2 actor, deterministic | 15.4 M | 0 | 15 | 0 |

All four warnings came under unclipped exploration, none in 52 M steps under the other laws (p ≈ 0.02 if the rates were equal). The cause is most likely FastTD3's unclipped exploration, which drives joint targets beyond PPO's tanh range. It cannot plausibly affect the verdict: a few physics substeps in about 10⁸ per run, no non-finite state, and no effect on the CPU evaluation that decides P2.

## Timing notes
- Another session rendered a video (1-2 CPU cores and light EGL work, not a CUDA process) from about 21:58 to 22:17 local. It overlapped PPO seed 1 fully and seed 2 for about 2 min. Median training throughput was 166.0k, 167.1k and 165.1k env steps/s, so no visible effect. The off-policy runs had the laptop to themselves
- P2 scoring ran on the laptop CPU only between timed runs

## What this does not show
- That off-policy RL is slower than PPO for Go2 in general. This tests FastTD3's published Go1 settings (F1) and one cheaper schedule (F2), untuned, against a PPO recipe that runs A to D had tuned for this reward and target. Tuning was excluded by the pre-registration
- Why the off-policy plateau is about 2× higher. Candidates, none tested: the C51 support of ±10 at 0.2 spacing is coarse relative to Q values of 0-1.8; the narrow tracking kernel (σ 0.01) gives a reward gradient the critic may not resolve; the actor is optimised against a critic trained only on noisy, unclipped exploration
- Behaviour on another GPU. FastTD3 was tuned for an A100 80 GB, and the ratio may change on faster hardware
- Small differences. With 3 PPO seeds and 2-3 off-policy seeds, only differences of about 2× in T are resolvable

## GPU time
About 3.6 GPU-h on the laptop GPU (PPO 0.83, F1 0.75 including the out-of-memory launch, F2 1.1, smoke, diagnostics and the deterministic PPO evaluation about 0.9), within the 6 GPU-h budget. No time was used on server A or server B. The EKF arm was not registered, because step 0 allowed it only if F1 or F2 was faster than PPO.
