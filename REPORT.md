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
- Why the off-policy plateau is about 2× higher. Candidates at the time, tested one at a time in step 1 below: the C51 support of ±10 at 0.2 spacing is coarse relative to Q values of 0-1.8; the narrow tracking kernel (σ 0.01) gives a reward gradient the critic may not resolve; the actor is optimised against a critic trained only on noisy, unclipped exploration
- Behaviour on another GPU. FastTD3 was tuned for an A100 80 GB, and the ratio may change on faster hardware
- Small differences. With 3 PPO seeds and 2-3 off-policy seeds, only differences of about 2× in T are resolvable

## GPU time
About 3.6 GPU-h on the laptop GPU (PPO 0.83, F1 0.75 including the out-of-memory launch, F2 1.1, smoke, diagnostics and the deterministic PPO evaluation about 0.9), within the 6 GPU-h budget. No time was used on server A or server B. The EKF arm was not registered, because step 0 allowed it only if F1 or F2 was faster than PPO.

## Step 1: why the off-policy plateau is twice PPO's (2026-12-16)

Registered as step 1 of `PREREG.md` (commit ec792da) before any step 1 run. The outcome is a run's plateau P2, the median P2 over its checkpoints between 15 M and 22.3 M env steps. F2's three seeds give 0.01699, 0.01815 and 0.01859 (mean 0.01791, SD 0.00083), PPO 0.0088, so the gap is 0.0091. A two-seed arm against the three F2 seeds has SE 0.00076 and an MDE of 0.0032. A factor explains part of the plateau if it lowers the plateau by more than 2 SE and by at least 0.0032; it makes it worse if it raises it by the same margins.

### Errors in this step
1. The scoring loop fetched server B's control run with `rsync` without `-a`. That copied the log but no checkpoints, `eval_p2.py` wrote an empty result for the empty directory, and the analysis skipped the run without a message. I noticed before reading the control's number, fixed the fetch, made `eval_p2.py` refuse a run with no checkpoints, and scored it again. `runs/step1_notes.txt` keeps the wrong line and its correction
2. A step 1 commit pushed two run logs with absolute local paths, one of them showing server B's user name. Later commits replaced the paths with relative ones. On 2026-12-16 the history was rewritten so that no commit holds these paths. The five commits from the first leaking one onward have new hashes (e781ce5, 5229615, bb22f7b, aa0fbb2, 127d8fd), and the files at the tip did not change. Earlier commits, including ec792da, keep their hashes
3. The edit that stripped those paths rewrote `runs/S1a_s1.log` while that run was still writing it, so its later output went to the deleted file. I copied the deleted file from the running process and rebuilt the log. Checkpoints and `progress.jsonl` were not affected. The solver-warning count was recounted on the rebuilt log (0)

### Smoke test (`smoke_step1.py`)

| Check | Criterion | Measured | Result |
|---|---|---|---|
| T1, known answer from server A | PPO C P2 = 0.011955 ± 0.0006, 0 falls | 0.0119552258586, 0 falls | PASS |
| T2, D1 reproduces P2 | C's P2 to 1e-12 | difference 0.0 | PASS |
| T3, clipped exploration | every stored action in [−1, 1]; some outside without clipping | max 1.0; base max 3.08, 7.0 % outside | PASS |
| T4, support ±2.5 with 101 atoms | spacing 0.05 to 1e-6; hand case r = 0.125 gives 0.5 / 0.5 on 0.10 and 0.15 | spacing error 2.9e-7, projection error 0 | PASS |
| T5, kernel σ 0.05 | fine term at a 0.1 m/s error = exp(−0.2) = 0.81873 | 0.81873 | PASS |
| T6, server B | run completes, scores on the laptop, untrained P2 0.280 ± 0.01 | 400 iterations, checkpoints 0.2805-0.2807, 0 falls | PASS |

The smoke warnings were the jaxopt and XLA notes of step 0, plus a ResourceWarning from an unclosed `np.load` in `eval_p2.py`, my bug, now fixed.

### D1: what the excess error is (written before any D2 result was read)
`d1_decompose.py` splits each policy's P2 by command into the error along the commanded velocity (signed), across it, in yaw rate, and the within-window SD and drift. It reproduces P2 exactly for all 8 final policies and for C. At the final checkpoints PPO's mean along-command error is +0.0010 m/s, F1's −0.0140 and F2's −0.0147. Over all plateau checkpoints (exploratory, 59 for F2 and 14 for PPO), F2 walks 0.01-0.03 m/s slower than commanded on every moving command, in 98 % of checkpoint-command pairs, and turns in place about 0.08 rad/s short of 0.8 rad/s. PPO's along-command error has no consistent sign (negative in 55 %). Within-window SD (0.008 against 0.009) and drift are the same size in both. The off-policy policies stand still better than PPO (0.001 against 0.008). The excess is a steady under-speed bias, not jitter. Tables are in `results/d1_summary.txt`.

### D2: one factor at a time, F2 settings, 21744 iterations (22.3 M env steps)

| Arm | Seed 0 | Seed 1 | Mean | Difference from F2 ± SE | Verdict | Solver warnings per run |
|---|---|---|---|---|---|---|
| F2, step 0 (3 seeds) | 0.01699 | 0.01815 | 0.01791 | | | 6, 8, 12 |
| Control, F2 seed 0 again on server B | 0.01761 | | | +0.00062 against F2 seed 0 | within the MDE, no kill | 8 |
| (a) exploration clipped to ±1 | 0.01616 | 0.01397 | 0.01506 | −0.00285 ± 0.00102 | no detectable effect | 0, 0 |
| (b) C51 support ±2.5, 101 atoms | 0.01703 | 0.01850 | 0.01776 | −0.00015 ± 0.00083 | no detectable effect | 11, 8 |
| (c) tracking_sigma_fine 0.05 | 0.02118 | 0.01937 | 0.02028 | +0.00237 ± 0.00091 | no detectable effect | 10, 7 |

F2's third seed is 0.01859. Every run has 20 plateau checkpoints and none fell. Runs (a) and (b) ran on the laptop GPU, (c) and the control on server B GPU 0. The control reproduces F2 seed 0 within 0.0006 on the other GPU, so the kill condition was not met and the ablations stand.

Under the registered rule none of the three factors explains part of the plateau, and none makes it worse. Clipping comes closest: both seeds' plateaus are lower, the difference is 2.8 SE, but at 0.0029 it is below the MDE, and even at face value it would close about a third of the 0.0091 gap. The wider kernel raised both seeds by 0.0024 (2.6 SE), also below the MDE. The coarse C51 support makes no difference. A two-seed arm here cannot resolve effects of about 0.003; with the same SD it would take about 5 seeds in the factor arm against the 3 F2 seeds to resolve 0.0029.

The solver-warning counts test step 0's diagnosis on runs it did not see. Both clipped runs have 0 warnings and all five unclipped full-length step 1 runs have 7-11, so the warnings come from unclipped exploration.

### What step 1 does not show
- Whether clipping lowers the plateau by about 0.003. The data are consistent with it, but the rule was not met
- Factors in combination, or factors not tested here, such as the actor's learning rate, the discount, or the observation normaliser. The under-speed bias found in D1 is still unexplained
- The kernel arm trains on a different reward, so its in-loop reward cannot be compared with the others; P2 is scored the same way for all arms

### GPU time, step 1
About 3.0 GPU-h of the 4 budgeted. The laptop GPU ran the smoke test and the four (a) and (b) runs, about 22 min each, 1.5 h. Server B GPU 0 ran T6, the control and the two (c) runs, about 30 min each, 1.5 h. That GPU was shared with another user's load at 85-100 % utilisation, so it ran about 15 iterations/s against the laptop's 24. No server A GPU was used.

## Step 2: is the under-speed what the reward prefers? (2026-12-16)

Registered as step 2 of `PREREG.md` (commit 3d84494) before any step 2 code ran. Evaluation only: `probe_step2.py` holds each of the 10 fixed P2 commands for 10 s in 32 environments of the training environment, shows the policy the command scaled by s, and sums the reward against the true command over the last 5 s. The comparison across s is paired environment by environment.

### Errors in this step
1. My forecast of the effect was 4-7 times too large. The hand calculation gave about 0.35 reward per 5 s window for removing the bias; the measured gain at the best scale is 0.05-0.095. Closing the speed gap with a scaled command closes only part of the turn gap (F2_s0's turn shortfall goes from 0.065 to 0.047 rad/s at s = 1.02, not to 0), and the cost terms rise with speed. The forecast was used only to set the answerability bar, and the measured SE (0.003-0.006) still resolves the measured effect at 11-25 SE

### Smoke test (`probe_step2.py --smoke`)

| Check | Criterion | Measured | Result |
|---|---|---|---|
| K1, hand value | fine linear tracking term = exp(−\|cmd − v\|²/0.01), velocity rotated into the body frame by hand, to 1e-4 | max difference 1.2e-7 (F2_s0 and P_s0) | PASS |
| K2, independent simulator | moving-command along-command error at s = 1 within ±0.008 of the CPU value; F2_s0 negative | F2_s0 −0.0133 (CPU −0.0167), P_s0 +0.0031 (CPU +0.0089) | PASS |
| K3, accounting | reward = max(0, dt × sum of scaled terms) to 1e-6 | max difference 1.9e-8 | PASS |
| K4, answerability | SE of D_1.04 for F2_s0 ≤ 0.03 | 0.0040 | PASS |

The only warnings were the XLA fusion note of step 0. No solver-limit warnings.

### Result
Reward difference D_s = R_s − R_1 at the scale where it is largest:

| Policy | Best s | D at best s ± SE | Along-command error at s = 1 → best s (m/s) | Turn shortfall at s = 1 (rad/s) |
|---|---|---|---|---|
| F1_s0 | 1.04 | +0.093 ± 0.006 | −0.016 → +0.000 | 0.095 |
| F1_s1 | 1.02 | +0.050 ± 0.004 | −0.014 → −0.005 | 0.072 |
| F2_s0 | 1.02 | +0.073 ± 0.003 | −0.013 → −0.005 | 0.065 |
| F2_s1 | 1.04 | +0.095 ± 0.005 | −0.015 → +0.001 | 0.059 |
| F2_s2 | 1.04 | +0.093 ± 0.005 | −0.014 → +0.002 | 0.075 |
| P_s0 | 1.00 | 0 | +0.003 | 0.002 |
| P_s1 | 1.02 | +0.022 ± 0.003 | −0.010 → −0.002 | 0.002 |
| P_s2 | 1.00 | 0 | −0.002 | 0.017 |

All 5 off-policy policies gain reward, by 11-25 SE, from a command scale that removes most of their speed and turn shortfall, and lose it again once they overshoot (s ≥ 1.08). **Verdict L (5 of 5): the under-speed is not what the reward prefers. The optimiser stops short of the reward's optimum.** Across all 8 policies the reward peaks where the along-command error is near zero: PPO's two unbiased seeds peak at s = 1, and its one slow seed (P_s1, −0.010 m/s) also gains from s = 1.02. Every rollout stayed up (0 falls in 64 × 320 episodes). `results/step2.json` has every scale; `runs/step2_probe.log` the printed table.

The gain is small against the total: 0.3-0.6 % of the 15.4 reward in the window. Descriptive, no rule: on these commands F2 earns more reward than PPO at s = 1 (15.41-15.49 against 15.16-15.37). It earns more fine linear tracking reward per step (+0.088; the per-step kernel rewards a steady velocity, while P2 scores the 2 s mean), more pose reward (+0.049), better foot clearance (+0.036) and less body rocking, and loses on fine yaw tracking (−0.059). So F2's gait is smoother step by step, and its mean speed is biased.

### What step 2 does not show
- Why the optimiser stops short. One reading, not tested: the bias costs 0.3-0.6 % of the reward, a small signal next to the critic's error and the exploration noise. Step 1's finer C51 support made no difference, and its clipping arm (−0.0029, below the MDE) is consistent with an exploration effect but does not show it
- Whether scaling the command by about 1.03 at deployment would bring the off-policy P2 near PPO's. It probably would on these commands, but that is a calibration of one policy, not a fix of the learner, and it was not scored on the CPU harness
- The probe moves each policy along one direction (a scaled command), so it shows that the reward rises toward zero bias; it does not locate the reward's optimum

### GPU time, step 2
Under 10 minutes on the laptop GPU, smoke test included (the smoke run compiled at 03:20 and the full run wrote its results at 03:25, local time). No server GPU was used.

## Step 3: does removing the under-speed remove the plateau gap? (2026-12-16)

Registered as step 3 of `PREREG.md` (commit 286ea0b) before any step 3 code ran. `scale_p2.py` scores each final policy on the CPU harness that defines P2, with the command the policy observes scaled by a fixed s = 1.03 (chosen from step 2's best scales before any scaled CPU result existed). P2 is scored against the true command.

### Errors in this step
None found.

### Smoke test (`scale_p2.py --smoke`)

| Check | Criterion | Measured | Result |
|---|---|---|---|
| Q1, known answer from step 1 | at s = 1 the wrapped controller gives F2_s0's published P2 0.014626163021548805 to 1e-12 | difference 0.0 | PASS |
| Q2, accounting | the command slot of the policy's observation equals 1.03 × module 16's command | 0.103 for 0.1, difference 0.0 | PASS |

No warnings.

### Result

| Policy | P2 at s = 1 | P2 at s = 1.03 | Difference |
|---|---|---|---|
| F1_s0 | 0.01646 | 0.00922 | −0.00724 |
| F1_s1 | 0.01622 | 0.01212 | −0.00410 |
| F2_s0 | 0.01463 | 0.00897 | −0.00566 |
| F2_s1 | 0.01861 | 0.01319 | −0.00542 |
| F2_s2 | 0.01883 | 0.01329 | −0.00554 |
| P_s0 | 0.01382 | 0.02065 | +0.00683 |
| P_s1 | 0.01186 | 0.00885 | −0.00301 |
| P_s2 | 0.01129 | 0.01636 | +0.00507 |

The 5 off-policy policies fall from a mean of 0.0170 to 0.0114, a paired difference of −0.0056 ± 0.0005 (11 SE). The mean at s = 1.03 is below PPO's largest seed (0.0138) and its mean (0.0123). **Verdict under the registered rule: the shortfall is the gap.** The under-speed found in step 1 accounts for all of the off-policy excess at the final checkpoints; what remains matches PPO. PPO's two unbiased seeds get worse when shown a faster command, and its one slow seed (P_s1, −0.010 m/s along the command) improves, as step 2 predicted. All s = 1 values equal step 1's. No falls. `results/step3.json` has the numbers.

### What step 3 does not show
- A fix of the learner. A scaled command recalibrates trained policies after the fact; it does not make the off-policy learner reach the reward's optimum. Why it stops short is still untested
- That 1.03 is right for other commands, other checkpoints or other seeds. It was chosen from step 2 on these 10 commands and applied to the same policies
- Plateau medians. Step 3 scores the final checkpoint of each run, not the 15-22.3 M median used in step 1

### Compute, step 3
CPU only, under 10 minutes on the laptop.

## Step 4: why does the off-policy learner stop short of the reward's optimum? (2026-12-16)

Registered in two phases in `PREREG.md`: phase A (commit 6bb8e12) before any step 4 code ran, phase B (commit 1327829) after phase A's numbers and before any phase B code ran. The outcome is the under-speed itself: b, the mean signed along-command error over the 7 moving commands on the CPU harness, and a run's plateau b, the median over its checkpoints in [15 M, 22.3 M] env steps.

### Errors in this step
1. The phase A registration quotes F2_s0's known answer as −0.016668…; the value in `results/d1.json`, which the criterion names as its source, is −0.0166545. The check was run against the file and passed. The typo stays in the append-only PREREG
2. Correction of my step 1 claim that the solver warnings come from unclipped exploration because both clipped runs had 0. One of the two new clipped runs (S4a_s2) logged 2. Clipping removes most of the warnings, not all
3. Server B's clone of this repository was still on the history from before the 2026-12-16 rewrite. Moving it to the new history (`git reset --hard`) replaced four untracked step 1 run logs there with their committed copies, which differ only in having local paths stripped. The checkpoints there were not touched (59 per run)
4. Not explained: S4d_s0 (actor weight decay 0, seed 0) logged 19 solver warnings, against 7-11 in every other unclipped full-length run

### Smoke tests

| Check | Criterion | Measured | Result |
|---|---|---|---|
| A-K1, known answer from step 1 | phase A's b for F2_s0's final checkpoint = the value from `results/d1.json` to 1e-12 | difference 0.0 | PASS |
| A-K2 | plateau checkpoints are the ones in `results/d1_window.json` | same files (20, 20, 19) | PASS |
| B-K1, hand value | weight_decay_actor 0: one step with zero gradient leaves the actor unchanged; critic and default actor decay to p × (1 − 3e-5) to 1e-7 | unchanged; differences 0.0 | PASS |
| B-K2 | float32: all actor and critic matmuls in float32; a 400-iteration run completes | 8 matmuls in float32 (8 in bf16 by default); run completed, peak 7.05 GB, 0 solver warnings | PASS |
| B-K3 | weight_decay_actor unset: actor and critic share one optimiser, as before | same object | PASS |
| Analysis script | re-scoring S1a_s0 reproduces phase A's plateau b | difference 0.0 | PASS |

The 400-iteration run logs `nan` losses at iteration 0, before any update; F2_s0 and the step 1 control log the same line, and every later metric is finite.

### Phase A (existing checkpoints, CPU)
- A1, a fixed point: F2's slopes of b after 10 M env steps are +0.00013 ± 0.00014, −0.00049 ± 0.00022 and +0.00040 ± 0.00020 per M steps. Longer training at these settings would not close the bias
- A3: F2 plateau b −0.0185, −0.0188, −0.0206 (mean −0.0193, SD 0.0011), MDE 0.0042 for a 2-seed arm, so phase B was answerable
- A2 (descriptive): plateau b for step 1's clipping arm −0.0168 and −0.0120, support −0.0205 and −0.0210, kernel −0.0225 and −0.0217, control −0.0194. This is why phase B re-tested clipping on new seeds

### Phase B result

| Arm | Seeds | Plateau b (m/s) | Turn shortfall (rad/s) | Plateau P2 | Change of b toward zero ± SE | Verdict | Solver warnings |
|---|---|---|---|---|---|---|---|
| F2 | 0, 1, 2 | −0.0185, −0.0188, −0.0206 | 0.084, 0.087, 0.064 | mean 0.0179 | | | 6, 8, 12 |
| (d) actor weight decay 0 | 0, 1 | −0.0171, −0.0167 | 0.070, 0.101 | 0.0168, 0.0167 | +0.0024 ± 0.0008 | no detectable effect | 19, 11 |
| (e) float32 | 0, 1 | −0.0176, −0.0166 | 0.082, 0.083 | 0.0164, 0.0151 | +0.0022 ± 0.0009 | no detectable effect | 7, 9 |
| (a') clipped exploration | 2, 3 | −0.0154, −0.0134 | 0.064, 0.089 | 0.0159, 0.0164 | +0.0049 ± 0.0011 | causes part of the shortfall | 2, 0 |

Clipping the exploration action to the action bounds causes part of the shortfall. On two fresh seeds it moves b toward zero by 0.0049, the same amount as step 1's two seeds (+0.0049), and that replication is what the verdict rests on. It is about a quarter of the bias: the clipped runs still walk 0.014 m/s slow. Actor weight decay and bf16 each move b by about 0.002, at 2.4-2.9 SE but below the 0.0042 the design can detect. Taken at face value, each would account for about a tenth of the bias. No arm moves the turn shortfall beyond the F2 seed spread.

So about three quarters of the under-speed is not explained by any factor tested in steps 1 and 4 (exploration clipping, critic support, tracking kernel, actor weight decay, bf16). `results/step4a.json`, `results/step4b.json` and `results/step4b_traj.json` have the numbers.

### What step 4 does not show
- Factors in combination. The three phase B shifts may add up, but no combined run was made
- Factors not tested: the exploration noise scale itself (std 0.2-0.8 per environment; clipping only bounds the result), the critic's target-policy smoothing noise (0.2), the actor learning rate, n-step returns
- Whether the clipping effect would hold with other noise scales or more updates per step

### GPU time, step 4
About 2.5 GPU-h on the laptop (six runs of 22-31 min from 03:42 to 06:12 local time, plus a 90 s smoke run), within the 4 GPU-h budget. Phase A, the scoring and the trajectories ran on CPU. No server GPU was used.
