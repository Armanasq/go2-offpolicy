# Off-policy RL against PPO on the Go2 joystick task: pre-registration

Step 0 was written on 2026-12-15 (laptop clock) before any code in this repository existed and before any off-policy run. The file is append-only. Its sha256 goes into `PREREG.sha256` before each step runs, and amendments are added only before the results they affect are read.

## Step 0. Question, answerability, budget

### Deciding question
On the laptop GPU (RTX 4090 Laptop, 16 GiB), does a FastTD3-style off-policy agent trained on the same Go2 MDP as PPO run C reach the tracking target in less training wall-clock time than PPO run C's recipe?

The target is P2 ≤ 0.015 m/s with 0 falls on module 16's 10 fixed commands, met at two consecutive checkpoints. Time-to-target T is the training wall-clock at the first of those two checkpoints.

P2 is the mean over the 10 commands of |mean v_xy over the last 2 s − command|, computed on CPU MuJoCo by module 16's harness (go2-rl `evaluate.py`, fixed mode).

### Why 0.015 and not run C's 0.012
C's final P2 (0.011955) is one draw from a noisy plateau. I evaluated every saved checkpoint of the two server A seeds of C on the fixed commands before writing this (laptop CPU, go2-rl `evaluate.py`):

| Steps (M) | 0 | 22.9 | 45.9 | 68.8 | 91.8 | 114.7 | 137.6 | 160.6 | 183.5 | 206.4 |
|---|---|---|---|---|---|---|---|---|---|---|
| C P2 | 0.2801 | 0.1114 | 0.0137 | 0.0091 | 0.0119 | 0.0090 | 0.0100 | 0.0086 | 0.0091 | 0.0120 |
| C_s1 P2 | 0.2808 | 0.1206 | 0.0140 | 0.0098 | 0.0082 | 0.0149 | 0.0083 | 0.0095 | 0.0151 | 0.0129 |

No checkpoint fell. From 68.8 M steps on, P2 is 0.0106 ± 0.0024 (mean ± SD over 14 checkpoints). A threshold of 0.012 met twice in a row would often fail a converged PPO run (C_s1 is under 0.012 at only 4 of its 7 late checkpoints). 0.015 is the level both seeds pass at their first checkpoint after the steep part of the curve, and it sits about 1.8 SD above the plateau mean. Secondary targets, reported but not deciding, are P2 ≤ 0.012 at two consecutive checkpoints, and the in-loop evaluation reward (128 environments, 1000 steps, deterministic policy, the brax PPO convention) as a function of wall-clock.

A standing policy has P2 = (0 + 0.3 + 0.5 + 0.8 + 0.3 + 0.25 + 0.25 + 0 + 0 + 0.4) / 10 = 0.28 m/s by hand, which matches both untrained checkpoints above (0.2801, 0.2808) and serves as a known answer for an untrained actor.

### Wall-clock accounting
Training wall-clock runs from process start, so JIT compilation and environment construction count. Time spent in the in-loop evaluation is subtracted for both methods; checkpoint writing is not. For brax PPO this is `wall_s − eval/walltime` from `progress.jsonl`. Every timed run has the GPU to itself: no other job of mine runs on it, `nvidia-smi` is checked before each launch, and checkpoints are scored on CPU after the run ends.

### Baseline: PPO run C on the same GPU
go2-rl `train.py`, unchanged, with C's environment configuration and PPO settings, 8192 environments, `graph_cache_max` 2. To get checkpoints every 2.29 M steps (about 15 s on this GPU) while keeping C's reset cadence (one training-environment reset every 14 × 163840 = 2,293,760 steps, from brax's `ceil(num_timesteps / ((num_evals − 1) × 163840 × num_resets_per_eval))`), the laptop runs use num_timesteps 103,219,200, num_evals 46 and num_resets_per_eval 1. Seeds 0, 1, 2.

What is known before running it: on server A's GPU, C and C_s1 reached the 45.9 M-step checkpoint after 590 s and 681 s of training wall-clock. A 50 M-step fine-tune from C on this laptop ran at 148k env steps/s (training only), so on the laptop PPO should be near the target after about 5-6 min. This sets the bar.

### Off-policy agent (arm F1, primary)
A JAX re-implementation of FastTD3 (Seo et al. 2025, code at github.com/younggyoseo/FastTD3, commit 229ed59, read in `fast_td3/train.py`, `fast_td3.py`, `fast_td3_utils.py`, `hyperparams.py`) running directly on go2_env (MJX on Warp), so there is no PyTorch-JAX bridge. The settings are FastTD3's `Go1JoystickFlatTerrainArgs`, the closest task it ships:
- 1024 parallel environments, batch 32768, 8 gradient updates per environment step, actor updated every 2nd critic update, target update rate tau 0.1
- discount 0.97, exploration noise per environment U(0.2, 0.8) redrawn when the episode ends, target policy noise 0.2 clipped at 0.5
- distributional critic (C51, 101 atoms on [−10, 10]), clipped double Q, critic MLP 1024-512-256, actor MLP 512-256-128 with tanh output and last-layer init scale 0.01, ReLU
- AdamW with lr 3e-4 and weight decay 0.1, both networks; no gradient clipping; empirical observation normalisation for actor and critic inputs; asymmetric critic reading the privileged state
- bf16 mixed precision (FastTD3's default `amp_dtype`)

Deviations, each forced by something stated here:
- Replay buffer 5120 transitions per environment instead of 10240, set by the memory arithmetic below
- The critic reads go2_env's 81-number privileged state in full. FastTD3's playground mode assumes the critic input is the actor input with privileged terms appended, which is not how go2_env builds it
- Episode handling uses brax's `EpisodeWrapper` and `AutoResetWrapper` logic as PPO does, so both methods see the same MDP, including the per-environment start state and friction kept across resets. The true next observation is kept before the reset so that time-limit truncations bootstrap, as in FastTD3

### Arm F2 (secondary)
F1 with 2 updates per environment step (FastTD3's default `num_updates` outside the Go1 tasks), everything else equal. Run only after F1's seeds, if budget remains. It answers whether a cheaper update schedule trades enough sample efficiency for speed. It does not change the verdict on F1.

### Answerability 1: does the replay buffer fit?
Per transition, stored in FastTD3's layout as float32 (flags as uint8): actor observation 48 and next 48, critic observation 81 and next 81, action 12, reward 1, so 271 floats = 1084 B, plus 2 B of done and truncation flags, 1086 B.

| Configuration | Transitions | Buffer |
|---|---|---|
| FastTD3 Go1 default, 1024 envs × 10240 | 10.49 M | 11.39 GB = 10.6 GiB |
| F1, 1024 envs × 5120 | 5.24 M | 5.69 GB = 5.3 GiB |
| 4096 envs × 1280 (not used) | 5.24 M | 5.3 GiB |
| 8192 envs × 1024 (not used) | 8.39 M | 8.5 GiB |

The rest of the memory: PPO with 8192 environments peaked at 2.2 GB of XLA buffers (4.3 GB pool) on this laptop. The learner's activations at batch 32768 are about 1893 floats per sample per critic network forward (1024 + 512 + 256 + 101), so 0.25 GB per network pass. With two critics, their targets and the backward pass this is about 1.5 GB, plus the actor. F1 should therefore peak near 5.3 + 1 (env at 1024 envs) + 2 (learner) ≈ 8.5 GiB of the laptop's 16 GiB. The default 10240-step buffer would leave about 3 GiB for everything else under XLA's default 75 % memory fraction of 12 GiB, so it does not fit. Server B's 24 GB is shared with other people's jobs and is not needed.

### Answerability 2: can the off-policy agent be faster at all?
Arithmetic per gradient step at batch 32768, counting multiply-adds of the dense layers only:
- Critic network forward is 93·1024 + 1024·512 + 512·256 + 256·101 = 776k MAC = 1.55 MFLOP per sample. A critic update evaluates two target critics, two online critics forward and backward (about 3× forward) and one actor forward, about 12.8 MFLOP per sample, so 0.42 TFLOP per update
- An actor update is about 7.3 MFLOP per sample, 0.24 TFLOP
- F1 does 8 critic and 4 actor updates per environment step, about 4.3 TFLOP per step of 1024 environments. F2 does 1.1 TFLOP

At an assumed sustained 30 TFLOP/s in bf16 this caps F1 at about 7 iterations/s (7k env steps/s) and F2 at about 28k env steps/s before the cost of stepping the environment. For F1 to beat PPO's roughly 330 s it would have to reach the target in about 2.3 M env steps; F2 in about 9 M. FastTD3's own Playground curves (`data/playground_result.json`, A100) reach most of their final return on the G1 and T1 joystick tasks after 10-20 M env steps. My forecast before measuring is therefore that F1 is slower than PPO here and that F2 is faster only if Go2 is learned in under about 9 M steps. The 30 TFLOP/s figure is a guess. The first GPU measurement in step 1 replaces it with the measured iteration rate.

### Answerability 3: minimum detectable effect
The outcome per seed is log T. Run-to-run spread of PPO's T is about 10 % (590 s against 681 s on server A, which is also shared). I assume 30 % for the off-policy agent, which has no measurement yet. With 3 seeds per arm, SE of the difference in mean log T = sqrt(0.1²/3 + 0.3²/3) = 0.18. At 80 % power and two-sided α 0.05 with a t critical value for about 3 degrees of freedom (≈ 3.2 + 0.98), the MDE is about 0.76 in log T, a factor of about 2.1. The design can only detect a two-fold difference in either direction. Smaller differences end as inconclusive and will be reported that way. A two-fold speed-up is also about the smallest one that would justify switching algorithms for this task.

Checkpoint resolution: both methods are checkpointed about every 15 s of training, which is 5 % of PPO's expected T.

The instrument itself has no noise (the CPU evaluation is deterministic, reproduced to 3e-14 in go2-estimator-policy), but the policy's P2 varies from checkpoint to checkpoint by SD 0.0024 on PPO's plateau. Two consecutive passes keep a single lucky checkpoint from counting.

### Decision rule (fixed now)
- Faster: every F1 seed reaches the target, and every F1 T is below every PPO T
- Not faster: the median F1 T is at least the median PPO T, or any F1 seed fails to reach the target within its cap
- Inconclusive: anything else

I also report the mean of log(T_F1 / T_PPO) with SE, eval reward against wall-clock for both methods, and P2 at each run's last checkpoint.

### Budget and kill conditions
- Cap per off-policy run: training wall-clock 3 × the median PPO T measured on the laptop, and at least 15 min
- K0: a failed smoke check stops the work until a test finds its cause
- K1: if F1 seeds 0 and 1 both miss the target within the cap, F1 seed 2 is not run and the verdict on F1 is "not faster"
- K2: total laptop GPU time for this study, including smoke tests, benchmarks and PPO baselines, is 6 GPU-h. When it runs out, work stops whatever the state
- No hyperparameter tuning of F1 or F2. A run that fails is reported as failed. If F1 does not learn at all (eval reward under 10 at the cap, where untrained policies score 3-7), that is the answer for FastTD3's Go1 settings on this MDP, not an invitation to tune
- Zero or negative is an acceptable answer

### Smoke test (all criteria fixed before running)
- S1, known answer from an independent source: PPO policy C's `final.npz` through this repository's evaluation path gives P2 = 0.011955 ± 0.0006 with 0 falls (go2-rl `results.json`, produced on server A)
- S2, known answer by hand: an untrained F1 actor (iteration 0, last-layer weights ~N(0, 0.01)) exported and scored gives P2 = 0.280 ± 0.01 with 0 falls
- S3, known answer from an independent source: the in-loop evaluation reward of this repository's JAX evaluation, run on C's final parameters with the C environment, is within ±1.5 of brax's own last logged evaluation of C (45.6 at 206 M steps, SD across 128 environments 4.3, so SE 0.38)
- S4, consistency: the exported numpy actor reproduces the JAX actor on 1000 normalised observations to 1e-5 (CPU float32 against float64)
- S5, hand-computed C51 projection: a target with reward 0.25, no bootstrap and atoms spaced 0.2 puts mass 0.75 on the atom at 0.2 and 0.25 on the atom at 0.4
- S6, byte accounting: the allocated buffer arrays total N × L × 1086 B
- S7, tiny end-to-end F1 run (1024 envs, real config, about 2 min): losses finite, no warnings, a checkpoint exported and scored on CPU, GPU memory peak within 30 % of the 8.5 GiB estimate (pro-rated for the smaller buffer the smoke run uses)

### Optional secondary arm (EKF velocity error)
Not registered. It will be registered here only if F1 or F2 is faster than PPO.

## Amendment 1 (2026-12-15, before any smoke or training result was read)
Implementation details found while writing `td3.py`, `eval_p2.py` and `smoke.py`:
- Wall-clock starts after both environments are built, which is where go2-rl `train.py` sets its t0. Step 0 said "from process start". Building the environments takes seconds and happens before t0 in both methods
- The observation normalisers are updated from the rollout observations only. FastTD3 also updates them from replay samples, which draw from the same data
- Dense-layer biases start at zero. PyTorch draws them uniformly in ±1/sqrt(fan_in). Weights use PyTorch's default distribution
- brax 0.14.2 PPO evaluates with a stochastic policy by default (`deterministic_eval=False`), so C's logged 45.6 is a stochastic evaluation. S3 therefore runs C stochastically. For the secondary eval-reward comparison, PPO checkpoints are re-evaluated deterministically after the timed runs with the same function that scores the off-policy agent, which evaluates its deterministic actor as FastTD3 does
- S7's smoke run uses a 512-step buffer per environment. Its memory criterion, pro-rated from step 0's estimate, is a peak of at most 1.3 × (0.53 + 1 + 2) = 4.6 GiB
- S5 adds a second hand-computed case: bootstrap 1, discount 0.97, all mass on the atom at 4.0, so the target 3.88 splits 0.6 / 0.4 between the atoms at 3.8 and 4.0

## Amendment 2 (2026-12-15, after the smoke test, before any PPO baseline or F1 timing run)
The smoke run showed that an untrained F1 actor, evaluated deterministically, scores 18.3 in the in-loop evaluation (it stands, length 834), not the 3-7 of brax's stochastic evaluation of untrained PPO. Step 0's "does not learn at all" line (eval reward under 10 at the cap) is therefore replaced by: eval reward at the cap no more than 5 above the same run's iteration-0 eval reward. This line only labels a failure. It does not change the decision rule or the kill conditions.

## Amendment 3 (2026-12-15, after the PPO baseline, before any F1 or F2 timed run)
- The PPO median T on the laptop is 274 s (238, 300, 274), so the cap per off-policy run is max(3 × 274, 900) = 900 s of training wall-clock
- F2 follows the same seed rule as F1: seeds 0 and 1, then seed 2 only if at least one of them reaches the target within the cap. It runs after F1 without waiting, so the GPU does not sit idle

## Step 1. Why does the off-policy plateau sit at about twice PPO's P2? (2026-12-16, before any step 1 code ran)

### Phenomenon and outcome
In step 0 every off-policy run settled at P2 ≈ 0.017-0.023 m/s while PPO settled at 0.008-0.0095. The outcome for each run here is its plateau P2: the median P2 over checkpoints whose env-step count lies in [15 M, 22.3 M]. Using env steps rather than time makes the outcome the same on any GPU. Recomputed from the existing F2 curves (checkpoints every 0.385 M steps, 19-20 per window): F2 seeds 0, 1, 2 give 0.01699, 0.01815, 0.01859, mean 0.01791, SD 0.00083. PPO's plateau (median from 600 s of training to the end, ≥ 90 M steps) is 0.0083, 0.0095, 0.0087, mean 0.0088. The gap is 0.0091 m/s.

### Answerability
Each ablation runs 2 seeds, compared with the 3 existing F2 seeds. SE of the difference = 0.00083 × sqrt(1/2 + 1/3) = 0.00076. With t(0.975, 3) = 3.18 and t(0.8, 3) = 0.98, the MDE is 4.16 × 0.00076 = 0.0032 m/s, about 35 % of the gap. An ablation that removes at least a third of the gap is detectable; smaller contributions are not, and a null result for a factor does not rule out a contribution below 0.0032. The SD comes from only 3 seeds, so the MDE itself is uncertain (a 95 % interval for an SD from 2 degrees of freedom spans roughly 0.5× to 6×).

### D1, no training (CPU), the phenomenon
For the final checkpoint of each PPO run (P_s0-2 at 103 M steps) and each off-policy run (F1_s0-1, F2_s0-2), per fixed command: the signed mean error of the heading-frame velocity over the scoring window, split into along-command and cross-command components (for commands with |v_xy| > 0; x and y for the others), the yaw-rate error, the within-window SD of v_x and v_y, and the difference between the means of the window's two halves (a drift indicator). It answers whether the off-policy excess is a steady bias (for example under-speed) or slow fluctuation, and on which commands. Known answer: the mean over commands of |signed mean error| must reproduce each policy's P2 from `eval_p2.py` to 1e-12 (for C's final policy, 0.011955 from server A). D1 is reported before any D2 result is read, and it does not change D2.

### D2, training, one factor at a time
Each run is F2 (step 0, 2 updates per env step) to 21744 iterations (22.27 M env steps, where the F2 runs stopped), checkpoints every 376 iterations (0.385 M steps, the step 0 spacing), seeds 0 and 1:
- (a) clip: exploration action clipped to [−1, 1] before the environment and the buffer (the step 0 solver-warning test traced the warnings to unclipped noise)
- (b) support: C51 support [−2.5, 2.5] with 101 atoms (spacing 0.05) instead of [−10, 10] (0.2). Q stayed within 0 to 1.85 in all step 0 runs
- (c) kernel: tracking_sigma_fine 0.01 → 0.05 in the training reward (and the in-loop evaluation). This changes the task's reward; P2 stays the yardstick, and PPO was trained at 0.01
- control: F2 base seed 0 re-run on server B's GPU 0, to check that the hardware and GPU nondeterminism do not move the plateau

Runs go on the laptop GPU and server B GPU 0, one run per GPU at a time. Wall-clock is not an outcome here, so sharing server B's GPU with other users' jobs is acceptable. Checkpoints are scored on the laptop CPU (server B has no CPU evaluation environment).

### Decision rule per factor
A factor explains part of the plateau if its 2-seed mean plateau is lower than the F2 mean (0.01791) by more than 2 SE (0.0015) and by at least the MDE (0.0032). A factor whose mean is higher by the same margins makes it worse, which is reported too. Anything else is "no detectable effect". The results are given as differences with SE, using the pooled SD of the 3 base seeds and the 2 ablation seeds.

### Kill condition and budget
- The control is scored first. If its plateau differs from F2 seed 0's (0.01699) by more than the MDE, the ablations are not interpreted; the hardware or nondeterminism problem is reported instead
- Budget 4 GPU-h for step 1, all GPUs counted. Expected 7 runs × about 25 min
- A failed smoke check stops the work until a test finds its cause

### Smoke test for step 1 (criteria fixed now)
- T1, known answer from server A: on the laptop CPU, `eval_p2.py` reproduces C's P2 0.011955 ± 0.0006 with 0 falls (S1 again, the scoring machine is unchanged)
- T2, D1 known answer: the D1 decomposition of C's final policy reproduces P2 = 0.011955 to 1e-12
- T3, factor (a): in a 60 s run with clipping on, every stored action lies in [−1, 1]; with clipping off (base), some do not
- T4, factor (b): the support has spacing 0.05 to 1e-6, and the hand case r = 0.125, no bootstrap, puts 0.5 / 0.5 on the atoms at 0.10 and 0.15
- T5, factor (c): the environment built for (c) has tracking_sigma_fine 0.05, and its fine tracking term at a 0.1 m/s error equals exp(−0.01/0.05) = 0.8187 by hand
- T6, server B: a 60 s F2 run on server B GPU 0 completes, its checkpoints score on the laptop, and its iteration-0 checkpoint gives P2 0.280 ± 0.01 (S2's hand value)

## Step 2. Is the off-policy under-speed what the reward prefers? (2026-12-16, before any step 2 code ran)

### Question and why it decides something
Step 1 D1 found that the off-policy policies walk 0.016-0.021 m/s slower than commanded on the moving commands and turn in place 0.06-0.10 rad/s short of 0.8 rad/s (CPU, final checkpoints). Step 0 found that F2 ends with a higher in-loop reward than PPO (53.1-53.4 against 52.5-52.7). Two explanations predict different things:
- R, the reward prefers the bias: the cost terms (torques, energy, action rate, feet) fall faster with speed than the tracking terms rise. Then a policy that tracks more closely earns less reward, and the plateau is a reward-against-metric mismatch that no optimiser change removes.
- L, learning shortfall: moving closer to the command earns more reward, so the optimiser stops short of the reward's optimum.

Hand calculation (written now): with the fine kernel σ = 0.01, a 0.015 m/s shortfall loses 1 − exp(−0.015²/0.01) = 2.2 % of the fine linear term (weight 1.0), and a 0.08 rad/s turn shortfall loses 1 − exp(−0.08²/0.01) = 47 % of the fine yaw term (weight 0.5). Closing a 2 % speed gap should change the cost terms by about 2 % of their size. The calculation predicts L.

### Probe (evaluation only, no training)
Training environment (go2_env with run C's settings, laptop GPU), kicks and friction randomisation off, observation noise as in training. Each of the 10 fixed P2 commands is held for 10 s in 32 environments (320 in all, no command resampling). The policy sees the command scaled by s; the reward is always computed against the true command. s ∈ {1.00, 1.02, 1.04, 1.06, 1.08, 1.10, 1.15, 1.20}. Every s uses the same random keys, so the comparison across s is paired environment by environment. Policies: the final checkpoints scored in step 1 D1 (P_s0-2, F1_s0-1, F2_s0-2).
- R_s: per environment, the sum of the environment's reward over the last 5 s (steps 250-499), averaged over the 9 non-zero commands. A fall ends the sum (masked as in td3.make_eval) and is counted.
- D_s = R_s − R_1.00, mean over environments, SE from the 32 paired differences of the command-averaged sums.
- Also recorded: mean body-frame velocity error over the last 2 s (along the command and yaw), and the reward split by term.

### Decision rule (fixed now)
- A policy's bias is not reward-optimal if some s > 1 gives D_s > 0 by more than 3 SE (3 rather than 2 because 7 scales are tried) and that s reduces its moving-command along-command shortfall or its turn shortfall.
- Verdict L if at least 4 of the 5 off-policy policies are not reward-optimal. Verdict R if at least 4 of 5 have no s with D_s > 3 SE. Otherwise mixed, and reported as such.
- Descriptive, no rule: PPO's R_1.00 against F2's on the same commands, and which terms differ.
- The probe moves the policy along one direction only (a scaled command). Verdict R would then mean only that this direction does not raise the reward, not that the bias is the reward's optimum.

### Answerability
The hand calculation gives about 0.1 reward per 5 s window from the linear terms on the 7 moving commands and about 1.2 per window on each of the 2 turns, so about 0.35 on the 9-command average, before cost changes. The paired SE is unknown before the smoke run. Rule: if the smoke run's SE of D_1.04 for F2_s0 exceeds 0.03 (3 SE above 0.1, about a third of the expected effect), the environment count is raised before the full run, and that change is reported.

### Smoke test (criteria fixed now)
- K1, hand value: at step 300 of the smoke rollout, the environment's fine linear tracking term equals exp(−|cmd_xy − v_xy|²/0.01) computed in numpy from the simulator state (body-frame velocity from qpos and qvel), to 1e-4 for every environment
- K2, independent simulator: at s = 1.00, F2_s0's mean along-command error over the 7 moving commands is negative and within ±0.008 m/s of the CPU value (−0.0167); P_s0's is within ±0.008 of its CPU value (+0.0089)
- K3, accounting: the environment's reward equals max(0, dt × sum of the scaled terms) to 1e-6 at every step
- K4, answerability: SE of D_1.04 for F2_s0 as above
- Warnings in the smoke run are findings

### Budget
0.5 GPU-h on the laptop GPU, evaluation only. A failed smoke check stops the work until a test finds its cause.

## Step 3. Does removing the under-speed remove the plateau gap? (2026-12-16, after step 2, before any step 3 code ran)

### Question
Step 1 D1 attributes the off-policy excess to the along-command shortfall by decomposition. Step 3 tests this by intervention on the CPU harness that defines P2: each final policy (F1_s0-1, F2_s0-2, and P_s0-2 as contrast) is scored with the command it observes scaled by a fixed s = 1.03, the middle of step 2's best scales (1.02-1.04), chosen now and the same for every policy. P2 is scored against the true command, as always. This is a measurement of where the gap comes from, not a proposed fix: a scaled command recalibrates a trained policy and leaves the learner unchanged.

### Outcome and decision rule (fixed now)
Final-checkpoint P2 at s = 1 (step 1 D1): F1 0.0165, 0.0162; F2 0.0146, 0.0186, 0.0188 (mean 0.0170); PPO 0.0138, 0.0119, 0.0113.
- Paired difference per off-policy policy, P2(1.03) − P2(1), and its mean and SE over the 5 policies.
- "The shortfall is the gap" if the 5-policy mean at s = 1.03 is at or below PPO's largest seed (0.0138) and the mean difference is negative by more than 2 SE.
- "Part of the gap" if the mean difference is negative by more than 2 SE but the mean stays above 0.0138.
- "Not the gap" otherwise.
- PPO at s = 1.03 is descriptive (expected worse, since it is not biased).

### Answerability
The CPU evaluation is deterministic for a given policy, so each paired difference has no evaluation noise; the SE comes from the spread over 5 policies. If the shortfall is the gap, the expected reduction is about the gap at the final checkpoints, 0.0170 − 0.0123 = 0.0047, against an expected SE near 0.001.

### Smoke test (criteria fixed now)
- Q1, known answer from step 1: with s = 1.00 the wrapped controller reproduces F2_s0's published P2 0.014626163021548805 to 1e-12
- Q2, accounting: at s = 1.03 the command passed to the policy's observation equals 1.03 × module 16's command at the first control call of a moving command
- Budget: CPU only, under 10 minutes


## Step 4. Why does the off-policy learner stop short of the reward's optimum? (2026-12-16, before any step 4 code ran)

### Phase A: existing checkpoints only, CPU (registered now; phase B is registered after phase A's numbers exist)
The outcome throughout step 4 is the under-speed itself, which is more direct than P2: b = mean signed along-command error over the 7 moving commands (m/s, negative = slow), and the turn shortfall over the 2 turns in place (rad/s), from d1_decompose.py on the CPU harness. A run's plateau value is the median over its checkpoints in [15 M, 22.3 M] env steps.

- A1, fixed point or slow convergence: for each F2 run (s0-s2), b at every checkpoint from 10 M env steps on, and the least-squares slope of b against env steps with its SE. If all 3 slopes are positive by more than 2 SE and the extrapolated b = 0 lies before 44.6 M env steps (twice the training length), the bias is "still closing": phase B then tests longer training. Otherwise it is "a fixed point": phase B tests mechanisms.
- A2, the step 1 arms on the bias measure: plateau b for S1a (clipping), S1b (support), S1c (kernel) and the control, against F2's three seeds. Descriptive; it may inform which mechanisms phase B tests, and phase B's registration will say so.
- A3, answerability for phase B: the SD of plateau b over F2's 3 seeds. A 2-seed arm against 3 F2 seeds has MDE = 4.16 × SD × sqrt(1/2 + 1/3) (the step 1 formula). Phase B runs only if this MDE is at most half of F2's mean plateau |b|.

Candidate mechanisms for phase B, written before phase A: AdamW weight decay 0.1 on the actor (pulls outputs toward smaller actions); bf16 matmuls (relative precision about 0.4 %, the size of the 0.3-0.6 % reward the bias costs); exploration noise (step 1's clipping arm was below its MDE on P2). The discount is ruled out: PPO also uses 0.97.

### Smoke test for phase A
- A-K1, known answer from step 1: the phase A script's b for F2_s0's final checkpoint equals the value from results/d1.json (−0.016668…, mean of its 7 moving-command e_par) to 1e-12
- A-K2: its plateau medians for F2_s0-s2 use the same checkpoints as results/d1_window.json (same file names)

### Phase A result (recorded before phase B is registered)
A1: a fixed point. F2's slopes of b after 10 M env steps are +0.00013 ± 0.00014, −0.00049 ± 0.00022 and +0.00040 ± 0.00020 per M steps, not all positive. A3: F2 plateau b −0.0185, −0.0188, −0.0206 (mean −0.0193, SD 0.0011), MDE 0.0042, below half of |b|, so phase B runs. A2 (descriptive): plateau b for clipping −0.0168 and −0.0120, support −0.0205 and −0.0210, kernel −0.0225 and −0.0217, control −0.0194.

### Phase B: one factor at a time, training (registered now, before any phase B code ran)
F2 settings, 21744 iterations (22.3 M env steps), checkpoints every 376 iterations, laptop GPU, one run at a time. Outcome: plateau b (median over checkpoints in [15 M, 22.3 M]); P2 plateau is also reported.
- (d) actor weight decay 0: AdamW weight decay 0 for the actor only, critic unchanged at 0.1. Mechanism: decoupled decay shrinks the actor's weights by lr × wd = 3e-5 per update, a factor of about 0.52 over F2's 21744 actor updates if no gradient opposed it, which pulls actions toward zero. Seeds 0, 1
- (e) float32: bf16 off for actor and critic. Mechanism: bf16 resolves about 0.4 % relative, the size of the 0.3-0.6 % reward the bias costs. Seeds 0, 1
- (a') clipping, new seeds 2 and 3. Chosen because of A2, so only the two new seeds are compared with F2; step 1's seeds 0 and 1 are reported beside them, not pooled into the verdict

Decision rule per arm: the factor causes part of the shortfall if the arm's mean plateau b is closer to zero than F2's (−0.0193) by more than 2 SE of the difference and by at least the MDE (0.0042). It removes the shortfall if, in addition, the arm's mean plateau |b| is at most 0.005. A factor that moves b away from zero by the same margins makes it worse. Anything else is "no detectable effect". SE of the difference uses the pooled SD of the arm's and F2's plateau b.

Kill condition: none beyond the smoke test; the hardware control of step 1 (S1ctl_s0, b −0.0194) already lies within 0.0001 of F2 seed 0's b. Budget: 4 GPU-h for phase B, expected 6 runs × 25-40 min.

### Smoke test for phase B (criteria fixed now)
- B-K1, hand value: with weight_decay_actor = 0 and a zero gradient, one optimiser step leaves an actor parameter unchanged; with the default (0.1) it becomes p × (1 − 3e-4 × 0.1) to 1e-7 relative; the critic's optimiser still decays at 0.1
- B-K2: with bf16 off, every Dense layer of actor and critic computes in float32 (dtype read from the modules), and a 400-iteration run completes on the laptop GPU with its peak memory reported
- B-K3: with weight_decay_actor unset, the learner's optimisers are configured exactly as before (same weight decay for both), so F2 and step 1 runs are unchanged
