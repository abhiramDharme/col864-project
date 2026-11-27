# COL864 Project Tracker

**Project:** Outcome-Only GRPO on Qwen2.5-Math-1.5B: Difficulty Filtering, High-k Evaluation, and Feature Diffing  
**Models:** `Qwen/Qwen2.5-Math-1.5B` (Base), `Qwen/Qwen2.5-Math-1.5B-Instruct`, and 200-step GRPO runs  
**Benchmarks:** `MATH-500` (150-problem level-stratified subset and full 500-problem contamination probe)

---

## Current Status (2026-11-21)

Results for 200 steps of outcome-only GRPO on `Qwen2.5-Math-1.5B`. The true-reward and coin-flip results now rest on multiple training seeds (Section 6):
- **Pass@1 rises and pass@64 stays flat.** Every GRPO arm with a true verifier reward increases pass@1 by 15 to 17 percentage points over the base model. At pass@64, every trained arm is statistically indistinguishable from the base model (`0.880`).
- **Base reference correction (Nov 20).** A same-environment PRAGYA re-run of `Base` scores pass@1 `0.421`, against `0.406` for the Colab file. PRAGYA gains should be measured against `0.421`. Section 6.11.1 gives the details; correlations and seed spreads are unaffected.
- **The true-reward gain reproduces across seeds and environments.** `Edge v2` reaches pass@1 `0.564` and `0.563` on two PRAGYA seeds, against `0.567` on Colab. That is a gain of `+0.142` over the same-environment `Base`, or `+0.157` over the Colab `Base`.
- **The edge difficulty band is not needed for the pass@1 gain.** Filtering out prompts where the base model scored `0/8` or `8/8` (`Uniform-filtered`, keeping `1–7/8`) matches the `1–3/8` edge band at pass@1 (`0.573` vs. `0.567`). Dropping zero-gradient prompts is enough. *(Single seed.)*
- **The edge band shows a small advantage only at pass@16.** On the sibling-free retrain, `Edge v2` reaches `0.836` at pass@16 against `0.819` for `Uniform v2` and `0.822` for `Uniform-filtered`. Both paired 95% bootstrap intervals exclude zero, but these intervals cover problem sampling only, not seed variance. This reflects shifting already-solvable problems into a higher sampling rate rather than solving new problems at large budgets. *(Single seed.)*
- **~~A random coin-flip reward gives about a third of the pass@1 gain.~~ Superseded: a single coin-flip run is a random draw.**
  - Across 32 seeds (`num_iterations=1`), `Edge-random` gains range from about `−0.09` to `+0.09` at pass@1 against the same-environment `Base`.
  - The mean is `+0.011` (SD `0.053`, 95% t-interval `[−0.008, +0.030]`; 19 of 32 positive), against `+0.142` under the true reward.
  - The Nov 3 value of `+0.057` was one draw from this distribution.
  - The mean is consistent with zero. The earlier 16-seed estimate of `+0.029` used the Colab `Base`.
- **Clipping does not explain random-reward gains here.**
  - With `num_iterations=1`, the PPO clip cannot fire.
  - With `num_iterations=2` at $\epsilon = 0.2$, it fires on about 1 token in 12,000.
  - A pre-registered test with an artificially tight $\epsilon = 0.02$ made clipping fire on 1.0% of tokens and gave no detectable gain across 8 seeds (mean `+0.013`, 95% interval `[−0.077, +0.103]`).
- **The behaviour that tracks the gain is whether the model terminates cleanly.**
  - Across 32 coin-flip runs, the pass@1 gain correlates with:
    - the change in response length: $r = -0.98$
    - the rate of hitting the 3,072-token cap: $r = -0.99$
    - the rate of giving exactly one `\boxed` answer: $r = +0.99$
  - Code-style reasoning (Shao et al.'s candidate) correlates at $+0.82$ but explains little once the answer rate is controlled for (partial $r = -0.07$ Pearson, $+0.27$ Spearman).
  - About 80% of the true-reward `Edge v2` gain (`+0.12` of `+0.142`, problem-stratified) also comes from answering more often rather than answering more accurately.
- **Termination is the main lever at 1.5B (Nov 20, Section 6.11).**
  - A **termination-only reward** gives `+0.111 ± 0.006` over 4 seeds, which is 78% of the `Edge v2` gain with no correctness signal. It gives 0 to completions that hit the training cap and a coin flip otherwise.
  - **Anti-degeneration decoding on `Base`** (turn-token stops, prompt-echo stops, repetition penalty 1.05) recovers about 28% of the `Edge v2` gain. It raises the answer rate but lowers accuracy given an answer. On `Edge v2`, it adds nothing or hurts.
  - **What decides a seed's direction is still unexplained.**
    - Masking capped completions (`mask_truncated_completions=True`) does not shrink the seed spread: the SD ratio is `1.01`, with 95% CI `[0.50, 1.48]`.
    - The advantage that capped completions received does not predict a run's gain either: $r = +0.45$, the wrong sign.
    - Both pre-registered predictions failed.
- **The model-size question (Section 6.12).**
  - Easy prompts (`Base` 5–7/8) under the coin flip do *not* give larger gains: `−0.040` with 95% CI `[−0.117, +0.036]`, and a larger spread (SD `0.092` against `0.053`).
  - `Qwen2.5-Math-7B` base degenerates about half as often as 1.5B: answer rate `0.883` against `0.752`, and the 3,072-token cap is hit on 10.7% of samples against 23.8%.
- **Shao et al.'s released 7B checkpoints (Nov 21, Section 6.13; inference only, single checkpoints, pre-registered).**
  - Under Shao's harness, the random-reward gain reproduces: +0.176 greedy, against +0.214 reported. It has already plateaued by step 100.
  - The **format** checkpoint matches or beats it everywhere: +0.186 greedy, +0.250 against +0.202 with 64 samples.
  - Under **our** template, where 7B Base is 10 points stronger, random gains only **+0.031**, against +0.139 for format and +0.215 for ground truth. That is about the size of our 1.5B mean.
  - Memorization (prefix probe) predicts larger gains under every reward equally, not specifically under random reward.
  - The random checkpoint's pass@1 stays below Base's majority-vote accuracy.
  - The code-reasoning rise is mostly a termination artifact. What remains also appears under format reward.
- **Template sweep (Nov 21, Section 6.14; pre-registered).**
  - 7B Base scores best with no template (0.565).
  - Each model is compared on its best template against Base's best (chosen on one half of the problems, scored on the other):
    - random step 150: +0.055
    - format: +0.094
    - ground truth: +0.153
  - Every released checkpoint gains about +0.16 from adapting to Shao's training template, complete by step 50. Rewards differ only in the transferable remainder: random +0.03–0.05, format +0.07–0.10, ground truth / incorrect / majority vote +0.12–0.15.
  - At 1.5B, training our recipe with Shao's template gives no coin-flip gain: +0.004 `[−0.016, +0.023]` over 16 seeds. Template alone does not explain the size contrast.
  - Without a template, no 1.5B GRPO run (true reward included) changes Base. Our +0.142 lives in chat-template mode, and is about +0.04 over Base's best template.
- **Resampling at 1,024 draws confirms there is no expansion of the solvable set.** On the 34 boundary problems (at most 2 successes in 64 draws in any arm), the base model solves 20, the sibling-free Edge model solves 18 (two-sided McNemar $p = 0.625$), and Instruct solves 17.
- **Weights barely move.**
  - Recomputed in fp32 on PRAGYA, the relative Frobenius norm change after 200 steps is $1.46$–$1.47 \times 10^{-4}$ for coin-flip runs and $1.60$–$1.68 \times 10^{-4}$ for `Edge v2`.
  - MLP blocks change about three times as much as attention blocks.
  - The Nov 3 table ($6.2$–$8.4 \times 10^{-5}$) cast weights to bf16 before differencing, which rounds away much of a $\sim 10^{-6}$ update. Treat it as unreliable.
- **Compute status.**
  - Work moved from Colab to the IIT Delhi PRAGYA cluster (PBS project `COL864.cs5221150.course`, 1 A100-80GB per job).
  - As of Nov 22, Section 6.15 controls C1–C5 and Amendment 2 R3/R4 are finished. Found: 1.5B evals and KL all ran in bf16, which keeps 35% (cosine) of the fp32 update. R2 holds in fp32: KL ratios 18–31, no-template gain +0.016–0.017, under the +0.02 bar but nonzero; bf16 rounding costs about 1/4 of the template gain. fp32 C1 passes. bf16 KL has an arithmetic floor (~1.4e-4; confirmed by the bf16-weights/fp32-arithmetic test) that hid the coin-flip update's context dependence (fp32 16–25×) and the C4 mixed-run ratio (fp32 15–23). R5: the 7B final-layer change is real, not a few-dims artifact. OLMo gate failed (best Base pass@1 0.044) and no Llama access, so the work is Qwen only. Amendment 5 (Nov 22 15:10) re-set the recipe-vs-size threshold for bf16w (T = √(r7 × 39.8), about 7) and made bf16 vLLM (accuracy) and bf16w (KL) the primary conditions. Nov 22 18:00: 7B bf16w ratios match bf16 within 3% (check (a) passes; T = 7.28); 1.5B bf16w C1 passes (trained/random 16–46×); mixed-run bf16w ratios 31–54; D1 reading 'data explanation' (w_none 0.42) but bare-format and `ours` steps carry equal total squared gradient. Nov 23: R1 verdict **size** (Shao's code at 1.5B, random-reward bf16w ratios 12.3 and 17.6 vs T = 7.27). Q2 gate PASS; Q2 training running (198003–198011). 7B bf16w C1/C3 done (same as bf16: random-reward checkpoint less chat-concentrated than a KL-matched random update; gt 2.0×).
  - About 80 training runs and their checkpoints are stored under `~/col864-project/` on PRAGYA. Intermediate checkpoints in `ckpts/` exceed 1 TB and can be deleted.
- **Still open:**
  - Section 6.15 (in progress): sanity checks, the template-gating analysis, and Shao et al.'s recipe at 1.5B.
  - Writing: one paragraph on Shao et al.'s Fig. 19 (A3), and the Chandak et al. (2025) citation for the best-template comparison.
  - Checking Wu et al.'s RL training template (`wumingqi/LLM-Math-Evaluation`). It only matters for interpreting the +0.022 gain of `random150` under `none`.
  - The "large-batch" column of the model-size 2×2 (Section 6.12). It is on hold, superseded by Section 6.13.
  - What decides the direction of a coin-flip seed along the termination axis.
  - Verifying the 7B-recipe details attributed to Shao et al. and Chen et al. (batch sizes, mini-batching, Chen's 1.5B numbers) before citing them.
  - Verifying the "Reported" ground-truth (+0.291) and format (+0.138) gains in Section 6.13 Q1 against Shao et al.'s paper. They were entered from memory. Only Base 49.4 / 78.9% and random +21.4 have been checked.
  - Finishing the $N=1,024$ boundary evaluation for `Uniform v2` (stopped at 2/34), `Uniform-filtered` (stopped at 4/34), and `Edge-random`.
  - Additional seeds for `Uniform v2` and `Uniform-filtered`.
  - Updating `paper/icml2027/paper.tex` with the November 3 control runs and the November 18–20 seed and behaviour results.

---

## Submitted Course Abstract

> For this project, we establish an empirical and mechanistic testbed on lightweight reasoning models (`Qwen2.5-Math-1.5B`) to investigate whether reinforcement learning with verifiable rewards unlocks new reasoning capacity or re-weights base-model priors ([Yue et al., NeurIPS 2025](https://arxiv.org/abs/2504.13837)). Over the initial phase, we reproduce high-$k$ ($\text{pass}@k$) baseline behavior, implement an edge-of-competence curriculum RL intervention, and isolate candidate frontier problems that standard base sampling misses at $N=64$. We also run a single-layer Sparse Crosscoder ([Lindsey et al., 2024](https://transformer-circuits.pub/2024/crosscoders/index.html)) to inspect feature sharing between models.

---

## Experimental Results

### 1. First-Round Runs on the 150-Problem `MATH-500` Subset ($N=64$, Oct 20–21)

Unbiased $\text{pass}@k$ estimator:
$$\text{pass}@k = 1 - \frac{\binom{N - c}{k}}{\binom{N}{k}}$$
All evaluations use temperature $0.7$, top-$p$ $0.95$, a 3,072-token generation limit, and the `qwen-boxed` prompt on the same 150 level-stratified `MATH-500` problems.

| $k$ | Base (`Qwen2.5-Math-1.5B`) | Instruct (`Qwen2.5-Math-1.5B-Instruct`) | Edge v1 (200 steps, $1 \le c \le 3/8$) | Uniform v1 (200 steps, seed 1) | Pass@k=4 Edge |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 0.406 | 0.718 | 0.569 | 0.575 | stopped at 10/150 |
| **2** | 0.566 | 0.761 | 0.673 | 0.677 | — |
| **4** | 0.689 | 0.794 | 0.742 | 0.744 | — |
| **8** | 0.762 | 0.823 | 0.791 | 0.790 | — |
| **16** | 0.809 | 0.846 | 0.832 | 0.827 | — |
| **32** | 0.847 | 0.864 | 0.869 | 0.856 | — |
| **64** | 0.880 (18 unsolved) | 0.880 (18 unsolved) | 0.900 (15 unsolved) | 0.873 (19 unsolved) | checkpoint lost |

#### Paired Bootstrap (10,000 Resamples, 95% Percentile Intervals) and McNemar Tests on Run v1
| Contrast | pass@1 | pass@16 | pass@64 | Gained vs. Lost at $k=64$ | McNemar $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Edge v1 $-$ Base | $+0.163$ $[0.136, 0.188]$ | $+0.023$ $[0.002, 0.044]$ | $+0.020$ $[-0.020, 0.060]$ | 6 vs. 3 | 0.51 |
| Uniform v1 $-$ Base | $+0.168$ $[0.142, 0.195]$ | $+0.017$ $[0.001, 0.035]$ | $-0.007$ $[-0.033, 0.020]$ | 2 vs. 3 | 1.00 |
| Edge v1 $-$ Uniform v1 | $-0.006$ $[-0.013, 0.001]$ | $+0.005$ $[-0.009, 0.019]$ | $+0.027$ $[0.000, 0.060]$ | 5 vs. 1 | 0.22 |
| Instruct $-$ Base | $+0.312$ $[0.271, 0.353]$ | $+0.037$ $[0.008, 0.066]$ | $0.000$ $[-0.033, 0.040]$ | 4 vs. 4 | 1.00 |

Every comparison at $k=64$ includes zero. Every problem gained by `Edge v1` (6 problems) or `Uniform v1` (2 problems) over `Base` at $N=64$ was solved on only 1 of 64 draws.

---

### 2. Audit of the $N=64$ Runs: Chain Validity, Looping Generations, and Template Siblings (Oct 21)

1. **Manual Read of the 8 One-Hit Chains at $N=64$ (`project/results/gained_chains/`):**
   - None of the 8 hits is a grader false positive; the boxed string matches the reference answer.
   - Five chains contain a sound derivation: `prealgebra/1187` (Edge), `geometry/347` (Edge), `geometry/561` (Edge), and `precalculus/768` (both Edge and Uniform derive the right quadratic roots before making an error in an optional check).
   - Three chains box the right answer from a flawed derivation: `geometry/65` (Edge), `prealgebra/874` (Edge), and `intermediate_algebra/1166` (Uniform).

2. **Reflection Marker Counts After Removing Degenerate Loops:**
   - Raw substring counts showed 1,772 case-sensitive `"Wait"` tokens in `Base` and 0 in the other models. All 1,772 occurrences came from 3 `Base` completions stuck in repetition loops.
   - Removing any completion where a 20-token span repeats more than 5 times drops 2,176 of 9,600 `Base` completions, 36 `Instruct`, 216 `Edge v1`, and 183 `Uniform v1`.
   - After filtering loops, case-sensitive `"Wait"` is 0 in all four models:

   | Marker (loops removed) | Base (7,424 kept) | Instruct (9,564 kept) | Uniform v1 (9,417 kept) | Edge v1 (9,384 kept) |
   | :--- | :---: | :---: | :---: | :---: |
   | Completions with any marker | 240 | 189 | 244 | 274 |
   | `"Wait"` (case-sensitive) | 0 | 0 | 0 | 0 |
   | `"Let's check"` | 162 | 107 | 203 | 165 |
   | `"re-evaluate"` | 131 | 129 | 183 | 171 |
   | `"mistake"` | 51 | 7 | 26 | 33 |
   | `"Alternatively"` | 4 | 3 | 3 | 4 |

3. **Train–Test Template Siblings:**
   - The 1,000-problem training pool comes from the `MATH` train split after removing exact string matches to `MATH-500`.
   - Using an 8-gram Jaccard threshold of $0.2$ on normalized problem text, we found 9 template siblings between the 225-problem v1 training sets and `MATH-500` (4 in `Edge`, 5 in `Uniform`, 1 shared). Every pair has different numbers and a different answer, and none of the 9 test items was gained or lost at $k=64$.
   - Removing those items produced the sibling-free training files `edge_train_v2.jsonl` (221 problems) and `uniform_train_v2.jsonl` (220 problems).

---

### 3. Boundary Resampling at $N=1,024$ (34 Problems, Oct 25)

A problem with true success rate $1/64$ is missed in 64 draws with probability $(63/64)^{64} \approx 0.365$. We took all 34 problems that had $c \le 2$ out of 64 in at least one arm (`results/boundary_ids.json`) and drew 1,024 samples per problem (16 chunks of 64 with sampling seed equal to the chunk index). `Edge v2` here was retrained on the 221-problem sibling-free set (`results/grpo_edge_v2.tar`).

#### The 7 Problems Gained by Edge v1 or Uniform v1 at $N=64$
| Problem | Edge v1 ($N=64$) | Uniform v1 ($N=64$) | Base ($N=1,024$) | Edge v2 ($N=1,024$) | Instruct ($N=1,024$) | Interpretation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `geometry/347` | 1/64 | 0/64 | **19/1024** | 0/1024 | 0/1024 | Missed by Base at $N=64$ due to small sample size |
| `prealgebra/1187` | 1/64 | 0/64 | **16/1024** | 2/1024 | 37/1024 | Missed by Base at $N=64$ due to small sample size |
| `geometry/65` | 1/64 | 0/64 | **6/1024** | 10/1024 | 11/1024 | Missed by Base at $N=64$ due to small sample size |
| `geometry/561` | 1/64 | 0/64 | 0/1024 | **1/1024** | **14/1024** | Only Edge v2 hit missed by Base; Instruct gets 14/1024 |
| `prealgebra/874` | 1/64 | 0/64 | 0/1024 | 0/1024 | 0/1024 | Flawed chain at $N=64$; not reproduced at $N=1,024$ |
| `precalculus/768` | 1/64 | 1/64 | 0/1024 | 0/1024 | 0/1024 | Not reproduced in 1,024 draws |
| `intermediate_algebra/1166` | 0/64 | 1/64 | **16/1024** | 19/1024 | 68/1024 | Missed by Base at $N=64$ due to small sample size |

#### Coverage Across All 34 Boundary Problems at $N=1,024$
- **Base:** solves **20 / 34** (mean count 25 on solved problems).
- **Edge v2:** solves **18 / 34** (17 solved by both Base and Edge v2; 3 by Base only: `geometry/347`, `prealgebra/1203`, `precalculus/441`; 1 by Edge v2 only: `geometry/561` at 1/1024; 13 by neither). Two-sided exact McNemar test on 1 vs. 3 discordant problems gives **$p = 0.625$**.
- **Instruct:** solves **17 / 34** (mean count 112 on solved problems).
- **13 problems remain at $0/1,024$ for all three models:** `algebra/2626`, `intermediate_algebra/1849`, `2015`, `515`, `960`, `number_theory/417`, `prealgebra/1003`, `1114`, `1302`, `153`, `874`, `precalculus/398`, and `768`.
- **Sharpening on shared problems:** Where both Base and Edge v2 solve a boundary item, Edge v2 produces higher counts (e.g., `intermediate_algebra/102`: 349 vs. 197; `number_theory/753`: 95 vs. 39; `prealgebra/1865`: 90 vs. 23).

---

### 4. Controlled Sibling-Free Retrains: Filtered-Uniform, Coin-Flip Reward, Weight Drift, and Contamination Probe (Nov 3)

In `Uniform v1`, 40 of the 225 training prompts had $0/8$ base accuracy and 22 had $8/8$, meaning 62 of 225 prompts started with zero group variance and produced zero gradient in GRPO. In addition, [Shao et al. (2025)](https://arxiv.org/abs/2506.10947) showed that `Qwen2.5-Math` models can improve pass@1 under random rewards. To test both factors cleanly, we ran four 200-step arms from `Qwen/Qwen2.5-Math-1.5B` on sibling-free sets (`scripts/phase_bc_nov3.py`):

1. **`Edge v2`** (`edge_train_v2.jsonl`, 221 prompts with $1 \le c \le 3/8$, true reward)
2. **`Uniform v2`** (`uniform_train_v2.jsonl`, 220 unfiltered prompts, true reward)
3. **`Uniform-filtered`** (`uniform_filtered_v2.jsonl`, 221 prompts with $1 \le c \le 7/8$ from the 1,000-problem pool, true reward)
4. **`Edge-random`** (`edge_train_v2.jsonl`, 221 prompts with $1 \le c \le 3/8$, `Bernoulli(0.5)` coin-flip reward independent of the answer)

#### Training Dynamics (200 Steps)
| Arm | Zero-Variance Groups During Training | Mean Correct Box Rate During Training |
| :--- | :---: | :---: |
| `Edge v2` ($1 \le c \le 3/8$, true reward) | 17.0% | 0.418 |
| `Uniform v2` (unfiltered, true reward) | 39.5% | 0.586 |
| `Uniform-filtered` ($1 \le c \le 7/8$, true reward) | 28.0% | 0.637 |
| `Edge-random` ($1 \le c \le 3/8$, `Bernoulli(0.5)`) | 1.0% | 0.329 |

#### Pass@k on the 150-Problem `MATH-500` Subset ($N=64$)
| Arm | pass@1 | pass@16 | pass@64 | Unsolved ($c=0$) |
| :--- | :---: | :---: | :---: | :---: |
| Base | 0.406 | 0.809 | 0.880 | 18 |
| `Edge v2` | 0.567 | 0.836 | 0.880 | 18 |
| `Uniform v2` | 0.560 | 0.819 | 0.867 | 20 |
| `Uniform-filtered` ($1 \le c \le 7/8$) | 0.573 | 0.822 | 0.873 | 19 |
| `Edge-random` (`Bernoulli(0.5)`) | 0.464 | 0.829 | 0.873 | 19 |

#### Paired Bootstrap Contrasts (10,000 Resamples, 95% Percentile Intervals)
| Contrast | pass@1 | pass@16 | pass@64 |
| :--- | :---: | :---: | :---: |
| `Edge v2` $-$ Base | **$+0.160$** $[0.134, 0.187]$ | **$+0.027$** $[0.007, 0.048]$ | $0.000$ $[-0.033, 0.033]$ |
| `Uniform v2` $-$ Base | **$+0.154$** $[0.129, 0.180]$ | $+0.010$ $[-0.010, 0.029]$ | $-0.013$ $[-0.047, 0.020]$ |
| `Uniform-filtered` $-$ Base | **$+0.167$** $[0.139, 0.195]$ | $+0.013$ $[-0.008, 0.033]$ | $-0.007$ $[-0.040, 0.027]$ |
| `Edge-random` $-$ Base | **$+0.057$** $[0.044, 0.071]$ | **$+0.020$** $[0.000, 0.040]$ | $-0.007$ $[-0.027, 0.013]$ |
| `Edge v2` $-$ `Uniform v2` | $+0.006$ $[-0.002, 0.015]$ | **$+0.017$** $[0.000, 0.034]$ | $+0.013$ $[-0.020, 0.047]$ |
| `Edge v2` $-$ `Uniform-filtered` | $-0.007$ $[-0.015, 0.002]$ | **$+0.014$** $[0.001, 0.029]$ | $+0.007$ $[-0.013, 0.033]$ |
| `Edge v2` $-$ `Edge-random` | **$+0.103$** $[0.083, 0.123]$ | $+0.007$ $[-0.010, 0.025]$ | $+0.007$ $[-0.020, 0.033]$ |
| `Uniform-filtered` $-$ `Uniform v2` | **$+0.013$** $[0.004, 0.022]$ | $+0.003$ $[-0.013, 0.019]$ | $+0.007$ $[-0.027, 0.040]$ |

> **Superseded (Nov 19–20).** These intervals resample problems but hold the training run fixed, so they ignore training-seed variance. Across 16 `Edge-random` seeds, the pass@1 gain has SD `0.059`, so the `+0.057` above is one draw, not a stable effect (Section 6.3).

#### Relative Weight Change (`results/weight_drift.json`)
Relative Frobenius norm $\|\theta_{\text{ft}} - \theta_{\text{base}}\|_F / \|\theta_{\text{base}}\|_F$ after 200 steps:

| Arm | All Parameters | Attention | MLP | Embeddings / Head |
| :--- | :---: | :---: | :---: | :---: |
| `Edge v2` | $8.43 \times 10^{-5}$ | $3.49 \times 10^{-5}$ | $1.13 \times 10^{-4}$ | $1.40 \times 10^{-4}$ |
| `Uniform v2` | $7.63 \times 10^{-5}$ | $3.30 \times 10^{-5}$ | $1.06 \times 10^{-4}$ | $1.11 \times 10^{-4}$ |
| `Uniform-filtered` | $8.24 \times 10^{-5}$ | $3.65 \times 10^{-5}$ | $1.15 \times 10^{-4}$ | $1.20 \times 10^{-4}$ |
| `Edge-random` | $6.20 \times 10^{-5}$ | $2.94 \times 10^{-5}$ | $9.40 \times 10^{-5}$ | $4.47 \times 10^{-5}$ |

> **Unreliable (found Nov 18).** This table was computed after casting base and tuned weights to bf16. That cast rounds away much of a $\sim 10^{-6}$-per-step update. The fp32 recomputation is in Section 6.7.

#### Partial-Prompt Contamination Probe on Base (`results/contamination_summary.json`)
Following [Wu et al. (2025)](https://arxiv.org/abs/2507.10532), we gave `Qwen2.5-Math-1.5B` the first 40%, 60%, or 80% of each `MATH-500` problem statement and decoded greedily:
- **40% prefix:** mean tail ROUGE-L is `0.452`, exact tail match is `0.0%`, and the boxed answer matches the reference answer on `4.6%` of problems (23/500).
- **60% prefix:** mean tail ROUGE-L is `0.507`, exact tail match is `0.0%`, and the boxed answer is correct on `8.6%` of problems (43/500).
- **80% prefix:** mean tail ROUGE-L is `0.530`, exact tail match is `0.0%`, and the boxed answer is correct on `13.8%` of problems (69/500).
- On the 7 problems gained at $N=64$ in the v1 runs, the partial-prompt answer accuracy is `0/7` at 40%, 60%, and 80%.

---

### 5. Layer-14 Sparse Crosscoder (`Base` vs. `Instruct`, Oct 20)

- **Setup:** Residual-stream activations at Layer 14 ($d_{\text{model}} = 1,536$) across 1,136 sequences ($374,974$ tokens), dictionary size $M = 16,384$, $\text{TopK} = 32$, trained for 1,500 steps (`scripts/run_crosscoder.py`).
- **v1 Normalization Bug Fixed in v2:** In Run v1, normalizing $\mathbf{W}_{\text{dec,base}}^{(j)}$ and $\mathbf{W}_{\text{dec,inst}}^{(j)}$ to unit length separately forced $\Delta_{\text{norm}}(j) = 0.50$ for all features. In Run v2, we normalized the concatenated vector jointly ($\|\mathbf{W}_{\text{dec,base}}^{(j)}\|_2^2 + \|\mathbf{W}_{\text{dec,inst}}^{(j)}\|_2^2 = 1$) and used the sum-of-squares reconstruction loss plus decoder-norm-weighted sparsity from [Lindsey et al. (2024)](https://transformer-circuits.pub/2024/crosscoders/index.html):
  $$\mathcal{L} = \|\mathbf{a}_{\text{base}} - \hat{\mathbf{a}}_{\text{base}}\|_2^2 + \|\mathbf{a}_{\text{inst}} - \hat{\mathbf{a}}_{\text{inst}}\|_2^2 + \sum_{j=1}^M f_j \left(\|\mathbf{W}_{\text{dec,base}}^{(j)}\|_2 + \|\mathbf{W}_{\text{dec,inst}}^{(j)}\|_2\right)$$
  On a synthetic test pair with known shared, Base-only, and Instruct-only directions, this loss separated the dictionary into 17 Base-only, 21 shared, and 15 Instruct-only features.
- **v2 Result on `Base` vs. `Instruct` (`results/crosscoder_summary.json`):** $16,381 / 16,384$ features were active. The mean relative decoder norm was `0.501`, with `99.1%` ($16,232$ features) between `0.4` and `0.6`, 16 features below `0.2`, and 3 features above `0.8`. Because `Instruct` combines supervised fine-tuning with RL and because token indices were not saved, this run serves only as a baseline check rather than a test of GRPO. Given that 200-step GRPO moves weights by less than $10^{-4}$, a `Base` vs. `Edge` crosscoder is also expected to be nearly all shared features.

---

### 6. Multi-Seed Coin-Flip Runs, Clipping Tests, and Behaviour Analysis on PRAGYA (Nov 18–20)

All runs in this section were trained and evaluated on the IIT Delhi PRAGYA cluster. Each job used 1 A100-SXM4-80GB.

**Software:** `trl 1.17.1`, `vllm 0.32.0`, `transformers 5.19.0`, `torch 2.13.0`. A `pip freeze` for every run is in `results/env/`.

**Training settings** are unchanged from Nov 3 unless stated:
- `Edge v2` prompts (`edge_train_v2.jsonl`, 221 problems).
- lr $10^{-6}$ with linear decay to 0 and no warmup; $\beta_{\text{KL}} = 0.01$.
- 8 generations per prompt at temperature 0.8, with a 1,024-token training completion limit.
- `loss_type=dapo`, `scale_rewards=group`.
- One prompt group per optimizer step, 200 steps.

**Evaluation** is unchanged: the same 150 `MATH-500` problems, 64 samples at $T=0.7$ and top-$p$ $0.95$, and a 3,072-token limit. In Sections 6.3–6.8, all gains are relative to the Colab `Base` evaluation (pass@1 `0.406`). **Section 6.11.1 shows that the same-environment PRAGYA `Base` scores `0.421`. Subtract `0.015` from those gains for the same-environment value.** Sections 6.11–6.12 use `0.421`. Seed spreads and correlations are unaffected.

**Definitions used throughout this section:**
- A *run* is one GRPO fine-tune from `Base`, producing one model.
- *pass@1* is the mean over 150 problems of (correct samples / 64), which equals the fraction of all 9,600 samples that are correct.
- A run's *gain* is its pass@1 minus `Base`'s.

#### 6.1 Setup and Reproduction Check (Nov 18)
- **Run identifiers.** `--seed` and `--reward-seed` flags were added.
  - `--seed` sets the prompt order. TRL seeds vLLM with a fixed value regardless of `args.seed`.
  - `--reward-seed` sets the coin-flip sequence.
  - Seed 0 uses reward seed 42, as on Colab. Every other seed uses reward seed = seed.
- **Saved per run:**
  - an fp32 weight delta ($\theta_{\text{final}} - \theta_{\text{base}}$, stored in bf16) in `results/deltas/`
  - the training log in `results/train_stats_<arm>.json`
- **The PRAGYA setup reproduces Colab:**

  | Run | Zero-variance groups | Correct box rate during training | pass@1 gain |
  | :--- | :---: | :---: | :---: |
  | `Edge-random` s0, PRAGYA (Colab) | 1.0% (1.0%) | 0.333 (0.329) | — |
  | `Edge v2` s0, PRAGYA (Colab) | 17.5% (17.0%) | 0.414 (0.418) | `+0.159` (`+0.160`) |
  | `Edge v2` s2, PRAGYA | — | — | `+0.155` |

#### 6.2 When Does the PPO Clip Fire?
The clipped objective uses the ratio $r = \pi_\theta / \pi_{\theta_{\text{old}}}$ and clips it to $[1-\epsilon, 1+\epsilon]$, where $\pi_{\theta_{\text{old}}}$ is the policy that generated the batch.
- **With TRL's defaults (`num_iterations=1`, `steps_per_generation=1`), the clip can never fire.** Each generation batch receives exactly one gradient step, so $\theta_{\text{old}} = \theta$ when the loss is computed and $r = 1$ exactly. The update is then the plain policy gradient.
  - All Nov 3 and Nov 18 runs used these settings, and their logged `clip_ratio` is 0.
  - So Shao et al.'s clipping explanation cannot apply to them.
- **With `num_iterations=2`, each batch receives two gradient steps.** The second step is slightly off-policy, so the clip can fire. Advantages, old log-probabilities and vLLM importance weights from the first pass are reused. `max_steps=400` then covers the same 200 prompts.
  - At lr $10^{-6}$ the policy barely moves between the two passes. The clip fired on about $8 \times 10^{-5}$ of tokens (mean over 8 seeds), roughly 1 token in 12,000.
- **vLLM importance-sampling correction.** TRL corrects for vLLM-vs-trainer numerical differences with a per-sequence weight. Sequences are masked only if that weight exceeds 3.0. Logged weights stayed within 0.26–1.9, so no sequence was ever masked.

#### 6.3 Coin-Flip Seed Spread: 16 Seeds (`num_iterations=1`)

| Seed | 0 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pass@1 gain | +0.009 | −0.065 | +0.078 | +0.085 | −0.060 | −0.021 | +0.018 | +0.020 | −0.075 | +0.052 | +0.032 | +0.087 | +0.094 | +0.056 | +0.107 | +0.051 |

- **Summary statistics:**
  - mean `+0.029`, SD `0.059`
  - 95% t-interval across seeds `[−0.002, +0.060]`
  - 12 of 16 seeds positive
- **Comparison with true reward:** `Edge v2` (2 seeds) gains `+0.157` with SD `0.002`. The best coin-flip seed (`+0.107`) stays well below it.
- **Earlier claim superseded:** the Colab seed-0 value (`+0.057`) used for the "one-third of the gain" claim is one draw from this distribution.
- **Statistical caveat:** the paired bootstrap in Section 4 resamples problems only. Seed-to-seed variance has to be estimated across training runs, as done here.

#### 6.4 Data Reuse Without a Binding Clip (`num_iterations=2`, $\epsilon = 0.2$, 8 Seeds)

| Seed | 0 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pass@1 gain | −0.017 | +0.069 | +0.014 | +0.130 | −0.048 | +0.056 | −0.096 | +0.087 |

- **Summary:** mean `+0.024`, SD `0.075`, 95% interval `[−0.039, +0.087]`. This is indistinguishable from the `num_iterations=1` mean.
- **Same-seed twins** (same seed and reward seed, `num_iterations` 2 vs. 1) differ by `−0.026`, `+0.134` and `−0.063` for seeds 0, 2 and 3.
  - Changing `num_iterations` changes the outcome about as much as changing the seed, because the trajectories diverge after the first update.

#### 6.5 Pre-Registered Tight-Clip Test (`num_iterations=2`, $\epsilon = 0.02$, 8 Seeds)
The rules were written to `results/prereg_eps002.md` before any $\epsilon = 0.02$ result was seen.
- **Interpretation, fixed in advance.** $\epsilon = 0.02$ is an artificially tight clip.
  - A positive result would show only that strong clipping *can* produce gains under random rewards at 1.5B, not that Shao et al.'s mechanism operates in normal ($\epsilon = 0.2$) training.
  - External review notes also point out that clipping rarely binds in normal training at 7B (Chen et al., under 0.2% of tokens), and that the clip-low/clip-high study already showed clip-high lowers entropy under random rewards.
  - The open question was therefore whether that kind of change turns into pass@1 at 1.5B across seeds.
- **Pilot gate.** On seed 0's first ~60 steps, both of these had to hold:
  - clip fraction above 1%
  - no divergence: KL below `0.075`, entropy above `0.05`, no NaN
  - Result: **passed narrowly**, with a clip fraction of `1.06%`.
- **Main rule.** The 95% t-interval (df = 7) for the 8-seed mean gain must exclude zero.

| Seed | 0 | 2 | 3 | 4 | 5† | 6 | 7† | 8 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pass@1 gain | +0.058 | −0.143 | +0.067 | +0.134 | −0.144 | +0.029 | −0.016 | +0.118 |
| Clip fraction | 1.09% | 1.00% | 1.03% | 1.03% | 0.94% | 0.99% | 0.99% | 1.12% |

† Training finished, but the stats file was rebuilt from the console log after a teardown crash (Section 6.10).

- **Main result: null.** Mean `+0.013`, SD `0.107`, 95% interval `[−0.077, +0.103]`.
  - Excluding the two recovered runs leaves it null (6-seed mean `+0.044`).
- **Clipping was active and stable.** The whole-run clip fraction averaged `1.02%`, about 130× the $\epsilon = 0.2$ rate. KL never exceeded `0.0086` and entropy stayed above `0.086`.
- **Secondary comparison with the $\epsilon = 0.2$ control:** `−0.011`, Welch 95% interval `[−0.111, +0.088]`. With 8 vs. 8 seeds, only differences above about `0.13` are detectable, so this null is not evidence of equality.
- **Entropy:** second-half training entropy is `0.152` vs. `0.160` for the control. The paired difference by seed is `−0.008` with interval `[−0.017, +0.001]`: the expected direction, but not significant, and it does not carry into pass@1.
- **Wording for the paper:** *Even an artificially tight clip that binds about 130× more often than in standard training produced no detectable pass@1 gain under random rewards at 1.5B across 8 seeds. The interval does not exclude effects up to about +0.10.*

#### 6.6 Per-Problem Direction of Coin-Flip Gains (7-Seed Analysis, Nov 19)
For each run, the per-problem gain vector (150 values of the run's per-problem pass@1 minus `Base`'s) was correlated with `Edge v2`'s.
- **Correction for shared Base noise.** Every gain subtracts the same `Base` estimate, so sampling noise in `Base` inflates every correlation. The correction subtracts the expected inflation, the mean of $p(1-p)/(n-1)$, from the covariance.
- **Results.** Corrected correlations with `Edge v2` seeds 0 and 2:

  | Run | vs. `Edge v2` s0 | vs. `Edge v2` s2 |
  | :--- | :---: | :---: |
  | coin-flip s0 | +0.23 | +0.25 |
  | coin-flip s2 | −0.73 | −0.74 |
  | coin-flip s3 | +0.78 | +0.81 |
  | coin-flip s4 | +0.77 | +0.80 |
  | coin-flip s5 | −0.54 | −0.51 |
  | coin-flip s6 | −0.65 | −0.70 |
  | `Edge v2` s0 vs. s2 | | +0.96 |

- **Interpretation.** Every coin-flip run moves along the same per-problem axis as the true reward, with a sign that looks random.
- **Majority-answer split.** For each problem, `Base` samples 1–32 decide its majority answer and samples 33–64 give the baseline rate. This gives 107 majority-right and 43 majority-wrong problems.
  - Movement is concentrated on the majority-right problems: `Edge v2` gains about `+0.21` there, and coin-flip seeds range from about `−0.08` to `+0.11`.
  - On majority-wrong problems, every run stays within about `±0.02`.
- **pass@64:** no run moves beyond noise.
- **Files:** `results/seed_analysis_pragya.json` and `scripts/analyze_seeds_pragya.py`.

#### 6.7 Weight Deltas in fp32 (First 5 PRAGYA Runs, `results/delta_drift_cosine_pragya.json`)

| Run | All | Attention | MLP | Embeddings / Head |
| :--- | :---: | :---: | :---: | :---: |
| `Edge-random` s0 / s2 / s3 | $1.47$ / $1.47$ / $1.46 \times 10^{-4}$ | $6.5 \times 10^{-5}$ | $2.2 \times 10^{-4}$ | $1.2$–$1.3 \times 10^{-4}$ |
| `Edge v2` s0 / s2 | $1.68$ / $1.60 \times 10^{-4}$ | $6.9$–$7.3 \times 10^{-5}$ | $2.3$–$2.5 \times 10^{-4}$ | $2.2 \times 10^{-4}$ |

Cosine similarity between whole-model weight deltas:
- `Edge v2` s0 vs. s2: `+0.26`.
- Coin-flip seeds vs. each other: `−0.03` to `+0.01`, essentially orthogonal.
- Coin-flip vs. `Edge v2`: s3 `+0.09`, s2 `−0.04` to `−0.05`, s0 about `0`.

So coin-flip runs that are orthogonal in weight space still line up behaviourally (Section 6.6).

#### 6.8 Behaviour Analysis Across 32 Coin-Flip Runs (Nov 19–20)

**Question.** Which behaviour carries the coin-flip gain?
- The coin-flip runs differ only by chance: seed, reward seed, `num_iterations` and $\epsilon$.
- If a behaviour *produces* the gain, it must rise in runs that gained and fall in runs that lost.
- This is a randomized version of Shao et al.'s test, which correlated code use with gains across rewards, models and training steps.

**Method** (`scripts/behaviour_seeds.py`, results in `results/behaviour_seeds_ni1+ni2+ni2_eps002.json`):
- **Runs.** 16 `num_iterations=1`, 8 `num_iterations=2` at $\epsilon=0.2$, and 8 `num_iterations=2` at $\epsilon=0.02$. The two Colab runs are excluded because their checkpoints are not on PRAGYA.
- **Unit of analysis: one run.** For each run:
  - *gain* = pass@1 minus `Base`'s
  - *behaviour change* = the run's per-problem mean rate of the behaviour, averaged over 150 problems, minus `Base`'s rate
  - Correlations are then computed across the 32 runs. Individual responses are not paired, because each sample is an independent draw.
- **Statistics.** Pearson $r$ with a permutation $p$-value (20,000 permutations) and Holm correction over 19 behaviours, plus Spearman as a check.
- **Data issue fixed first.** The Nov 3 eval format stored text only for the first 4 samples and the correct samples per problem, capped at 4,000 characters. Measuring behaviour on those texts would tie it mechanically to accuracy.
  - All 11 earlier PRAGYA checkpoints were re-evaluated with full text (`*_150_full.jsonl`).
  - New runs store full text plus vLLM's `n_tokens` and `finish_reason`.
  - Re-evaluation reproduces pass@1 closely: `Edge v2` s0 `0.5649` vs. `0.5640`, with 88% of predictions identical.

**Behaviour definitions** (per response unless noted):
- **Response length:** tokens in the response. The `Base` mean is 1,255.
- **Hit the token cap:** the response reached the 3,072-token limit without stopping.
  - Runs use `finish_reason`.
  - `Base` (generated on Colab) uses a re-tokenized length of at least 3,064, so its absolute level is approximate. This does not affect correlations across runs.
- **Exactly one `\boxed`:** one final answer, then a clean stop. The alternatives are no answer, or answering and then continuing.
- **Answer rate:** the response has a gradeable final answer, right or wrong. `Base`: `0.733`.
- **Code-style reasoning:** the response contains a ```` ```python ```` block. `Base`: `0.532`.
- **Self-verification wording:** "verify", "double-check", "let's check", "confirm", and similar. `Base`: `0.374`.
- **Restating the problem:** the share of 4-word sequences in the response's first 50 words that also appear in the problem statement.
- **Training entropy:** a run-level number, not an eval measure. It is the mean per-token entropy logged by TRL over the second half of training, so there is no `Base` value.

**Results (32 runs):**

| Behaviour change | Pearson $r$ with gain | Spearman | Holm $p$ |
| :--- | :---: | :---: | :---: |
| Response length | −0.98 | −0.98 | < 0.001 |
| Hit the 3,072-token cap | −0.99 | −0.98 | < 0.001 |
| Exactly one `\boxed` | +0.99 | +0.99 | < 0.001 |
| Answer rate | +0.99 | +0.99 | — |
| Code-style reasoning | +0.82 | +0.77 | < 0.001 |
| Self-verification wording | +0.85 | — | < 0.001 |
| Code, controlling for answer rate (partial) | −0.07 | +0.27 | n.s. |
| Restating the problem | −0.24 | −0.36 | 0.38 |
| Training entropy (2nd half) | +0.35 | +0.29 | 0.19 |

- **Within each condition** the length correlation holds: $-0.99$ (`num_iterations=1`, $n=16$), $-0.96$ (`num_iterations=2`, $\epsilon=0.2$, $n=8$), and $-1.00$ ($\epsilon=0.02$, $n=8$).
  - So tight clipping does not open a different route to gains.
- **How the partial correlation is computed:**
  1. Across the 32 runs, fit gain against answer rate by least squares (gain $\approx -0.469 + 0.646 \times$ answer rate). Do the same for code change (code $\approx -0.518 + 0.658 \times$ answer rate).
  2. Correlate the two sets of residuals.
  - The gain residuals are tiny (within about `±0.016`), while the code residuals reach `±0.1` and do not line up with them.
  - In other words, among runs with the same answer rate, more code does not mean more gain.
  - The Spearman version (+0.27, $p \approx 0.13$) uses ranks. With 23 runs (before the $\epsilon=0.02$ batch), the Pearson partial was +0.08.
- **Gain decomposition.** pass@1 $\approx$ answer rate × accuracy given an answer.
  - Across the 23 `num_iterations` 1 and 2 runs at $\epsilon=0.2$, the variance in gain splits as 78% answer rate, 3% accuracy, and 17% covariance.
  - Accuracy given an answer changes by only `−0.02` to `+0.04` across runs.
- **How `Base` fails.** `Base` gives no gradeable answer on 2,564 of 9,600 samples:
  - 1,517 end in a repetition loop (for example `"uggle\nuggle\n…"` or `"╠butt ╠butt …"`)
  - 585 contain a `\boxed` that cannot be parsed. Typically the model regurgitates the prompt (`"…put your final answer within \boxed{}. solicitud\nIf $72^{2x}$…"`), so the last box is empty.
  - 398 have neither a box nor a loop
  - 64 are very short
- **Grader check.** Grading the *first* `\boxed` instead of the last *lowers* pass@1 for every model checked (`Base` `−0.026`; runs `−0.010` to `−0.021`), because the models often correct themselves after a first answer. So the effect is real degeneration, not a grader artifact.
- **Where true-reward `Edge v2` sits.**
  - It lies on the coin-flip regression line for length (`−557` tokens against `−619` predicted at its gain) and for answer rate.
  - It uses more code than a coin-flip run with the same gain would (`+0.20` against `+0.12` predicted).
  - Decomposed, `+0.12` of its `+0.157` gain comes from answering more often and `+0.03` from accuracy given an answer.
- **Caveats.**
  - Length, cap-hitting, exactly-one-box and answer rate are four views of one latent factor (terminate with an answer vs. degenerate), not four findings.
  - Answer rate is partly mechanical, because a response with no answer is always graded wrong. So controlling for it is a strong control.
  - Training entropy correlates *positively* with gain, the opposite of a "random reward lowers entropy, which raises accuracy" account, but this is not significant after correction.

**Conclusion.** At 1.5B with clipping effectively off, the seed-to-seed variation in coin-flip gains is carried by **whether the model terminates cleanly or degenerates**. Shao et al.'s code-reasoning mediator does not survive this randomized test.

#### 6.9 Proposed Next Experiments (Proposed Nov 19; Items 1, 3 and 4 Run on Nov 20, Item 2 Run as a Supporting Control — Results in Section 6.11)
1. **Logging run.** Record, for every training completion, whether it hit the 1,024-token training cap and what advantage it received.
   - About 30–50% of training completions hit that cap, and they are still trained on (`mask_truncated_completions=False`).
   - Prediction: a seed's gain tracks how negative its advantages on capped completions happened to be.
2. **Termination-only reward.** Give 0 to capped completions and a coin flip otherwise. Prediction: a consistent gain of about `+0.1` with no correctness information.
3. **Coin-flip reward with `mask_truncated_completions=True`.** Prediction: the seed spread shrinks.
4. **Decode-time anti-degeneration on `Base`.** Use stop strings or a repetition penalty and check whether this recovers the gain. This is the decode-time counterpart of Shao et al.'s prompt forcing.

#### 6.10 Engineering Notes (PRAGYA)
- **Queue limits.** At most 10 running jobs per user, with a separate cap of about 8 queued jobs, and a default walltime of 1 hour.
  - `logs/drip_submit.sh` resubmits jobs from `logs/drip_queue.txt` until they are accepted.
- **Port collisions.** Two jobs failed with `EADDRINUSE` at vLLM start-up when several jobs shared a node.
  - `scripts/pragya_arm.pbs` and `scripts/pragya_eval.pbs` now pick a random free port and retry up to 3 times. Training resumes from checkpoints.
- **Teardown segfault.** 3 of the 23 training jobs launched on Nov 19 segfaulted while tearing down the colocated vLLM engine (`del trainer`). This happened after the final checkpoint was saved but before the stats were written. The affected runs were coin-flip s9 and $\epsilon=0.02$ s5 and s7.
  - **Recovery:** `scripts/recover_arm.py` rebuilt `train_stats` from the 5-step metric dicts printed to the log (flag `reconstructed_from_console_log`; reward-callback counters set to null). It then saved the weight delta, and the saved model was evaluated. The runs were not retrained, because a retrain would be a different random draw.
  - **Fix:** training now writes stats and the delta, then exits with `os._exit(0)` without tearing down vLLM. As a fallback, the PBS script goes on to evaluation if the final checkpoint exists.
- **Eval-time fixes.** `VLLM_USE_FLASHINFER_SAMPLER=0` is set because compute nodes have no `nvcc`. Models are pre-downloaded on the login node, and jobs run with `HF_HUB_OFFLINE=1`.

#### 6.11 Termination-Mechanism Experiments (Nov 20)
The rules were written to `results/prereg_termination.md` before any result in this batch existed. Scripts: `scripts/decode_control.py` and `scripts/termination_test.py`. Results: `results/decode_control.json` and `results/termination_test.json`.

**6.11.1 Base reference correction.**
- `Base` was re-evaluated on PRAGYA with unchanged settings (`results/base_dec_plain_150.jsonl`, full text). It scores pass@1 **`0.421`**, against `0.406` for the Colab file.
  - The difference is about 2.7 standard errors of sampling noise, so it is most likely an environment effect (vLLM version or numerics).
  - Edge v2 matches across environments (`0.564`/`0.563` on PRAGYA against `0.567` on Colab), but Base does not.
- From here on, PRAGYA gains are measured against `0.421`:
  - `Edge v2`: **`+0.142`** (seeds 0 and 2), rather than `+0.157`.
  - Coin-flip with `num_iterations=1`, 32 seeds (0, 2–16 and 17–32): mean **`+0.011`**, SD `0.053`, 95% interval `[−0.008, +0.030]`; 19 of 32 positive.
- Seed spreads and all correlations in Sections 6.6 and 6.8 are unaffected, because they do not depend on the Base level.
- On PRAGYA, Base's exact cap-hit rate (from `finish_reason`) is 23.8%. The token-count proxy used for the Colab file (15.4%) underestimated it.

**6.11.2 Anti-degeneration decoding on Base (no training).**
- Same eval settings, with decoding presets selected by `DECODE=` in `stage_eval150_fast`.
- `turnstop` stops on `<|im_start|>`/`<|im_end|>`. Base's only EOS is `<|endoftext|>`, and vLLM strips special tokens before matching stop strings, so the existing `"<|im_end|>"` stop string had never fired.
- `tmpl` adds stop strings for re-emitting the prompt's instruction (`"Please reason step by step"`) and for new speaker turns.
- **Recovered fraction** = (Base[preset] − Base[plain]) / (Edge v2[plain] − Base[plain]), with a gap of `0.142`.

| Base decoded with | pass@1 | Recovered | Answer rate | Accuracy given an answer | Cap rate | Mean tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `plain` | 0.421 | — | 0.752 | 0.560 | 0.238 | 1,190 |
| `turnstop` | 0.425 | 3% | 0.753 | 0.565 | 0.237 | 1,190 |
| `turnstop_tmpl` | 0.405 | −11% | 0.728 | 0.557 | 0.172 | 976 |
| `rp105` | 0.462 | 29% | 0.862 | 0.536 | 0.121 | 919 |
| `rp110` | 0.449 | 20% | 0.920 | 0.488 | 0.069 | 832 |
| **`turnstop_tmpl_rp105` (headline, fixed in advance)** | **0.461** | **28%** | 0.848 | 0.544 | 0.104 | 854 |
| `turnstop_tmpl_rp110` | 0.450 | 20% | 0.912 | 0.493 | 0.069 | 804 |
| `Edge v2` s0 / s2, `plain` | 0.564 / 0.563 | 100% | 0.952 / 0.947 | 0.592 / 0.594 | 0.044 / 0.048 | 693 / 705 |

- **The end-of-turn stop issue is negligible** (`+0.004`).
- **The repetition penalty recovers about 28% of the gap.** It raises the answer rate but lowers accuracy given an answer, whereas training reaches a 95% answer rate *with* higher accuracy.
- **Additivity check on `Edge v2` s0:**
  - `turnstop` gives `+0.002` and `turnstop_tmpl` gives `−0.001`.
  - With the repetition penalty: `−0.019` at 1.05 and `−0.068` at 1.10.
  - So decoding fixes add nothing to a trained model.
- **Selection control for "accuracy given an answer."** A problem-stratified decomposition uses the per-problem answer rate $a_i$ and accuracy given an answer $q_i$:
  - Edge v2 vs. `Base` `plain`: `+0.119` / `+0.116` from answering more often, and `+0.024` / `+0.026` from accuracy (seeds 0 / 2). The pooled estimate of about `+0.03` is therefore only slightly inflated by problem mix.
  - Edge v2 vs. decode-fixed `Base` (headline preset): a remaining gap of `+0.10`, split as `+0.06` from answering and `+0.04` from accuracy.
  - Decode-fixed `Base` vs. `plain`: `+0.054` from answering and `−0.014` from accuracy. Answers recovered by the penalty are less accurate.

**6.11.3 Masking capped completions under the coin flip (H1), and the logged mechanism statistic (H2).**
- **Setup.**
  - Every new run logs, for each training completion: length, truncation (TRL's rule), coin-flip reward, and the exact GRPO advantage. The logs are in `results/completion_log/<run>.jsonl`.
  - **Arm A** (`…_s<seed>_logged_pragya`): `mask_truncated_completions=False`, seeds 17–32.
  - **Arm B** (`…_s<seed>_masktrunc_pragya`): `mask_truncated_completions=True`, seeds 17–32. With masking, a capped completion is dropped from the loss, but its reward still enters the group mean and std.
  - About 34% of training completions hit the 1,024-token cap in both arms.
- **Hypothesis.** A seed's direction is set by the luck of the coin flips on capped completions: reinforcing a capped completion teaches the model not to stop. If so:
  - masking should remove most of the seed spread (H1)
  - in arm A, the advantage given to capped completions should predict the gain negatively (H2)

| Arm | Gains vs. `Base` (seeds 17–32) | Mean | SD |
| :--- | :--- | :---: | :---: |
| A, no mask | +0.027 −0.018 −0.015 +0.029 −0.016 +0.082 −0.012 −0.043 −0.027 +0.029 +0.056 −0.071 +0.073 +0.070 +0.023 −0.057 | +0.008 | 0.047 |
| B, masked | +0.052 +0.006 +0.074 +0.008 −0.015 +0.034 +0.024 +0.021 +0.032 +0.045 +0.053 −0.122 +0.054 +0.082 −0.028 −0.064 | +0.016 | 0.053 |

- **H1: not supported.**
  - Masked SD `0.053` (n=16) against unmasked SD `0.053` (n=32: seeds 0, 2–16 plus arm A). The SD ratio is `1.01`, with bootstrap 95% CI `[0.50, 1.48]`.
  - One-sided F-test $p = 0.53$; Brown–Forsythe one-sided $p = 0.26$.
- **H2: not supported, and the sign is wrong.**
  - S is the token-weighted mean advantage on truncated training completions.
  - corr(S, gain) = $+0.45$ against a predicted negative. One-sided $p = 0.96$; two-sided $p \approx 0.08$.
  - In arm B (the contrast), $r = +0.23$.
- **Exploratory (not pre-registered).** The token-weighted mean advantage over all completions (or over non-truncated completions in B) does not predict the gain either: $r = +0.38$ in A, $−0.14$ in B, and $−0.25$ in the easy cell.
- **The termination axis survives masking.** Gain vs. change in eval answer rate: $r = +0.99$ (A) and $+1.00$ (B). The answer rate varies as much across seeds in B (SD `0.080`) as in A (SD `0.072`).
- **Conclusion.**
  - The coin-flip seed variance runs along the termination axis, but its direction is *not* set by how capped completions were rewarded.
  - It must come from what the finished completions teach, in a way these summary statistics do not capture.
  - This is still open.

**6.11.4 Termination-only reward (supporting control).**
- `grpo_edge_termination_v2`: reward 0 if the completion hits the 1,024-token training cap, otherwise a coin flip (same RNG stream as arm A). No correctness signal. Seeds 17–20.
  - Capped completions can never be reinforced, so the direction lottery is removed.
- **Results.**
  - Gains `+0.111`, `+0.117`, `+0.113`, `+0.103`: mean **`+0.111`**, SD `0.006`, 95% interval `[+0.102, +0.120]`.
  - That is **78% of the `Edge v2` gain** (`+0.142`).
  - The answer rate rises by `+0.165` (Edge v2: `+0.197`). The training cap-hit rate fell to 26.8%, against 34% for the coin flip.
- **Caveats.**
  - This is close to known format-reward and length-penalty baselines.
  - "Finish within 1,024 tokens" is a stopping signal correlated with getting an answer, not a pure placebo.
  - It has only 4 seeds.
  - It supports the main claim: at 1.5B, most of what the true reward buys is terminating with an answer.

#### 6.12 Why Do Random Rewards Help Less at 1.5B? First Two Cells (Nov 20)
**Motivation.** Shao et al. and Chen et al. report weaker random-reward gains at 1.5B than at 7B. Proposed explanations include:
- Shao: clipping amplifies prior behaviours.
- Chen: random labels hurt less when the model is strong relative to its data.
- Model–task alignment.

None of these has been tested causally on a fixed model. Our recipe also differs from the 7B studies: 1 prompt × 8 rollouts per update, a single pass (the clip cannot fire), KL 0.01, and a 1,024-token training cap. *The 7B-recipe details (batch sizes, mini-batching) and Chen's 1.5B numbers come from external notes and have not been verified yet.*

**Planned 2×2:** {Edge prompts, Easy prompts} × {our recipe, large-batch / mini-batch recipe}.

**Easy prompts, our recipe.**
- `grpo_easy_random_v2`: coin-flip reward on `results/easy_train_v2.jsonl`, which is 221 sibling-free pool problems with `Base` 5–7/8, drawn in seed-1 order, with no overlap with Edge. It skews to lower MATH levels (Level 1–3: 129 problems against 88 for Edge).
- Seeds 17–24.
- **Gains:** +0.013, +0.050, −0.129, −0.087, −0.028, +0.016, +0.048, −0.205.
  - Mean **`−0.040`**, 95% interval `[−0.117, +0.036]`.
  - Easy minus Edge: `−0.052`, interval `[−0.123, +0.019]`.
- **Spread:** SD `0.092`, against `0.053` for Edge prompts (two-sided F-test $p = 0.03$).
- **Training:** 24.1% of training completions hit the cap, against 34% on Edge prompts.
- **Gain vs. change in answer rate:** $r = +1.00$. The answer rate moves by `−0.064` on average, with SD `0.150`.
- **Reading.**
  - Chen's model-strength account predicts easy > edge. That is not supported under our recipe.
  - Our termination account predicted a *smaller* spread. That is falsified: the spread is larger.
  - Easy prompts still move the model along the termination axis, with a random sign.

**`Qwen2.5-Math-7B` base on the same 150 problems** (`results/base7b_150.jsonl`, plain decoding, same settings):

| | 1.5B `Base` (PRAGYA) | 7B `Base` |
| :--- | :---: | :---: |
| pass@1 | 0.421 | 0.496 |
| Answer rate | 0.752 | 0.883 |
| 3,072-token cap hit | 23.8% | 10.7% |
| Mean tokens | 1,190 | 885 |

7B degenerates about half as often. The termination channel is smaller at 7B, but not absent, so on its own it does not explain the size effect.

**Not yet run: the right-hand column.** There are two options:
- **(A)** Off-policy mini-batches: 32 prompts × 8 rollouts per generation batch, split into 16 updates of 16 completions, KL 0. The same 200 prompts become 100 updates. This tests clipping under a realistic recipe.
- **(B)** A large per-update batch (for example 64 completions per update). This tests noise-swamping, but needs about 7 passes over the 221 prompts at lr $10^{-6}$, or a higher learning rate, at about 8× the compute per run.

**Status (Nov 20):** both options are on hold and superseded by Section 6.13. If revived, they should copy Shao et al.'s actual recipe:
- 64 prompts × 16 rollouts per batch, with 8 updates per batch
- lr $5 \times 10^{-7}$, constant
- KL 0, 3,072 tokens

#### 6.13 Shao et al.'s Released 7B Checkpoints: Inference-Only Analysis (Nov 20–21)
**Pre-registration:** `results/prereg_7b_checkpoints.md`, written before any checkpoint was evaluated. **Script:** `scripts/shao7b_analysis.py`. **Output:** `results/shao7b_analysis.json`.

**Models.** `Qwen2.5-Math-7B` Base plus four checkpoints from `stellalisy/rethink_rlvr_reproduce-<reward>-qwen2.5_math_7b-lr5e-7-kl0.00-step<k>`: random reward at steps 150 and 100, ground truth at step 150, and format at step 150.
- The author releases only 7B checkpoints (14 in all). There are none at 1.5B.
- The random-reward checkpoints stop at step 150, while the paper's curves run to step 300.
- All checkpoints are stored in bf16. So the optional weight-delta cosine was not run: at lr $5 \times 10^{-7}$, bf16 rounding swamps the deltas.

**Harnesses.** All use the full `MATH-500` (500 problems) and 3,072 tokens.

| Harness | Template | Decoding |
| :--- | :--- | :--- |
| `shaotmpl` (primary) | Shao's `qwen25-math-cot` | 64 samples, T 0.7 |
| `ours` | `qwen-boxed` | 64 samples, T 0.7 |
| `shaogreedy` | Shao's `qwen25-math-cot` | greedy |

**Random step 100 (all harnesses in, Nov 21):**
- answering share 25% (Shao template), 68% (ours)
- accuracy term below format: `−0.049 [−0.062, −0.036]`
- memorization: `ans40` b1 `+0.098 [+0.021, +0.171]`, ROUGE-L null
- pass@1 0.586, below maj@64 (0.776)

So step 100 matches step 150 on every measure.

**Q1. Reproduction.**
- Under the greedy harness, 7B Base scores **47.8%** pass@1 with **79.2%** of responses parsable. Shao et al. report 49.4% and 78.9%.

Gains over Base. Pass@1 is shown in brackets.

| Checkpoint | Greedy, Shao template | 64 samples, Shao template | 64 samples, our template | Reported (greedy, end of training) |
| :--- | :---: | :---: | :---: | :---: |
| Base | (0.478) | (0.408) | (0.505) | (0.494) |
| random step 150 | **+0.176** | **+0.202** | **+0.031** | +0.214 |
| random step 100 | +0.178 | +0.178 | +0.018 | — |
| ground truth step 150 | +0.244 | +0.311 | +0.215 | +0.291 |
| format step 150 | +0.186 | +0.250 | +0.139 | +0.138 |

- **The random-reward gain reproduces under Shao's template, and it has already plateaued by step 100.** Steps 100 and 150 give the same greedy score. So the shortfall against the reported +0.214 is small and is not explained by the step-150 cutoff.
- **The format checkpoint matches or beats the random checkpoint in every harness.**
- **Under our template the random gain almost vanishes: +0.031, against +0.139 for format and +0.215 for ground truth.**
  - Shao's template is a weak Base harness. Base scores 0.408 under it against 0.505 under ours, and hits the cap on 17.7% of samples against 11.0%.
  - Under our template, the random checkpoint does not terminate better than Base: 11.5% hit the cap against 11.0%. Format and ground truth bring the cap rate down to about 2%.
  - So random-reward training mostly repairs Base's behaviour *under the template it was trained with*.
  - The 7B random gain under our harness (+0.031, one checkpoint, no seed interval) is the same size as our 1.5B 32-seed mean (+0.011, interval `[−0.008, +0.030]`). The "works at 7B, not at 1.5B" contrast largely dissolves once the harness is held fixed. The recipe and compute still differ: about 190 GPU-hours per run against 0.4.

**Q2. Answering more often vs. answering better** (problem-stratified decomposition):

| Harness | Checkpoint | Total | From answering | From accuracy | Answering share |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Shao template, 64 samples | random step 150 | +0.202 | +0.054 | +0.148 | 27% |
| | ground truth step 150 | +0.311 | +0.063 | +0.248 | 20% |
| | format step 150 | +0.250 | +0.068 | +0.183 | 27% |
| Our template, 64 samples | random step 150 | +0.031 | +0.025 | +0.006 | 81% |
| | ground truth step 150 | +0.215 | +0.047 | +0.169 | 22% |
| | format step 150 | +0.139 | +0.051 | +0.088 | 37% |

- Under Shao's template, the random gain is *not* mainly termination (27%, below the pre-registered 75% threshold). Unlike at 1.5B, most of it is accuracy among answered samples.
- But the random checkpoint's accuracy term is **smaller** than the format checkpoint's: the difference is `−0.035`, 95% CI `[−0.047, −0.023]`.
- Pre-registered reading: random reward does nothing beyond format. It is a weaker version of the format effect.
- **Caveat:** "accuracy among answered samples" still contains answer-format errors, such as a wrong or extra `\boxed`, or a non-canonical form the grader rejects. So the accuracy term is not purely reasoning.

**Q3. Memorization-conditioned gains.** The probe is greedy continuation of 40/60/80% of each problem's text on 7B Base, with the corrected truncated exact-match metric.
- **7B memorizes more than 1.5B by this probe.**

  | Measure | 7B | 1.5B (re-run, same method) |
  | :--- | :---: | :---: |
  | Exact true tail at 60% | 17.0% | 9.8% |
  | Correct answer from 40% of the problem | 8.4% | 4.8% |
  | Median ROUGE-L | 0.57 | 0.49 |

  Wu et al.'s 54.6% at 60% used a different setup and is not reproduced by our probe.
- **The regression:** gain = b0 + b1·memorization + b2·Base pass rate + b3·(Base pass rate)², with a bootstrap over problems.

  | Memorization score | random step 150 | ground truth step 150 | format step 150 | random − format |
  | :--- | :---: | :---: | :---: | :---: |
  | ROUGE-L (primary) | −0.008 `[−0.101, +0.091]` | −0.107 `[−0.215, +0.002]` | −0.013 `[−0.123, +0.096]` | +0.005 `[−0.052, +0.062]` |
  | Exact tail at 60% | +0.018 `[−0.044, +0.079]` | −0.011 | +0.033 | −0.016 `[−0.048, +0.019]` |
  | Correct answer from 40% | **+0.114 `[+0.033, +0.192]`** (Holm p = 0.015) | +0.086 `[+0.010, +0.160]` | +0.114 `[+0.024, +0.202]` | −0.000 `[−0.031, +0.034]` |

  All entries are b1 under the Shao template with 64 samples.
- **P3a (memorization predicts the random gain): not supported on the primary score.** It is supported on one secondary score: problems Base can answer from 40% of the text gain about 11 points more.
- **P3b (specific to the random reward): not supported.** The format and ground-truth checkpoints gain just as much on those problems. Any reward that unlocks answering helps most where Base already "knows" the answer. Random reward does not single out memorized problems.
- Under our template, all random-reward slopes are null.

**Q4. Sharpening.**
- Base majority vote over 64 samples scores 0.776 (Shao template). The random checkpoint's pass@1 is **0.610**, below it by `−0.166 [−0.188, −0.143]`. Format reaches 0.658 and ground truth 0.719.
- Agreement with Base's majority answer rises from 0.537 to 0.691 under random, 0.725 under format and 0.783 under ground truth.
- On the 121 problems where Base's majority answer is *wrong*, random raises pass@1 from 0.063 to 0.134. Format reaches 0.146.
- So this is partly sharpening and partly fixing answers, with the same profile as format. Nothing is specific to random reward.

**Q5. Code reasoning, controlling for termination** (rate of ```` ```python ```` blocks):

| Harness | Measure | Base | random step 150 | ground truth step 150 | format step 150 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Shao template, 64 samples | all samples | 0.653 | 0.793 | 0.778 | 0.807 |
| | answered samples only | 0.757 | 0.808 | 0.784 | 0.808 |
| Shao template, greedy | answered samples only | 0.831 | 0.832 | 0.789 | 0.797 |
| Our template, 64 samples | answered samples only | 0.774 | 0.743 | 0.740 | 0.861 |

- Base's raw code rate (65–70%) matches Shao et al.'s 66.7%.
- About two-thirds of the raw rise disappears once only answered samples are counted. Under greedy decoding the rise is zero, and under our template it reverses.
- The residual +5 points (64-sample Shao template) is identical under the format reward.
- **Conclusion:** the rise in code reasoning under random reward is mostly a termination artifact. What remains is shared with format reward.

**Overall reading (single checkpoints, no seed variance).** At 7B, the random-reward gain:
- is real under Shao's harness
- has already plateaued by step 100
- is matched or exceeded by format reward on every measure
- does not single out memorized problems
- shows a code-reasoning rise that is not specific to random reward
- mostly disappears under a stronger Base harness

The 1.5B/7B contrast reported in the literature is largely an evaluation-harness effect plus a format effect.

*Superseded in part by Section 6.14:*
- With five templates, 7B Base is strongest **without** a template (0.565).
- Measured against that, random reward keeps a small but nonzero best-template gain (+0.055).

#### 6.14 Template Sweep, Transfer, Trajectory, and the 1.5B Template Test (Nov 21)
**Pre-registration:** `results/prereg_template_sweep.md`, with Amendments 1 and 2, all written before the corresponding results.

**Scripts:** `scripts/template_sweep.py` (7B) and `scripts/template_1p5b.py` (1.5B). **Outputs:** `results/template_sweep.json` and `results/template_1p5b.json`.

**Templates:**
- `ours` (`qwen-boxed`, our protocol since Oct 19 and essentially SimpleRL-Zoo's)
- `shaotmpl` (Qwen default, Shao's *training* template)
- `none` (raw problem text, Wu et al.)
- `sober` (Hochlehnert et al.'s prompt, verbatim, with Qwen's default system prompt auto-added)
- `fs4` (Qwen eval repo `cot` 4-shot; generation budget min(3,072, 4,096 − prompt length))

**Grading:**
- the last `\boxed{}`, else the text after the last "answer is"
- a hand-check of 60 samples found no answer taken from an invented follow-up problem, so no truncation rule was needed
- the 4-shot examples have zero overlap with `MATH-500`

**7B on the full `MATH-500`** (64 samples, pass@1):

| Model | ours | shaotmpl | none | sober | fs4 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base | 0.505 | 0.408 | **0.565** | 0.503 | 0.461 |
| random step 100 | 0.523 | 0.587 | 0.584 | 0.572 | 0.480 |
| random step 150 | 0.536 | 0.610 | 0.587 | 0.621 | 0.500 |
| format step 50 | 0.590 | 0.638 | 0.591 | 0.649 | 0.471 |
| format step 100 | 0.621 | 0.663 | 0.607 | 0.668 | 0.487 |
| format step 150 | 0.644 | 0.658 | 0.612 | 0.661 | 0.509 |
| incorrect step 150 | 0.701 | 0.700 | 0.629 | 0.690 | 0.524 |
| majority vote step 150 | 0.714 | 0.712 | 0.638 | 0.706 | 0.531 |
| ground truth step 50 | 0.692 | 0.691 | 0.620 | 0.687 | 0.495 |
| ground truth step 100 | 0.715 | 0.715 | 0.643 | 0.708 | 0.513 |
| ground truth step 150 | 0.720 | 0.719 | 0.652 | 0.712 | 0.529 |

**Q1. Best-template gain** (Chandak et al.'s question). The best template is chosen on one half of the problems and scored on the other half, over 1,000 splits.

| Model | Best-template gain over Base (Base's best template is `none`) |
| :--- | :---: |
| random step 150 | **+0.055** `[+0.030, +0.077]` |
| random step 100 | +0.017 `[+0.003, +0.040]` |
| format step 150 | +0.094 `[+0.073, +0.119]` |
| incorrect step 150 | +0.134 `[+0.111, +0.160]` |
| majority vote step 150 | +0.147 `[+0.123, +0.173]` |
| ground truth step 150 | +0.153 `[+0.128, +0.181]` |

- Against a Base prompted as well as these five templates allow, the random checkpoint's +0.20 under Shao's harness shrinks to **+0.055**, and to +0.017 at step 100.
- Every RL gain shrinks by about half. Ground truth goes from +0.311 to +0.153.
- Random is nonzero but the smallest of all rewards, below format.

**Q2. Transfer** (gain on a template / gain on the training template):

| Model | ours | none | sober | fs4 | mean |
| :--- | :---: | :---: | :---: | :---: | :---: |
| random step 150 | 0.15 | 0.11 | 0.58 | 0.20 | **0.26** |
| random step 100 | 0.10 | 0.11 | 0.38 | 0.11 | 0.17 |
| format step 150 | 0.55 | 0.19 | 0.63 | 0.20 | 0.39 |
| incorrect step 150 | 0.67 | 0.22 | 0.64 | 0.22 | 0.44 |
| majority vote step 150 | 0.69 | 0.24 | 0.67 | 0.23 | 0.46 |
| ground truth step 150 | 0.69 | 0.28 | 0.67 | 0.22 | **0.47** |

- **P2a supported.**
  - random − ground truth: `−0.21 [−0.23, −0.18]`
  - random − format: `−0.13 [−0.16, −0.11]`
- **P2b supported.** Ground truth gains on all 5 templates, every CI > 0.
- **P2c supported.** On 4 of 4 off-training templates, random's gain is below format's or its CI includes 0. On `fs4` the two are equal at the point estimate.
- **Even ground truth transfers poorly to the non-chat formats** (`none` 0.28, `fs4` 0.22). So "transfers whatever the prompt" holds only across chat templates.
- **Random's gain depends unusually on the training system prompt.**
  - Under `sober`, which keeps Shao's system prompt, random transfers 0.58.
  - Under `ours`, which replaces it, random transfers only 0.15, while format and ground truth keep 0.55–0.69.
- **Wu et al.'s critical case:** random step 150 under no template gains `+0.022 [+0.013, +0.030]`. That is a small positive, not a "noticeable" boost. Wu trained their own run, with a training template we have not checked.

**Q4. Trajectory.** The part of the gain specific to the training template is G_train minus the mean of the off-template G.

| Model | step 50 | step 100 | step 150 |
| :--- | :---: | :---: | :---: |
| format | +0.163 | +0.167 | +0.152 |
| ground truth | +0.168 | +0.171 | +0.166 |
| random | — | +0.147 | +0.149 |

- The template-specific part is **already complete by step 50 and flat afterwards**, and about the same size (+0.15 to +0.17) for every reward.
- What differs between rewards is the transferable remainder (the mean off-template gain):
  - random: +0.03 / +0.05
  - format: +0.07 / +0.09 / +0.10 (steps 50 / 100 / 150)
  - ground truth: +0.12 / +0.14 / +0.15
- `incorrect` and `majority_vote` behave like ground truth on every measure. Only random lacks a transferable component.

**Reading.**
- Every released checkpoint gains about +0.15 to +0.17 from adapting to Shao's template. That template handicaps Base by 10–16 points against Base's best.
- On top of that:
  - ground truth, incorrect and majority vote add a transferable +0.12 to +0.15
  - format adds +0.07 to +0.10
  - random adds +0.03 to +0.05
- The "random reward gives +21" headline is mostly the template-adaptation component that every reward shares.
- Shao's Fig. 19 agrees: random ends near 0.66–0.72 whatever template it was trained and evaluated with (`prereg_template_sweep.md`, A3).

**Q3. The 1.5B template test** (our recipe, coin flip, trained with Shao's template, 150 problems).
- **Base 1.5B by template:**
  - ours 0.422
  - shaotmpl 0.286
  - **none 0.525**
  - sober 0.376
  - fs4 0.373
- The go/no-go passed: under Shao's template, pass@1 is lower and the cap rate is higher (34.7% against 23.8%).

| Group (gain over 1.5B Base, same template) | ours | shaotmpl | none | sober | fs4 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Coin flip, Shao-template trained, seeds 17–32 (16 runs) | +0.002 | **+0.004 `[−0.016, +0.023]`** | −0.001 | −0.001 | +0.001 |
| True reward, Shao-template trained, seeds 17–18 | +0.101 | +0.227 | +0.001 | +0.103 | +0.004 |
| Coin flip, `qwen-boxed` trained, seeds 2–9 (cross-check) | −0.017 | −0.000 | +0.000 | −0.000 | +0.002 |
| True reward, `qwen-boxed` trained (`Edge v2` seeds 0 and 2) | +0.142 | +0.096 | +0.002 | +0.044 | +0.004 |

- **P3a not supported:** `+0.004 [−0.016, +0.023]`.
- **P3b not supported:** the paired difference from the `qwen-boxed` gain is `+0.001 [−0.014, +0.016]`.
- **Changing only the template does not reproduce the 7B random-reward effect at 1.5B with our recipe.**
  - Even under the template where Base is weakest (0.286, leaving the most room to repair), 16 coin-flip seeds average +0.004.
  - Their spread is SD 0.036, smaller than the 0.053 of our `qwen-boxed` runs.
  - True reward with the same template gains +0.227 there, so the template leaves plenty of room for gains and our recipe can produce them.
- **So at 1.5B, the missing random gain is not explained by the evaluation template.** What remains is model size or recipe: Shao's run used about 470× our compute, with 64 × 16 rollouts per batch and 8 updates per batch, and no KL penalty.
- **Without a template, no 1.5B GRPO run changes Base at all,** including the true reward (+0.001 to +0.004 under `none` and `fs4`).
  - This is not a loading error: the evals record the trained model path, and only 38–40% of samples are identical to Base under shared sampling seeds.
  - So our 1.5B true-reward gain (+0.142) lives entirely in chat-template mode.
  - Against 1.5B Base's best template (`none`, 0.525), `Edge v2` (0.564 under `ours`) gains only about +0.04.
  - Chandak et al.'s concern applies to our own baseline as well.

**Q5. MATH-Perturb Hard** (279 problems, all Level 5; design in A5). **Script:** `scripts/template_sweep.py --data mph`. **Output:** `results/template_sweep_mph.json`. Models: 7B Base, `random150`, `format150`, `gt150` (the others are not in the A5 design).

| Model | `ours` | `shaotmpl` (train) | `none` | `sober` | `fs4` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base | 0.225 | 0.202 | 0.282 | 0.258 | 0.149 |
| `random150` | 0.262 | 0.297 | 0.291 | 0.308 | 0.168 |
| `format150` | 0.307 | 0.310 | 0.291 | 0.312 | 0.178 |
| `gt150` | 0.362 | 0.368 | 0.330 | 0.365 | 0.183 |

Gain over Base under the same template, with bootstrap 95% CIs:

| Model | `ours` | `shaotmpl` | `none` | `sober` | `fs4` | Split-half best-template gain | Mean transfer ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `random150` | +0.037 | +0.095 | +0.010 `[−0.001, +0.020]` | +0.050 | +0.019 | **+0.025** `[+0.001, +0.053]` | 0.30 |
| `format150` | +0.082 | +0.108 | +0.009 `[−0.002, +0.020]` | +0.054 | +0.029 | +0.027 `[+0.006, +0.058]` | 0.40 |
| `gt150` | +0.137 | +0.166 | +0.048 | +0.107 | +0.034 | +0.084 `[+0.058, +0.117]` | 0.49 |

- Unless shown, every CI excludes 0.
- **P5 is supported on Hard.**
  - `gt150` gains with CI > 0 under all 5 templates; the smallest is `fs4`, +0.034 `[+0.026, +0.042]`.
  - `random150`'s best-template gain (+0.025) is below its `MATH-500` value (+0.055).
- **Transfer repeats `MATH-500` closely.** Mean ratios are random 0.30, format 0.40 and ground truth 0.49, against 0.26 / 0.39 / 0.47 on `MATH-500`. P2a: random − gt −0.19 `[−0.24, −0.14]`; random − format −0.10 `[−0.16, −0.04]`. P2b and P2c (4/4) also hold.
- **On perturbed problems, random and format end up level once Base gets its best template** (+0.025 vs +0.027). Ground truth keeps about three times as much (+0.084).
- Base is again best with no template (0.282). Wu's case: `random150` under `none` gains +0.010 `[−0.001, +0.020]`, so it is no longer distinguishable from 0.
- The template-specific part is smaller here (format +0.065, gt +0.085, against about +0.16 on `MATH-500`), because Shao's template costs Base less on these problems: 0.202 vs 0.282 without a template, compared with 0.408 vs 0.565 on `MATH-500`.

**Q5. MATH-Perturb Simple** (279 problems). **Output:** `results/template_sweep_mps.json`.

| Model | `ours` | `shaotmpl` (train) | `none` | `sober` | `fs4` | Split-half best-template gain | Mean transfer ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base pass@1 | 0.414 | 0.375 | 0.494 | 0.478 | 0.322 | – | – |
| `random150` gain | +0.037 | +0.145 | +0.021 | +0.060 | +0.030 | **+0.044** `[+0.011, +0.074]` | 0.25 |
| `format150` gain | +0.136 | +0.192 | +0.029 | +0.092 | +0.046 | +0.074 `[+0.048, +0.105]` | 0.39 |
| `gt150` gain | +0.214 | +0.251 | +0.068 | +0.152 | +0.055 | +0.132 `[+0.104, +0.172]` | 0.49 |

- All per-template gains have CIs excluding 0. P2a–c hold again.
- Wu's case: `random150` under `none` gains +0.021 `[+0.009, +0.032]`.

**Q5 summary across the three benchmarks:**

| | `MATH-500` | MATH-P-Simple | MATH-P-Hard |
| :--- | :---: | :---: | :---: |
| Best-template gain, random / format / gt | +0.055 / +0.094 / +0.153 | +0.044 / +0.074 / +0.132 | +0.025 / +0.027 / +0.084 |
| Mean transfer ratio, random / format / gt | 0.26 / 0.39 / 0.47 | 0.25 / 0.39 / 0.49 | 0.30 / 0.40 / 0.49 |

- The transfer ratios are nearly identical across the three benchmarks. The size of each gain falls with difficulty and perturbation, but the share that transfers does not.
- The ordering random < format < gt holds everywhere. On Hard, random and format are level.

#### 6.15 Positioning, Sanity Checks, Template Gating, and Shao's Recipe at 1.5B (Nov 21–)
**Pre-registration:** `results/prereg_gating_recipe.md` (steps 3–4), written before any gating pass or recipe run.

**Nearest prior work** (read 2026-11-21):
- **Lyu, "Same Answer, New Box"** (arXiv 2610.20639).
  - Out-of-domain *multiple-choice* gains of 7 released base→RL pairs (SimpleRL-Zoo/Zero, Open-Reasoner-Zero), scored twice on the same outputs with the harness extractor and with a fixed extractor.
  - About 82% (CI 77–87%) of the reported out-of-domain gain is answer *extraction format*.
  - In-domain `MATH-500`: the format share is "close to zero" with box-reading extractors, because 96–97% of both models' outputs are boxed.
  - It varies the extractor and two near-identical prompts. It does not vary the input template (no template, few-shot, other system prompts), does not study spurious or random rewards or Shao's checkpoints, and has no training trajectory.
- **Chen et al., "Rethinking RL Evaluation"** (arXiv 2510.10541, ACL Findings 2026).
  - RL trained on the train split scores about the same as RL trained on the test split (Oracle Performance Gap ≈ 0).
  - Difficulty, distribution and counterfactual stress tests, with a counterfactual drop of 74.8 → 41.2 at 7B.
  - Correctness reward only, and no variation of the prompt template.
- **Chandak, Goel & Prabhu (2025)**, [LessWrong](https://www.lesswrong.com/posts/p8rcMDRwEGeFAzCQS/incorrect-baseline-evaluations-call-into-question-recent-llm), with the full write-up on Notion.
  - Corrects only the *base* number (MATH-500 64.3, from Sober) and compares it with reported RL numbers. RL checkpoints are not re-evaluated, since none were released at the time.
  - Neel Nanda's comment poses exactly our question: "a better eval harness adding a flat 15% to everything, or only doing so before spurious training".
- **Our contribution against these:**
  - an *in-domain* split of released checkpoints' gains into a template-specific part and a transferable part
  - compared across six reward types, along the training trajectory and on perturbed problems
  - Lyu's extractor effect is near zero on boxed math, so our split is not the same effect.
- Brief novelty search for step 3 (template-gated updates) found nothing direct. Nearest: token-level KL after RLVR ("Sparse but Critical", arXiv 2603.22446, without varying the prompt format) and template toggling as a method (arXiv 2609.25021, base vs instruct).

**Sanity check 2a: are Shao's "incorrect" labels really incorrect?** **Script:** `scripts/incorrect_label_check.py`. **Output:** `results/incorrect_label_check.json`. Shao's grader is copied verbatim to `third_party/shao_grader/`, and the label files to `data/shao_labels/`.
- **Construction** (`relabel_data_based_on_mv_labels.py`): the label is 7B Base's majority-vote answer over 64 samples. A problem is kept only if that answer fails `grade_answer(label, gt)`. This leaves 15,267 of 39,120 DeepScaleR problems (39%).
- **Training reward:** `grade_answer(extract(output), label)`, the same grader with its arguments in the other order.
- **Result:** the training reward would pay an output that boxes the true answer on **0.4%** of incorrect-set problems (0.3% for the 1.5B set). The label is equivalent to the true answer under our lenient grader on 1.2%, mostly unreduced fractions or unevaluated expressions, for example `\frac{9}{66}` vs `\frac{3}{22}`, or `37^2` vs `1369`.
- **So the "answer extractor issue" is about 1% and cannot explain why incorrect-label reward transfers like ground truth.**
- **Structural point:** the incorrect-label reward pays for reproducing Base's own (wrong) modal answer on hard problems. It is a self-consistency reward, close to majority vote, and those two behave alike in Section 6.14 (transfer about 0.45, best-template gains +0.134 and +0.147). What needs explaining is that self-consistency rewards transfer as well as ground truth.

**Sanity check 2b: is the 1.5B no-template null real?** **Script:** `scripts/notemplate_null_check.py`. **Output:** `results/notemplate_null_check.json`. 150 problems, 64 samples.

| Model, under `none` | pass@1 lenient / boxed | answer rate | boxed rate | cap rate | tokens | code rate | mean \|problem change\| | identical text |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base | 0.525 / 0.523 | 0.894 | 0.890 | 0.017 | 635 | 0.776 | – | – |
| `Edge v2` s0 | 0.528 / 0.526 | 0.896 | 0.893 | 0.018 | 634 | 0.778 | 0.024 | 0.381 |
| `Edge v2` s2 | 0.526 / 0.524 | 0.893 | 0.889 | 0.018 | 637 | 0.773 | 0.021 | 0.396 |
| `Edge v2` s17 (Shao template) | 0.526 / 0.524 | 0.898 | 0.894 | 0.020 | 636 | 0.787 | 0.026 | 0.395 |
| `Edge v2` s18 (Shao template) | 0.527 / 0.525 | 0.900 | 0.896 | 0.016 | 632 | 0.784 | 0.024 | 0.390 |

- **The null is real, not a grading artifact.**
  - Lenient and boxed-only grading agree to 0.002.
  - Every behavioural statistic matches Base.
  - The per-problem changes (0.021–0.026) are below the 64-vs-64 sampling-noise floor of 0.041, which is lower still under shared sampling seeds.
- **The contrast is in how much the text changes.** Under `none`, 38–40% of samples are identical to Base's. Under `ours`, 13–16%, and the per-problem change is 0.11–0.15. Under `shaotmpl`, 6–20%, with change 0.09–0.25.
- So without the template, the trained model's sampling distribution stays close to Base's. This motivated step 3.

**Step 3: where does the update act?** (G1–G3). **Script:** `scripts/gating_kl.py` (`pragya_gating.pbs`). **Output:** `results/gating_kl.json` (raw: `gating_kl_<size>_raw.json`).
- **Method:** identical token sequences (Base's sample 0 under `ours` = "fixed" text, or Base's sample under each format = "own"; first 1,024 response tokens) are teacher-forced through the trained model and Base under 6 formats (`ours`, `shaotmpl`, `sober`, `chat-nosys`, `none`, `fs4`).
- **Measures:** K = mean per-token KL(trained ‖ Base) on response tokens; A(l) = relative hidden-state change by layer. 150 problems.
- **Wording:** "context-dependent update", not "gated", until the switch is located (Amendment 1).

| Size | Pair | Trained with | K train fmt | K `none` | Ratio, fixed text `[95% CI]` | Ratio, own text | G1 (> 2×) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1.5B | true reward s0 | `ours` | 0.0028 | 0.0002 | 15.0 `[12.5, 17.5]` | 18.9 | pass |
| 1.5B | true reward s2 | `ours` | 0.0023 | 0.0002 | 12.4 `[10.5, 14.5]` | 16.1 | pass |
| 1.5B | true reward s17 | `shaotmpl` | 0.0040 | 0.0002 | 18.6 `[15.2, 22.7]` | 27.1 | pass |
| 1.5B | coin flip s2 | `ours` | 0.0005 | 0.0002 | 3.0 `[2.6, 3.5]` | 3.4 | pass |
| 1.5B | coin flip s17 | `shaotmpl` | 0.0004 | 0.0002 | 2.6 `[2.3, 3.1]` | 3.2 | pass |
| 7B | `random150` | `shaotmpl` | 0.031 | 0.024 | **1.32** `[1.23, 1.45]` | 1.31 | **fail** |
| 7B | `format150` | `shaotmpl` | 0.052 | 0.017 | 3.05 `[2.37, 3.90]` | 3.03 | pass |
| 7B | `gt150` | `shaotmpl` | 0.059 | 0.025 | 2.35 `[1.90, 2.91]` | 2.37 | pass |

- **At 1.5B the true-reward update acts mainly in the training context.**
  - The ordering is the training template, then the other chat templates, then `none` ≈ `fs4`.
  - Trained and Base hidden states separate from about layer 12 onwards in the training format. Without a template they stay close (for example L20: 0.022 vs 0.012 for s0; 0.034 vs 0.013 for s17).
  - The coin-flip update is spread much more evenly (about 3×).
- **At 7B it is different.**
  - Shao's updates are 10–100× larger in KL in every format.
  - The random checkpoint changes the no-template distribution almost as much as under its training template (1.32×), yet its no-template score moves only +0.022.
  - **G3 fails:** Spearman(K_t / K_train, transfer ratio) = +0.07 over 12 points.
  - So at 7B, the low transfer of random's gain is not explained by *where* the update acts, but by *what* it does.
- **Anomaly to check:** at 7B, the relative hidden-state change at the final layer is 0.7–0.9 in every format, against 0.03–0.05 at 1.5B, while the KL is only 0.02–0.06. Checked: `model.norm.weight` is unchanged (`random150` vs Base), and other tensors move by a relative 3–5×10⁻⁴ (about 16% of bf16 entries differ). So it is not a broken export. Possibly a few very large activation dimensions dominate the norm. Open; the KL results do not depend on it.

**Amendment 1** (`prereg_gating_recipe.md`, written after the results above and before the controls):
- C1: a random update with the same norm as the real one, in every weight tensor
- C2: Base's entropy in each format
- C3: template pieces (system turn, chat markers, boxed instruction) switched on and off
- C4: mixed-template training (true reward, `mixed:qwen-boxed+none+qwen-fewshot4`, seeds 17–20, with predictions M1 and M2)
- C5: sharpening vs correction (P7)
- Step-4 check: Shao's code builds prompts with the tokenizer's default system prompt, which is identical at 1.5B and 7B. So training is under `qwen25-math-cot` at both sizes.

**C5. Sharpening vs correction** (7B, `MATH-500`). **Script:** `scripts/sharpen_correct.py`. **Output:** `results/sharpen_correct.json`.
- Base's majority answer (64 samples) is right on 366–390 of 500 problems, depending on the template.
- The table gives the share of each checkpoint's gain that comes from problems where Base's majority is *wrong* (BW):

| Template | majority | incorrect | ground truth | format | random |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `shaotmpl` (train) | 0.06 | 0.05 | 0.07 | 0.04 | 0.05 |
| `ours` | 0.04 | 0.03 | 0.04 | 0.01 | −0.01 |
| `none` | 0.00 | 0.00 | 0.04 | −0.02 | −0.02 |
| `sober` | 0.17 | 0.17 | 0.16 | 0.19 | 0.14 |
| `fs4` | 0.11 | 0.07 | 0.10 | 0.11 | 0.06 |

- **Every reward, ground truth included, gains mostly on problems where Base's majority answer is already right.** That is sharpening.
  - Under the training template, the BW contribution is +0.021 for ground truth, against +0.018 for majority vote and +0.016 for incorrect labels.
- **P7 (self-consistency BW contribution < ground truth's):**
  - majority vote: −0.003 `[−0.007, +0.001]` (train) and −0.001 `[−0.002, +0.000]` (off-template mean). **Not supported.**
  - incorrect labels: −0.005 `[−0.009, −0.000]` and −0.003 `[−0.005, −0.001]`. Supported, but tiny.
- **Reading:** "transfers as well as ground truth" does not hide two mechanisms. On `MATH-500` at 7B, ground truth is itself mostly sharpening toward Base's modal answer, which is correct on about 77% of problems, so self-consistency rewards can match it. The only measurable correction advantage of ground truth is about half a point.

**Controls C1–C3** (Amendment 1). **Script:** `scripts/gating_controls.py`. **Output:** `results/gating_controls.json`.

*C2, Base entropy per token, fixed text:*
- 1.5B: `ours` 0.213, `shaotmpl` 0.221, `sober` 0.224, `chat-nosys` 0.228, `none` 0.214, `fs4` 0.253
- 7B: `ours` 0.175, `shaotmpl` 0.185, `none` 0.172, `fs4` 0.217
- **Base is equally uncertain with and without the template, so the KL ratios are not an entropy effect.** K/H shows the same pattern as K: for 1.5B `edge_v2_s0`, `ours` 0.0133 against `none` 0.0009.

*C1, norm-matched random update* (a Gaussian direction with the per-tensor Frobenius norm of the true update):

| Pair | Trained ratio (train / `none`) | Random, scale 1: ratio | Trained / random `[CI]` | Random, KL-matched scale: ratio | Trained / random `[CI]` | C1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1.5B true reward s0 | 15.0 | 0.92 | 16.3 `[12.8, 20.4]` | 1.62 (×128) | 9.2 `[7.8, 10.6]` | pass, pass |
| 1.5B true reward s17 (Shao template) | 18.6 | 0.93 | 19.9 `[16.7, 23.9]` | 1.83 (×128) | 10.2 `[7.9, 13.2]` | pass, pass |
| 1.5B coin flip s2 | 3.0 | 0.93 | 3.2 `[2.6, 4.0]` | 1.17 (×32) | 2.6 `[2.3, 2.9]` | pass, pass |
| 7B `gt150` | 2.35 | 0.80 | 2.9 `[2.3, 3.9]` | 1.24 (×256) | 1.9 `[1.4, 2.6]` | pass, **fail** |
| 7B `random150` | 1.32 | 0.87 | 1.5 `[1.3, 1.8]` | 2.79 (×128) | **0.48** `[0.37, 0.62]` | **fail, fail** |

- **At 1.5B the context-dependence belongs to the learned update.**
  - A random update of the same norm changes every format equally (ratio about 0.9), and a scaled-up one only slightly favours chat formats (1.6–1.8).
  - Outside the training context, the true-reward update is about as weak as a random update of the same norm: K_none ≈ 2×10⁻⁴ against 1.4–1.5×10⁻⁴.
  - A random direction needs about 128× the norm to match the learned update's KL in the training context.
- **At 7B, `random150` is less context-dependent than a random perturbation of the same KL.** `gt150` is only marginally more.

*C3, which part of the template switches the update on* (fixed text; share of K_full − K_none recovered):

| Pair (training template) | system turn only | markers only | instruction only | markers + instruction | markers + system turn | all |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1.5B true reward s0 (`ours`) | 0.01 | 0.14 | 0.03 | 0.36 | **0.71** | 1.00 |
| 1.5B true reward s2 (`ours`) | −0.00 | 0.08 | 0.01 | 0.21 | **0.73** | 1.00 |
| 1.5B coin flip s2 (`ours`) | −0.01 | 0.21 | 0.03 | 0.23 | **1.00** | 1.00 |
| 1.5B true reward s17 (`shaotmpl`: instruction is the system turn) | 0.02 | 0.26 | – | – | **1.00** | 1.00 |
| 7B `gt150` (`shaotmpl`) | 0.02 | 0.44 | – | – | **1.00** | 1.00 |
| 7B `random150` (`shaotmpl`) | 0.00 | 0.34 | – | – | **1.00** | 1.00 |

- **The switch is the training system prompt inside the chat markers.**
  - Neither part alone works: the system text as plain text recovers about 0, and the markers alone recover 0.1–0.4.
  - Together they recover 71–100%. For the `ours`-trained true-reward runs, the boxed instruction adds the remaining ~28%.
  - The system *content* matters too. A model trained under one system prompt shows about a third of its KL under another (s0 under `shaotmpl`: 0.0011 vs 0.0028; s17 under `ours`: 0.0012 vs 0.0040).
  - This matches the 7B transfer pattern, where random kept 0.58 of its gain under `sober` (same system prompt) against 0.15 under `ours`.
- **Layer profiles follow K.** With markers and system turn present, the trained−Base hidden-state difference grows from about layer 12 (1.5B s17: L20 0.034 with both, 0.014 with the system text alone, 0.013 with neither).
- The 7B C3 holds the same way, but its no-template K is already large (0.022–0.024).

**Reading of step 3 with controls:**
- At 1.5B, the RLVR update is context-dependent in a way a random update is not, and its switch is the training system turn inside the chat markers.
- At 7B the update reaches every format. For random reward it is no more context-dependent than noise of the same size, so its low transfer reflects what it does, not where.

**C4 mixed-template training** (Nov 22). True reward, template drawn per problem from {qwen-boxed, none, qwen-fewshot4}. Seeds 17–20, 221 problems, roughly a third per template (counts in the PBS logs). Runs: `ckpts/grpo_edge_v2_s{17..20}_mixed_pragya`.

| Template | Gain (4 seeds) |
|---|---|
| ours | +0.104 [+0.100, +0.107] |
| shaotmpl | +0.044 |
| none | **+0.000 [−0.004, +0.005]** |
| sober | +0.025 |
| fs4 | +0.024 |

- **M1 (none-gain > +0.02): not supported.**
- **M2 (K_ours/K_none < 3): not supported.** Ratio 4.1–5.1 on fixed text, 4.6–6.0 on own text, down from 12–19. It falls because K_ours shrinks (6.5–8.9 vs 22.6–28.4 ×1e-4). K_none stays at 1.4–1.8 ×1e-4, the same as in the coin-flip and single-template runs.
- Few-shot training does register: own-text fs4 KL is 5.2–8.1 ×1e-4, up from 3.1–3.6 in the single-template runs.
- **Pre-registered reading:** the 1.5B no-template null is about the format, not the training context.
- **Exploratory (not pre-registered):**
  - Base 1.5B is best with no template: 0.525, vs ours 0.422, sober 0.375, fs4 0.371, shaotmpl 0.286.
  - Trained levels: true reward under ours 0.564; Shao-template-trained 0.513 (shaotmpl) / 0.523 (ours); mixed 0.526 (ours).
  - So training mostly lifts chat formats to Base's no-template level.
  - Zero-variance 8-sample GRPO groups (from Base's 64 samples): 44% under none vs 29% under ours. That is less signal, not none, so it explains part of the null at most.
  - Untested next diagnostic: per-template training reward, which needs completions logging.

**Amendment 2** (Nov 22, ~02:30; `results/prereg_gating_recipe.md`). Pre-registered before its results:
- R1: recipe-vs-size prediction for the KL ratio
- R2: fp32 check
- R3: template cost
- R4: 7B random update without a template
- R5: final-layer anomaly

**bf16 finding:**
- 1.5B checkpoints are fp32, but every eval (vLLM) and KL pass ran in bf16.
- After the cast, the update keeps 46% of its norm, only 6% of weights differ from Base, and the cosine with the fp32 update is 0.35 (`edge_v2_s0`, `edge_v2_s17_shaot`).
- All 1.5B numbers are therefore consistent with each other, but they describe the bf16-rounded model.
- 7B checkpoints are released in bf16, so this does not apply there.
- `col864_eval/generate.py` now accepts `COL864_DTYPE` (opt-in; default unchanged).

**R3. Template cost** (`scripts/template_cost.py` → `results/template_cost.json`)
- Split-half design: gain uses Base samples 32–63, cost uses 0–31.

| Group | Spearman(gain, cost) | H2: coef none vs fs4 |
|---|---|---|
| 1.5B ours-trained s0, s2 | +0.52 [+0.38, +0.64] | +0.50 vs +0.26, diff +0.24 [+0.10, +0.40] |
| 1.5B Shao-trained s17, s18 | +0.81 [+0.73, +0.86] | +0.77 vs +0.57, diff +0.20 [+0.10, +0.30] |
| 1.5B mixed s17–20 (ours) | +0.47 [+0.33, +0.59] | diff +0.15 [+0.03, +0.28] |
| 7B (s = template-specific part) | +0.53 (random) to +0.64 (majority) | n/a |

- H1 and H2 are supported everywhere.
- 1.5B binned (ours-trained), cost bins −0.08 / 0 / +0.06 / +0.18 / +0.36 → gain +0.07 / +0.04 / +0.11 / +0.16 / +0.28.
- 1.5B Shao-trained, top bin: cost +0.68 → gain +0.56.
- Trained (train template) vs Base (none) per problem: slope 0.90–0.97, intercept +0.04 to +0.06, r 0.95.
- **Exploratory (not pre-registered):**
  - **Distance to Base(none):** training shrinks mean |p_train − p_Base,none| from 0.135 to 0.081 (ours-trained) and from 0.250 to 0.082 (Shao-trained); r rises from 0.66 to 0.95. Coin flip (s2–9) does not: 0.135 → 0.146.
  - **Specificity to none is not general.** Replacing none with other formats, Base under sober and ours predicts the gain as well or better for Shao-trained 1.5B and for all 7B checkpoints. none is the best predictor only for the ours-trained 1.5B runs.
  - **IV check for measurement error** (three-way split, Base-train third A instrumented by third B, gain on third C): reliability 0.90–0.93, and the coefficients barely move. For example, 1.5B Shao-trained: none +0.76, ours +0.90, sober +1.10, fs4 +0.56. 7B gt150: none +0.84, ours +0.95, sober +0.94, fs4 +0.60.
  - **Reading:** per problem, RL closes the gap between the training template and Base's other good prompts (coefficients about 0.75–1.1). "Recovering the no-template level" is the special case for 1.5B ours-trained runs.

**R4. 7B random update without a template** (`scripts/random7b_none.py` → `results/random7b_none.json`)

| Model, no template | pass@1 | Answer entropy (bits) | Agree with Base majority | Majority right | Tokens | Truncation | Code |
|---|---|---|---|---|---|---|---|
| Base | 0.565 | 1.61 | 0.646 | 0.778 | 717 | 0.033 | 0.77 |
| random150 | 0.587 | 1.38 | 0.671 | 0.756 | 707 | 0.031 | 0.74 |
| format150 | 0.612 | 1.25 | 0.703 | 0.752 | 573 | 0.004 | 0.76 |
| gt150 | 0.652 | 1.00 | 0.740 | 0.782 | 647 | 0.015 | 0.71 |

- Random sharpens toward Base's answers (entropy −0.23 bits), with no change in length, termination or style, and majority accuracy does not improve.
- Every reward flips about 50 majority answers, with similar splits, probably mostly sampling noise.
- Under shaotmpl, random's change is termination: truncation 0.177 → 0.057 and tokens 1130 → 805.

**Amendment 3** (Nov 22, ~03:30; `results/prereg_gating_recipe.md`). Pre-registered:
- R2b: C1 in fp32
- the precision reporting rule (report both; bf16 = deployed)
- the OLMo-2-1B gate, design and predictions O1–O5

**bf16 survival** (`results/bf16_survival.txt`):
- Learned and norm-matched Gaussian updates round identically: norm kept 0.42–0.47, cosine 0.32–0.35, 5–6% of weights changed.
- At the bf16 KL-matched scale (×128, ×32 for coin flip) the random direction survives intact (cosine 0.97–1.00).
- So the bf16 C1 did not handicap the random baseline. If anything it handicapped the learned update.

**OLMo-2-0425-1B:**
- Base weights fp32, untied, no chat template, no automatic BOS. The tags `<|user|>` etc. are plain text.
- Templates `olmo-native` / `olmo-raw` / `olmo-none` / `olmo-fewshot4` were added to `col864_eval/prompts.py`, with eval stops on a new turn.
- `COL864_BASE` env override added to `run_grpo.py` and `phase_bc_nov3.py` (default Qwen).
- Gate job 195035 (`scripts/pragya_olmo_gate.pbs`, `scripts/olmo_gate.py` → `results/olmo_gate.json`).

**R2 and R5 jobs:**
- 195020: fp32 evals
- 195030: C1 in fp32 (`gating_controls`, size `1p5b_fp32`; runs after 195021)
- 195021: fp32 KL, size `1p5b_fp32`
- 195022/195023: `scripts/final_layer_check.py` at 1.5B and 7B

**Shao recipe at 1.5B:**
- The smoke test (job 194631) crashed at vLLM engine creation: `ValueError: invalid literal for int() ... 'GPU-<uuid>'`. PBS sets `CUDA_VISIBLE_DEVICES` to UUIDs.
- Fix in `scripts/pragya_shao_recipe.pbs`: remap to `0..n-1` (the job cgroup exposes only its GPUs). Backup in `logs/pragya_shao_recipe.pbs.bak_uuid`; crash logs in `logs/shao15_random_s1.crash_uuid.*`.

**Running:**
- Shao recipe runs random_s1 (194856), random_s2 (194857) and gt_s1 (194858).
- random_s1 has been training since Nov 22 01:29 at about 350 s per rollout step, so step 150 is about 15 h away.
- At 01:51, random_s2 and gt_s1 were queued for lack of free 4-GPU nodes. Scheduler start estimates: Nov 22 13:40 and 20:12.
- Expected full result: Nov 23, midday to evening.
- Steps count rollout batches, as in Shao's code (`consumed_samples = steps × rollout_batch_size`).
- The recipe checkpoints are added to C1 and C3 in `gating_controls.py` (size `1p5b_shaorec`).
- After the runs:
  - the decision rule (`template_1p5b.py`)
  - `gating_kl` and `gating_controls` on `1p5b_shaorec`

Shao's code is cloned to `~/ext/Spurious_Rewards`, with conda env `spurious` (transformers 4.48.3, peft 0.14.0 and datasets 3.3.2 pinned).

**Results, Nov 22 ~05:00** (Amendments 3–4):

*OLMo gate: FAIL* (`results/olmo_gate.json`).

| Template | Base pass@1 | Answered | Capped |
|---|---|---|---|
| `olmo-native` | 0.025 | 0.52 | 0.19 |
| `olmo-raw` | 0.038 | 0.79 | 0.17 |
| `olmo-none` | 0.015 | 0.41 | 0.29 |
| `olmo-fewshot4` | 0.044 | 0.84 | 0.09 |

- Pool: 1,000 scored (983 sibling-free), pass@1 0.018. Histogram {0: 871, 1: 88, 2: 18, 3: 5, 4: 1}, so 111 problems at 1–3/8 (needs ≥ 150).
- No Hugging Face token on the cluster, so Llama-3.2-3B (gated) is not accessible. Step 5 is dropped and "Qwen only" goes in the Limitations.

*bf16 KL floor (Amendment 4).*
- In bf16, a norm-matched Gaussian gives K ≈ 1.4e-4 for every pair whatever its norm. In fp32: 1.5–2.7e-7, scaling with norm.
- So every bf16 1.5B K_none (1.4–1.8e-4) sat at an arithmetic floor.

*R2, KL part: HOLDS* (fp32 ratio > 5 for both true-reward pairs). Fixed text, K_train / K_none:

| Pair | fp32 K_train | fp32 K_none | fp32 ratio | bf16 ratio |
|---|---|---|---|---|
| `edge_v2_s0` | 1.83e-2 | 1.0e-3 | 17.9 [13.8, 22.3] | 15.0 |
| `edge_v2_s17_shaot` | 2.91e-2 | 0.9e-3 | 31.0 [23.8, 39.6] | 18.6 |
| `coin_s2` | 6.5e-3 | 0.4e-3 | 15.9 [13.4, 19.0] | 3.0 |

- Own text, fp32: 65 / 89 / 41.
- The fp32 update is about 6× larger in KL than the bf16-rounded one (rounding keeps cosine 0.35).
- The coin-flip update is as context-dependent as true reward in fp32. It is only smaller (about 1/3 of the KL). The bf16 "about 3×, spread evenly" was the floor.
- The R2 accuracy part waits on 195020.

*R2b, C1 in fp32: PASS for all three* (`results/gating_controls.json`, `1p5b_fp32`).

| Pair | Random ratio, scale 1 | Random ratio, scale 256 | Trained ÷ random (bf16) |
|---|---|---|---|
| `edge_v2_s0` | 1.82 | 1.48 | 9.8 / 12.1 (16.3 / 9.2) |
| `edge_v2_s17_shaot` | 2.00 | 1.53 | 15.5 / 20.2 (19.9 / 10.2) |
| `coin_s2` | 1.75 | 1.46 | 9.1 / 10.9 (3.2 / 2.6) |

- Scale 256 is within 2× of the trained K.
- The true-reward conclusion is the same in both precisions. The coin-flip margin is about 4× larger in fp32.

*R5, final layer* (`results/final_layer_check_{7b,1p5b}.json`, 40 problems).
- 7B, A_agg:
  - L−2: 0.16–0.23
  - pre-norm final-layer output: 0.64–0.77
  - post-norm: 0.75–0.93
- Pre-norm: one dimension (2570, mean |h| ≈ 1000 vs median 9) holds 55% of Base's ‖h‖² and 68–73% of ‖Δh‖². Removing the top 16 dims lowers A to 0.38–0.51.
- Post-norm: the top dim holds only 20% of ‖h‖² and 40% of ‖Δh‖². Removing the top 16 still leaves 0.62–0.77.
- So the jump is not a few-dimensions artifact. The last decoder layer really changes the representation.
  - It is almost the same for random and gt and with or without the template (random none 0.75 / shaot 0.80; gt none 0.76 / shaot 0.93).
  - The centred logit vector changes by 59–76%, yet K is only 0.024–0.045. The change mostly moves logits of improbable tokens.
- 1.5B: A at most 0.05 at every site, with no top-dim effect.

*Amendment 4 KL results* (195086 `1p5b_bf16w`, 195087 `1p5b_fp32_more`; fixed text, K_train / K_none).

*Floor prediction: holds.* With bf16-rounded weights in fp32 arithmetic, K_none = 4.9e-6 to 5.1e-5 for all 4 pairs (< 1.4e-4). So the floor comes from bf16 arithmetic, not from the rounded weights. K under the training template is unchanged by the arithmetic (e.g. `edge_v2_s0` 2.84e-3 bf16 vs 2.67e-3 bf16w).

| Pair | bf16 | bf16w (deployed, no floor) | fp32 |
|---|---|---|---|
| `edge_v2_s0` | 15.0 | 76 [63, 93] | 17.9 |
| `edge_v2_s17_shaot` | 18.6 | 65 [49, 89] | 31.0 |
| `coin_s2` | 3.0 | 35 [27, 46] | 15.9 |
| `coin_s17_shaot` | 2.6 | 45 [37, 55] | 24.7 [19.9, 30.3] |
| mixed s17 | 4.7 | — | 23.4 [18.4, 29.1] |
| mixed s18 | 5.1 | — | 15.3 [11.1, 19.7] |

- **Coin flip:** as context-dependent as true reward once the floor is removed. In KL it is about 1/3 of true reward in fp32 and about 1/7 for the deployed weights.
- **C4 / M2, revised:** in fp32, mixed-template training does not lower the ratio at all (15–23 vs 18 single-template).
  - K_none is 3.8–6.6e-4, below the single-template run's 1.0e-3.
  - Own-text fs4 KL is 7–14e-3 vs 0.5e-3.
  - So the update follows the trained few-shot context but still not the bare one. The "ratio fell to 4–6 because K_ours shrank" reading was a floor artifact.
- **R1 guard in the primary bf16w condition:** `coin_s17_shaot` K_shaotmpl = 2.23e-4 (fp32: 3.94e-3).

*R2, accuracy part: HOLDS* (195020; vLLM in fp32, 64 samples, lenient grading, 150 problems; paired bootstrap).

| Run, template | bf16 gain | fp32 gain |
|---|---|---|
| `edge_v2_s0`, ours | +0.143 [+0.120, +0.167] | +0.194 [+0.164, +0.224] |
| `edge_v2_s0`, none | +0.003 [−0.003, +0.009] | +0.017 [+0.011, +0.024] |
| `edge_v2_s17_shaot`, shaotmpl | +0.235 [+0.194, +0.275] | +0.280 [+0.233, +0.328] |
| `edge_v2_s17_shaot`, none | +0.000 [−0.006, +0.007] | +0.016 [+0.007, +0.024] |

- The fp32 none-gain is < +0.02 for both runs, so R2 holds as pre-registered.
- But it is nonzero (CIs exclude 0), about 6–9% of the template gain.
- bf16 rounding costs about 1/4 of the template gain.
- Base in fp32 vs bf16: ours −0.017, none 0.000 (different samples, coincidentally equal totals), shaotmpl +0.026. That is sampling noise.
- Per the reporting rule, the paper reports bf16 as deployed and gives fp32 alongside (abstract and Limitations).

*Restarted watchers* (the previous session's watchers died): `b57ke9rnx` waits for the 3 recipe runs, then runs:
- the export check (`scripts/export_check.py`; tested: `edge_v2_s0` rel 1.68e-4, PASS)
- the decision rule
- the bf16 KL and controls jobs
- the analyses for all three precisions (195088/195089 held on the recipe jobs)

Recipe ETA:
- random_s1 at step 135/150 at 14:30 Nov 22
- random_s2 and gt_s1 started 13:35, about 280 s per step, so step 150 around 01:30 Nov 23
- full analysis around 04:00–05:00 Nov 23

*Submitted (Amendment 4):*
- 195086: `1p5b_bf16w` (rounded weights, fp32 compute; floor test)
- 195087: `1p5b_fp32_more` (`coin_s17_shaot`, mixed s17/s18)
- 195088/195089: `1p5b_shaorec_fp32` / `_bf16w`, held until all 3 recipe runs end
- R1 primary condition is now `bf16w`. The guard uses `coin_s17_shaot` in the same condition.

**Amendment 5** (Nov 22 ~15:10; `results/prereg_gating_recipe.md`; checksums of the file and of the rule scripts with timestamps in `logs/prereg_am5.sha256`). Written before any recipe KL/accuracy result, any 7B bf16w result, D1 and Q2.

- **Why:** the R1 cut of 1.84 sat between 7B random (1.32) and bf16-floor coin-flip values (2.6–3.0). In bf16w the coin flips are 35–45, so 1.84 separated nothing.
- **Primary conditions for paper and rules:** accuracy = bf16 vLLM (deployed); KL, C1 and C3 = bf16w. Everything else goes to an appendix.
- **R1 revised** (`scripts/r1_rule.py`):
  - T = √(r7 × 39.80), where r7 = 7B random150 in bf16w (job 195521) and 39.80 = geometric mean of the coin flips in bf16w. Fallback r7 = 1.32 → T = 7.25.
  - A seed is 7B-like if its CI upper bound < T, and 1.5B-like if its lower bound > T. Both seeds must agree.
  - Guard: K_shaotmpl (bf16w) > 2.23e-4. The export check is required.
- **7B checks:**
  - (a) bf16w vs bf16 ratios, expected change < 10%
  - (b) 7B C1 at scale 1 was at the floor (random K 2.8–3.1e-4, flat across formats); it is replaced by bf16w
- **D1** (mixed-template diagnostic, `scripts/mixed_diag.py`): rerun mixed seed 17 as `grpo_edge_v2_s17_mixed_diag_pragya`, with `COL864_LOGGING_STEPS=1` and per-step template logging (one prompt group per step, so per-step grad norm = that template's contribution).
  - w_none = share of Σ‖g‖² ÷ share of steps.
  - w_none < 0.5 means the data explains the null. w_none ≥ 0.8 with none-gain ≤ +0.01 means a resistant format. Otherwise partial.
- **Q2:** Qwen2.5-1.5B (general) gate, the same thresholds as for OLMo (`GATE_FAMILY=qwen15gen scripts/olmo_gate.py`, `scripts/pragya_q2_gate.pbs`). If it passes: 4 + 4 seeds, plus O1–O5 and the new O2b (coin-flip ratio > 2).

**Code changes:**
- `gating_kl.py`:
  - new sizes `1p5b_bf16w_more` (s2, mixed s17–20) and `7b_bf16w_{random150,gt150,format150}` (one checkpoint per job; 2 × 30.5 GB in fp32)
  - `size.startswith("7b")` for checkpoint paths
- `gating_controls.py`:
  - bf16w sizes; trained models rounded to bf16 on load; the random update rounded to bf16 in `set_scale`
- `run_grpo.py`: `logging_steps` from `COL864_LOGGING_STEPS` (default 5).
- `phase_bc_nov3.py`: the completion log records each call's template (`tmpl`).
- `olmo_gate.py`: `GATE_FAMILY`.
- New: `scripts/export_check.py`, `scripts/r1_rule.py`, `scripts/mixed_diag.py`.
- Backups: `logs/*.bak_am5`, `.bak_diag`, `.bak_q2`.

**Jobs:**

| Job | What |
|---|---|
| 195521 / 195522 / 195523 | 7B bf16w KL: random / gt / format |
| 195524 / 195525 | 7B bf16w C1 and C3: random / gt (after their KL) |
| 195526 | 1.5B bf16w KL, the rest |
| 195527 | 1.5B bf16w C1 and C3 |
| 195528 | recipe bf16w C1 and C3 (after 195089) |
| 195542 | D1 rerun |
| Q2 gate | submitted by a watcher once Qwen2.5-1.5B finishes downloading |

**Watchers:**
- `b08esgqnf`: recipe → export check → decision rule → bf16 KL and controls → `r1_rule.py`
- `b07ripgoy`: bf16w jobs and D1 → analyses
- `bfecqa4fe`: download → Q2 gate

**Paper restructured** (backup `logs/main.tex.bak_am5`):
- New Setup subsection "Precision: what we measure, and a bf16 floor" (`sec:precision`): primary conditions, the floor evidence, the rounding of the update, and the link to training–inference mismatch work (Qi et al. 2025, arXiv 2510.26788; Yao et al. 2025, off-policy RL blog and NeurIPS 2025). It includes our logged vLLM-vs-trainer log-prob gap: 0.0046/token over 92 runs, mean IS ratio 0.956.
- The main KL table is bf16w only (7B values pending). The 3-precision KL, fp32 accuracy and C1 tables moved to Appendix A.
- Mechanism text: "every 1.5B update, any reward, is context-dependent; the reward sets the size". Coin-flip KL is about 1/7 of true reward's under the training template in bf16w (3.8e-4 vs 2.7e-3).
- "≥90% of the true-reward gain is template-specific" is in the abstract, the intro and Sec. 1.5B.
- The 7B final layer is a footnote.
- C1, C3 and mixed bf16w, D1 and Q2 are marked `\pending`.

**Paper draft:** `paper/draft_nov21/main.tex`, standalone LaTeX, with pending results marked in red.

---

##### Nov 22, 18:00 IST: bf16w results, D1, Q2 gate submitted

**7B check (a), KL ratio in bf16w vs bf16 (fixed text; `results/gating_kl.json`, sizes `7b_bf16w_*`).** All within 3%, so the bf16 7B numbers were not floor-limited.

| 7B checkpoint | bf16 | bf16w |
|---|---|---|
| random150 | 1.32 | 1.33 [1.23, 1.46] |
| format150 | 3.05 | 3.15 [2.43, 4.06] |
| gt150 | 2.35 | 2.41 [1.95, 3.01] |

- R1 threshold now fixed from data: T = √(1.33 × 39.80) = **7.28** (`r1_rule.py` reads it automatically).
- 7B C1/C3 in bf16w (check (b)): jobs 195524–5 still running.

**1.5B bf16w KL, remaining runs (`1p5b_bf16w_more`).**
- edge_v2_s2 78.7 [62.4, 103.7].
- Mixed seeds 17–20: 54.1 [44.3, 66.8], 34.6 [27.3, 42.7], 53.8 [43.4, 65.2], 31.0 [23.2, 40.3]. Below single-template `ours` training (76–79) but 10× the M2 bar of 3; M2 still not supported.
- No-template K (fixed text): mixed 0.9–2.4e-5 vs single-template 2.7–3.5e-5. Few-shot own-text K: mixed 1.7–4.4e-4 vs single 1.1–2.4e-5.

**1.5B C1 in bf16w (`gating_controls.json`, `1p5b_bf16w`).** All PASS.

| Pair | random ratio (scale 1 / matched) | trained ÷ random (scale 1 / matched) |
|---|---|---|
| edge_v2_s0 | 2.19 / 1.66 (×128) | 34.9 [26.4, 43.2] / 46.1 [38.0, 56.2] |
| edge_v2_s17_shaot | 2.28 / 1.85 (×128) | 28.7 [20.7, 39.1] / 35.5 [26.0, 50.2] |
| coin_s2 | 2.21 / 1.63 (×64) | 15.8 [12.1, 19.8] / 21.3 [16.7, 27.7] |

**1.5B C3 in bf16w (fraction of full-template KL recovered).**
- System text without markers: 1–3%. Markers alone: 14–32%.
- System + markers: 73% (edge_v2_s0; the boxed instruction adds the rest), 109% (coin_s2), 100% (s17_shaot, full template).
- "About a third of the KL under the other system prompt" still holds (0.32–0.35).

**D1 (`results/mixed_diag.json`; rerun `grpo_edge_v2_s17_mixed_diag_pragya`, logging_steps 1).**
- Alignment check: completion-log call i = optimizer step i+1 (reward and zero-variance agree on 200/200 steps).
- The rerun reproduces the original seed-17 mixed run: ours +0.110 (+0.105), none −0.001 (0.000), fs4 +0.020 (+0.017), shaotmpl +0.048 (+0.052).

| Template | steps (share) | mean reward | zero-var | mean ‖g‖ (mixed-reward groups) | share of Σ‖g‖² | w |
|---|---|---|---|---|---|---|
| ours | 52 (0.26) | 0.320 | 0.17 | 0.82 | 0.167 | 0.64 |
| none | 81 (0.41) | 0.461 | 0.27 | 0.68 | 0.168 | **0.42** |
| fs4 | 67 (0.34) | 0.177 | 0.51 | 1.68 | 0.665 | 1.99 |

- Pre-registered reading: **data explanation** (w_none < 0.5).
- Caveat (exploratory, in the paper): summed over the run, bare-format and `ours` steps carry the same squared gradient (0.168 vs 0.167), yet only `ours` gains. Less gradient per step contributes but does not account for the whole null.

**7B C1/C3 in bf16w (check (b); jobs 195524–5, done 18:06).**
- Scale-1 random K is 1.3e-6 (random150 pair) and 6.4e-7 (gt150), now measurable but four orders below the checkpoints' K, so only the KL-matched comparison is informative.
- KL-matched random ratio: 2.97 (×128, random150) and 1.20 (×256, gt150). Checkpoint ÷ random: random150 0.45 [0.35, 0.58] (fail), gt150 2.02 [1.49, 2.82] (PASS). Essentially the bf16 result (2.8; 1.9 [1.4, 2.6]).
- C3 (share of the increase from S0M0 to the full template): system without markers −10% / −1%, markers alone 42% / 45%. Baseline K with neither component is 0.022 / 0.023 vs 0.031 / 0.058 under the full template.
- Paper: both 7B pending items filled.

**Q2.** Qwen2.5-1.5B downloaded and verified (338 tensors); gate job 195658 queued.

**Paper.** Filled: main KL table (7B bf16w, s2, mixed), appendix KL rows, C1 text and `tab:c1-prec` bf16w column, C3 text (bf16w), mixed-run paragraph, D1 paragraph. Still pending: recipe vs size (05:00 Nov 23), 7B C1/C3 bf16w, Q2, template-cost figure.

##### Nov 23, 23:55 IST: R1 verdict "size"; Q2 gate PASS, Q2 training submitted

The recipe watcher died with the previous session, so the steps it would have run were done by hand: export check, then the analyses, then `r1_rule.py`. The bf16-arithmetic `1p5b_shaorec` KL, which is descriptive only, was never submitted.

**Export check (`results/export_check.json`).** All PASS: random_s1 2.902e-4, random_s2 2.903e-4, gt_s1 3.658e-4 (338 tensors, none equal to Base, fp32). The almost identical s1/s2 norms are expected: the per-tensor update cosine between the two seeds is ≈ 0, so the seeds are independent.

**R1 (`results/r1_rule.json`): r7 = 1.329 (7B bf16w), T = 7.27. VERDICT: size.**

| Shao-code 1.5B | bf16w ratio | fp32 ratio | K_shaot (bf16w) | K_none (bf16w) | class |
|---|---|---|---|---|---|
| random_s1 | 12.27 [10.26, 14.92] | 12.72 [10.65, 15.18] | 8.0e-4 | 6.5e-5 | 1.5B-like |
| random_s2 | 17.63 [14.32, 21.96] | 17.37 [14.39, 20.63] | 1.4e-3 | 8.1e-5 | 1.5B-like |
| gt_s1 | 21.76 [16.70, 27.57] | 7.21 [5.72, 8.92] | 4.1e-2 | 1.9e-3 | (not part of R1) |

- Guard passes; export check passes.
- The ratios lie 0.65–0.76 of the way (log scale) from 7B (1.33) to our coin flips (39.8). Shao's code moves the model further, with K_shaot 4–6× and K_none about 15× our coin_s17_shaot.
- C1 (bf16w): trained ÷ random 7.0 / 7.4 (s1), 10.7 / 10.8 (s2), 10.3 / 14.3 (gt), all PASS.
- C3: markers alone 40–41%, system prose 4–14%.
- Precision: ground truth disagrees (fp32 7.2 vs bf16w 21.8); both are reported.

**Shao-code 1.5B accuracy (bf16, gain vs Base, step 150).**

| Run | ours | cot (train) | none | sober | fs4 |
|---|---|---|---|---|---|
| random_s1 | +0.036 | +0.018 [+0.008, +0.029] | +0.001 | +0.015 | −0.005 |
| random_s2 | +0.072 | +0.091 [+0.071, +0.112] | +0.001 | +0.024 | +0.004 |
| gt_s1 | +0.206 | +0.341 | +0.048 | +0.247 | +0.044 |

- Random reward: some gain under the training template (our 16 coin-flip seeds under cot: +0.004), all of it template-specific.
- Ground truth: 86% template-specific, so the "≥90%" claim is scoped to our runs in the paper.

**Q2.**
- Gate PASS. Base pass@1: none 0.450, fs4 0.297, ours 0.047 (cap rate 0.80), cot 0.026. Pool pass@1 0.053; 282 sibling-free problems at 1–3/8.
- Training (Amendment 5 plan):
  - Edge set `results/qwen15gen_edge_train.jsonl`: 221 problems, seed-1 draw, histogram {1: 154, 2: 53, 3: 14}.
  - Arms `grpo_q2_edge` and `grpo_q2_edge_random` added to `phase_bc_nov3.py` (backup `logs/phase_bc_nov3.py.bak_q2train`).
  - Jobs 198004–198011: seeds 0–3 per arm, `COL864_BASE=Qwen/Qwen2.5-1.5B`, 5-template evals, walltime 10 h.
  - Base sober eval: 198003.
  - Next: bf16w KL/C1/C3 (needs `gating_kl.py` and `gating_controls.py` entries for the Q2 base), then O1–O5 and O2b.

**Paper.** R1 written into the abstract, intro, Sec. 1.5B (new paragraph "Shao et al.'s own code at 1.5B") and Sec. context (new paragraph "Recipe or model size?"). Shao-code rows added to the KL tables, the ≥90% claim scoped to our runs, and the Q2 gate result added to Limitations. Remaining `\pending`: Q2 training, template-cost figure.

##### Nov 24: Q2 training results (Qwen2.5-1.5B general)

All 8 runs and the Base sober eval finished (training 22–27 min each). The analysis script `scripts/q2_analysis.py` was checksummed into `logs/prereg_am5.sha256` before it was run; output in `results/q2_analysis.json`.

**Base pass@1:** ours 0.047 (cap 0.80), cot 0.026, none 0.450, sober 0.087, fs4 0.297.

**Gain vs Base (4-seed t CI):**

| Arm | ours (train) | cot | none | sober | fs4 |
|---|---|---|---|---|---|
| true reward | +0.390 [+0.349, +0.431] | +0.134 | +0.011 [+0.006, +0.017] | +0.271 | +0.007 |
| coin flip | +0.066 [−0.044, +0.176] | +0.000 | −0.007 | +0.005 | −0.005 |

- Per seed under ours: true +0.352 / +0.436 / +0.412 / +0.359; coin −0.037 / +0.133 / +0.186 / −0.019.
- True reward: cap rate 0.80 → 0.03–0.07; final pass@1 0.40–0.48, level with Base under none (0.45).
- Coin flip: cap rate 0.96 / 0.49 / 0.39 / 0.87, a termination walk in both directions.

**Pre-registered outcomes:**
- O1 PASS: true-reward gain +0.390.
- O3 PASS: transfer ratio to none 0.029.
- O4 PASS: Spearman(gain, cost vs none) +0.899 [+0.856, +0.929].
- O5 PASS: coin-flip CI includes 0.

**O2 / O2b (KL).**
- New sizes `q2_bf16w_true` and `q2_bf16w_coin` in `gating_kl.py`; C1/C3 entries for true_s0 and coin_s0 in `gating_controls.py` (backups `logs/*.bak_q2`).
- Jobs: KL 198418 (true) and 198420 (coin); controls 198419 and 198421 (afterok).
- Fixed text = Qwen2.5-1.5B Base sample 0 under qwen-boxed. 80% of those samples are length-capped rambling, so the fixed text is less typical than for the Math model.

**Paper:** the Q2 accuracy paragraph is in Limitations; O2/O2b are pending.

**O2 / O2b results (bf16w, fixed text; jobs done 03:36 Nov 24).**

| Seed | true K_ours | true ratio [CI] | coin K_ours | coin ratio [CI] |
|---|---|---|---|---|
| s0 | 0.0415 | 101 [31, 177] | 0.0165 | 139 [58, 230] |
| s1 | 0.0483 | 85 [28, 138] | 0.0101 | 95 [31, 167] |
| s2 | 0.0411 | 83 [33, 148] | 0.0156 | 175 [50, 320] |
| s3 | 0.0435 | 104 [33, 178] | 0.0026 | 33 [11, 58] |

- **O2 PASS 4/4. O2b PASS 4/4.**
- C1: random ratio 1.85 / 1.35 (true_s0, ×256) and 2.00 / 1.86 (coin_s0, ×128); trained ÷ random 55–75, all PASS.
- C3: S+M = 96% (true) and 92% (coin) of the KL; markers alone 12–13%; system prose 0–1%.
- The CIs are wide because the fixed text is mostly capped rambling.
- Paper filled. Remaining `\pending`: template-cost figure only.

## Literature Reference Table

| Paper | Main Result | Relation to This Project |
| :--- | :--- | :--- |
| **Yue et al.** (NeurIPS 2025, [arXiv:2504.13837](https://arxiv.org/abs/2504.13837)) | Evaluates released RLVR models against their base models at large $k$; base models match or pass RLVR at high $k$. | Baseline evaluation protocol (`qwen-boxed`, $T=0.7$, unbiased $\text{pass}@k$). |
| **DeepSeek-AI** (2025, [arXiv:2501.12948](https://arxiv.org/abs/2501.12948)) | Introduces outcome-only GRPO for reasoning models. | Training algorithm used across all arms. |
| **Yu et al. — DAPO** (NeurIPS 2025, [arXiv:2503.14476](https://arxiv.org/abs/2503.14476)) | Drops prompt groups with 0% or 100% accuracy because their group-relative advantage is zero. | Directly matches our `Uniform-filtered` ($1 \le c \le 7/8$) control. |
| **Bae et al.** (EACL 2026, [arXiv:2504.03380](https://arxiv.org/abs/2504.03380)) | Shows policy improvement is lower-bounded by prompt pass-rate variance (peaking near $p=0.5$) and filters prompts online. | Our `Edge` arm ($1 \le c \le 3/8$, $p \in [0.125, 0.375]$) is an offline version below $p=0.5$. |
| **Li, Chen, & Lu** (2026, [arXiv:2610.13669](https://arxiv.org/abs/2610.13669)) | On GSM8K, moving from medium to moderately harder prompts helps, but static difficulty labels drift over training. | Explains why a fixed offline difficulty band loses effectiveness over time. |
| **Cai et al.** (2026, [arXiv:2606.22317](https://arxiv.org/abs/2606.22317)) | Uses pass@256 to find boundary problems, generates teacher traces, and runs RL; gains +9.8 points at pass@256. | Relies on external teacher traces, which we exclude to test outcome-only RL. |
| **Chen et al.** (2025, [arXiv:2508.10751](https://arxiv.org/abs/2508.10751)) | Derives an analytical advantage for optimizing pass@$k$ directly during RL. | Tested in our unfinished `Pass@k=4` arm (requires disabling group reward scaling). |
| **Liu et al. — ProRL** (NeurIPS 2025, [arXiv:2505.24864](https://arxiv.org/abs/2505.24864)) | Runs $>2,000$ RL steps with KL control and reference resets, finding pass@$k$ gains on weak base tasks. | Studies a much longer training horizon than our 200-step budget. |
| **Wu et al.** (2025, [arXiv:2507.14843](https://arxiv.org/abs/2507.14843)) | Shows RLVR loses more base-solvable completions than it adds, even on prolonged 1.5B runs. | Matches our per-problem gained vs. lost decomposition. |
| **Wen et al.** (2025, [arXiv:2506.14245](https://arxiv.org/abs/2506.14245)) | Defines CoT-Pass@K requiring both a valid derivation and a correct boxed answer. | Motivated our manual inspection of the 8 gained chains at $N=64$. |
| **Le et al.** (ICLR 2026, [arXiv:2509.21880](https://arxiv.org/abs/2509.21880)) | Reshapes advantages on zero-variance prompts using token entropy rather than dropping them. | Addresses the same zero-gradient issue present in 39.5% of our unfiltered `Uniform` groups. |
| **TA-GRPO** (2026, [arXiv:2601.22478](https://arxiv.org/abs/2601.22478)) | Pools problem paraphrases into a single group to reduce zero-gradient steps and improve pass@32. | Parallel approach to avoiding zero-variance groups. |
| **Shao et al.** (2025, [arXiv:2506.10947](https://arxiv.org/abs/2506.10947)) | Shows `Qwen2.5-Math` improves on `MATH-500` even with random rewards, with a smaller effect at 1.5B. | Motivated our `Edge-random` (`Bernoulli(0.5)`) control. Across 16 seeds the coin-flip gain averages $+0.029$ (SD $0.059$). Clipping cannot fire in our default setup, and a tight $\epsilon=0.02$ clip gives no detectable gain. The code-reasoning mediator does not survive the randomized seed test (Section 6.8). |
| **Chen et al.** (7B clipping frequency) and the **clip-low/clip-high** random-reward study (*citations to be added*) | Clipping binds on under 0.2% of tokens at 7B. Clip-high lowers entropy under random rewards. | Context for the pre-registered $\epsilon=0.02$ test (Section 6.5): a positive result would only show that artificial clipping *can* help. |
| **Wu et al.** (2025, [arXiv:2507.10532](https://arxiv.org/abs/2507.10532)) | Probes `MATH-500` pretraining contamination on `Qwen2.5-Math` via partial-prompt completion. | Motivated our 40%/60%/80% prefix probe on `Qwen2.5-Math-1.5B`. |
| **Huang et al.** (ICML 2025, [arXiv:2502.06453](https://arxiv.org/abs/2502.06453)) | Introduces `MATH-Perturb` (`Simple` and `Hard`) to separate reasoning from memorization. | Clean-benchmark check (Q5 of Section 6.14): 7B Base, `random150`, `format150` and `gt150` under 5 templates on both splits. |
| **Chandak et al.** (2025, [LessWrong](https://www.lesswrong.com/posts/p8rcMDRwEGeFAzCQS/incorrect-baseline-evaluations-call-into-question-recent-llm)) | Argues that many reported RLVR gains shrink or vanish once the base model is evaluated with a well-chosen prompt and format. | Source of the best-template comparison in Section 6.14 (Q1): random reward keeps +0.055 at 7B, format +0.094, ground truth +0.153. Applies to our 1.5B baseline too (Base with no template scores 0.525). |
| **Hochlehnert et al.** (2025, [arXiv:2504.07086](https://arxiv.org/abs/2504.07086)) | Shows small-model reasoning benchmarks are highly sensitive to prompt, seed and decoding, and proposes a standardized protocol (Sober). | Their `MATH_QUERY_TEMPLATE` is the `sober` template in Section 6.14. |
| **Lindsey et al.** (2024, [Transformer Circuits](https://transformer-circuits.pub/2024/crosscoders/index.html)) | Introduces joint Sparse Crosscoders and relative decoder norms for model diffing. | Objective used in our Layer-14 Crosscoder v2. |
| **Minder et al.** (NeurIPS 2025, [arXiv:2504.02922](https://arxiv.org/abs/2504.02922)) | Shows L1 crosscoder relative-norm histograms can have sparsity artifacts; proposes BatchTopK and Latent Scaling. | Important caveat when interpreting relative decoder norms. |
| **Venhoff et al.** (2025, [arXiv:2510.07364](https://arxiv.org/abs/2510.07364)) & **Ward et al.** (2025, [arXiv:2507.12638](https://arxiv.org/abs/2507.12638)) | Show that steering base models with SAE/latent vectors recovers much of the RL gap, though raw backtracking vectors do not always transfer. | Prior work on linear steering of base models. |
| **Galichin et al.** ([arXiv:2503.18878](https://arxiv.org/abs/2503.18878)) & **Troitskii et al.** ([arXiv:2510.04128](https://arxiv.org/abs/2510.04128)) | Analyze SAE and crosscoder features tied to reflection and the token `"Wait"`. | Our loop-filtered completions contain 0 case-sensitive `"Wait"` tokens. |

---

## Repository & File Map (`/Users/abhiramdharme/COL/COL864/`)

- **Paper Draft:** `paper/icml2027/paper.tex` and `paper/icml2027/paper.pdf` (pushed to private repo `abhiramDharme/col864-icml2027`).
- **Course Proposal:** `project/proposal.tex` and `project/proposal.pdf`.
- **Evaluation Package:** `project/col864_eval/` and unit tests in `project/tests/`.
- **Scripts (`project/scripts/`):**
  - `run_eval.py`: `vLLM` sampling and `sympy` grading on `MATH-500`.
  - `run_grpo.py`: `trl` GRPO training script (`Edge`, `Uniform`, `Uniform-filtered`, `Edge-random`, `Pass@k`).
  - `run_crosscoder.py`: Layer-14 joint-norm Sparse Crosscoder training and synthetic verification.
  - `audit_leakage.py`: 8-gram Jaccard sibling check, McNemar tests, and `"Wait"` loop audit.
  - `phase_a_cpu.py`: 10,000-resample paired bootstrap intervals and loop-filtered marker counts.
  - `phase_b_remote.py`: Oct 25 retraining and $N=1,024$ boundary resampling.
  - `phase_bc_nov3.py`, `detach_nov3.py`, `supervise_nov3.py`: Nov 3 four-arm training, contamination probe, and weight-drift pipeline.
- **Key Results (`project/results/`):**
  - $N=64$ v1 evaluations: `base.jsonl`, `instruct.jsonl`, `grpo.jsonl`, `grpo_uniform.jsonl`.
  - $N=64$ v2 sibling-free evaluations (Nov 3): `grpo_edge_v2_150.jsonl`, `grpo_uniform_v2_150.jsonl`, `grpo_uniform_filtered_v2_150.jsonl`, `grpo_edge_random_v2_150.jsonl`.
  - $N=1,024$ boundary evaluations (34 problems): `boundary_ids.json`, `boundary_base.jsonl`, `boundary_edge.jsonl`, `boundary_instruct.jsonl` (and partial `boundary_uniform.jsonl` [2/34], `boundary_uniform_filtered.jsonl` [4/34]).
  - Summaries & diagnostics: `phase_a_summary.json`, `contamination_summary.json`, `weight_drift.json`, `crosscoder_summary.json`, `train_stats_grpo_*.json`.

### PRAGYA Copy (`~/col864-project/` on the PRAGYA cluster, Nov 18–20)
- **Jobs:**
  - `scripts/pragya_arm.pbs` trains and then evaluates one run. Usage: `qsub -v ARM=grpo_edge_random_v2,SEED=s,RSEED=r[,SUFFIX=..,MAXSTEPS=..,NUMITER=..,EPSILON=..]`.
  - `scripts/pragya_eval.pbs` runs evaluation only, with optional `OUT=` and `PRE=` (a pre-step script).
  - `logs/drip_submit.sh` with `logs/drip_queue.txt` handles queue-cap resubmission.
- **Training and evaluation code:**
  - `scripts/phase_bc_nov3.py train-single <arm> --seed --reward-seed --suffix --max-steps --num-iterations --epsilon`
  - `eval150-fast` now stores full text, `n_tokens` and `finish_reason` for every sample.
- **Analysis scripts:**
  - `scripts/analyze_seeds_pragya.py`: pass@k, seed spread, per-problem correlations and majority split
  - `scripts/behaviour_seeds.py`: behaviour analysis, with per-sample features cached in `results/behaviour_cache/`
  - `scripts/eps002_test.py`: the pre-registered clipping test
  - `scripts/recover_arm.py`: recovers runs that crashed after training
  - `scripts/decode_control.py`: decoding presets on Base, the recovered fraction, and the problem-stratified decomposition
  - `scripts/termination_test.py`: masking test (H1/H2), termination-only reward, easy cell, and 7B comparison
- **New data and logs (Nov 20):**
  - `results/easy_train_v2.jsonl`
  - `results/completion_log/<run>.jsonl` (per-completion length, truncation, reward and advantage)
  - `results/base_dec_<preset>_150.jsonl`
  - `results/grpo_edge_v2_s0_pragya_dec_<preset>_150.jsonl`
  - `results/base7b_150.jsonl`
  - `results/prereg_termination.md`
- **7B checkpoint analysis (Nov 20–21):**
  - evals: `results/base7b_<harness>_500.jsonl` and `results/shao7b_<ckpt>_<harness>_500.jsonl`
    - harness ∈ {`ours`, `shaotmpl`, `shaogreedy`}
    - ckpt ∈ {`random150`, `random100`, `gt150`, `format150`}
  - decoding controls: `results/base7b_dec_<preset>_150.jsonl`
  - probes: `results/contamination_probe_{7b,1p5b_v2}.jsonl` and their summaries
  - `results/prereg_7b_checkpoints.md`, `scripts/shao7b_analysis.py`, `results/shao7b_analysis.json`
  - job scripts: `scripts/pragya_eval_long.pbs` (8 h), `scripts/pragya_probe.pbs`, and `logs/ckdl/get_and_queue500.sh` (download, then queue the evals)
  - checkpoint weights are in `~/.cache/huggingface/hub/models--stellalisy--*`
- **Template sweep and 1.5B template test (Nov 21, Section 6.14):**
  - pre-registration: `results/prereg_template_sweep.md` (Amendments 1 and 2)
  - templates `none`, `sober` and `qwen-fewshot4` in `col864_eval/prompts.py`; few-shot examples in `data/qwen25math_fewshot_math.json` (verbatim from the Qwen2.5-Math repo, no 8-gram overlap with `MATH-500`)
  - env switches in `scripts/phase_bc_nov3.py`: `TRAIN_TEMPLATE` (training prompts), `EVAL_DATA` (eval set), `TEMPLATE` (eval template); `scripts/pragya_arm.pbs` takes `EXTRA_EVALS=name:template+name:template`
  - 7B evals: `results/base7b_{ours,shaotmpl,none,sober,fs4}_500.jsonl` and `results/shao7b_<ckpt>_<template>_500.jsonl` (11 checkpoints); downloader `logs/ckdl/get_and_queue_sweep.sh`
  - MATH-Perturb: data `data/math_perturb_{simple,hard}.jsonl` (279 each); evals `results/*_mp{s,h}_279.jsonl`
  - 1.5B: Base `results/base15_{shaotmpl,none,sober,fs4}_150.jsonl` (plus `base_dec_plain_150.jsonl` for `qwen-boxed`); runs `grpo_edge_random_v2_s{17..32}_shaot_pragya` and `grpo_edge_v2_s{17,18}_shaot_pragya`, evals `results/<run>[_<template>]_150.jsonl`; cross-check evals `results/grpo_edge_random_v2_s{2..9}_pragya_<template>_150.jsonl` and `results/grpo_edge_v2_s{0,2}_pragya_<template>_150.jsonl`
  - analysis: `scripts/template_sweep.py [--data math500|mph|mps]` → `results/template_sweep[_<data>].json`; `scripts/template_1p5b.py` → `results/template_1p5b.json`
- **New run names (Nov 20):**
  - `…_s<seed>_logged_pragya` and `…_s<seed>_masktrunc_pragya` (coin flip, seeds 17–32)
  - `grpo_edge_termination_v2_s<seed>_pragya` (seeds 17–20)
  - `grpo_easy_random_v2_s<seed>_pragya` (seeds 17–24)
- **Run naming:**
  - `grpo_edge_random_v2_s<seed>_pragya`: coin-flip, `num_iterations=1`
  - `…_s<seed>_ni2_pragya`: `num_iterations=2`, $\epsilon = 0.2$
  - `…_s<seed>_ni2_eps002_pragya`: $\epsilon = 0.02$
  - `grpo_edge_v2_s<seed>_pragya`: true reward
- **What each run produces:**
  - final model in `./<run>/`
  - checkpoints every 40 steps in `ckpts/<run>/`
  - eval in `results/<run>_150.jsonl`, or `_150_full.jsonl` for full-text re-evaluations
  - `results/train_stats_<run>.json`
  - `results/deltas/<run>.safetensors`
  - `results/env/`
- **Result summaries:**
  - `seed_analysis_pragya.json`
  - `delta_drift_cosine_pragya.json`
  - `behaviour_seeds_ni1+ni2+ni2_eps002.json`
  - `eps002_test.json`
  - `prereg_eps002.md`

---

## Chronological Log

### 2026-11-21 (later) — Template Sweep, Trajectory, 1.5B Template Test (Section 6.14)
- **Pre-registered** `prereg_template_sweep.md`, then Amendments 1 and 2: split-half best-template gain, grading hand-check, the Fig. 19 reading, 1.5B training design, the few-shot context cap and MATH-Perturb.
- **Added** templates `none`, `sober` and `qwen-fewshot4`, plus `TRAIN_TEMPLATE`, `EXTRA_EVALS`, `EVAL_DATA` and per-request generation caps.
- **Evaluated** 11 7B models × 5 templates on `MATH-500`; downloaded 6 more checkpoints.
- **Trained** 18 1.5B runs with Shao's template and evaluated them under 5 templates.
- **Results:**
  - 7B Base is best with no template (0.565).
  - Best-template gains: random +0.055, format +0.094, ground truth +0.153.
  - All transfer predictions (P2a–c) are supported.
  - The template-specific component is about +0.16 for every reward, already complete by step 50.
  - At 1.5B, Shao's template does not unlock coin-flip gains (P3a and P3b fail).
  - MATH-Perturb Hard: P5 supported. Best-template gains: random +0.025, format +0.027, ground truth +0.084. Transfer ratios match `MATH-500`.
  - MATH-Perturb Simple: best-template gains random +0.044, format +0.074, ground truth +0.132; transfer ratios 0.25 / 0.39 / 0.49, the same as on the other two benchmarks.
  - Without a template, no 1.5B GRPO run changes Base.

### 2026-11-21 — Shao et al. 7B Checkpoints Analysed (Section 6.13)
- **Pre-registered** `results/prereg_7b_checkpoints.md`. Downloaded 4 checkpoints, which are all bf16.
- **Evaluated** 7B Base and the checkpoints on the full `MATH-500` under three harnesses: 17 of 19 evals are done.
- **Probe:** the corrected prefix probe ran on 7B and 1.5B Base. The 1.5B re-run first failed (vLLM needs nvcc for the FlashInfer sampler) and was fixed with `VLLM_USE_FLASHINFER_SAMPLER=0` in `pragya_probe.pbs`.
- **7B Base decoding controls (150 problems):** turn-token stops, repetition penalty 1.05 and the combined preset give `+0.000`, `+0.001` and `−0.001`. The answer rate rises by 5 points, but accuracy given an answer falls equally. So there is no termination headroom to recover at 7B by decoding.
- **Results:**
  - The random gain reproduces under Shao's harness.
  - The format checkpoint matches or exceeds it.
  - The random gain is +0.031 under our harness.
  - There is no random-specific memorization effect.
  - The code rise is a termination artifact.
- **Novelty check:** Yan et al. (2601.11061) use the same checkpoints, but define memorized problems by outcome. They have no independent memorization score, no answering vs. accuracy split, and no comparison of random, format and ground-truth rewards.

### 2026-11-20 (later) — Termination Experiments, Easy-Prompt Cell, 7B Base Eval
- **Pre-registered** `results/prereg_termination.md`. Added per-completion training logs, a `--mask-truncated` flag, a `termination` reward mode, decoding presets (`DECODE=`), and the easy prompt set.
- **Ran:**
  - 7 decoding presets on `Base` and 4 on `Edge v2` s0
  - coin-flip arms A (logged) and B (masked), seeds 17–32
  - termination-only reward, seeds 17–20
  - easy-prompt coin flip, seeds 17–24
  - a `Qwen2.5-Math-7B` base eval
- **Base reference:** the PRAGYA `Base` re-run scores `0.421` (Colab `0.406`), so `Edge v2` gains `+0.142` and the 32-seed coin-flip mean is `+0.011` `[−0.008, +0.030]`.
- **Termination findings:**
  - Decoding fixes recover about 28% of the `Edge v2` gain.
  - The termination-only reward gets 78% (`+0.111 ± 0.006`).
  - Masking capped completions leaves the seed spread unchanged. H1 and H2 both failed.
- **Model-size findings:**
  - Easy prompts give no larger coin-flip gain (`−0.040`) and a larger spread.
  - 7B base answers 88% of the time, against 75% for 1.5B.

### 2026-11-20 — Behaviour Analysis Finalized and Tracker Updated
- Added Spearman checks and the 32-run partial correlation for code use, which is −0.07 Pearson and +0.27 Spearman. The earlier value of +0.08 was computed on 23 runs.
- Superseded the Nov 3 "one-third of the gain" claim and the bf16 weight-drift table. Documented Section 6.

### 2026-11-19 — 16 Coin-Flip Seeds, `num_iterations=2` Controls, Pre-Registered $\epsilon = 0.02$ Test, Behaviour Analysis
- **New runs:**
  - coin-flip seeds 4–16
  - `num_iterations=2`, $\epsilon=0.2$, seeds 0 and 2–8
  - `num_iterations=2`, $\epsilon=0.02$, seeds 0 and 2–8
- **Results:**
  - Coin-flip mean over 16 seeds: `+0.029`, interval `[−0.002, +0.060]`.
  - $\epsilon=0.02$ test, pre-registered: null, at `+0.013` with interval `[−0.077, +0.103]`, at a clip fraction of 1.02%.
- **Behaviour analysis:**
  - Found that the old eval files stored text only for the first 4 samples and the correct ones, so all earlier checkpoints were re-evaluated with full text.
  - Across 32 runs, the gain tracks termination: length $r=-0.98$, cap-hitting $r=-0.99$, exactly one `\boxed` $r=+0.99$.
  - Code use does not mediate the gain once answer rate is controlled for.
- **Infrastructure fixes:**
  - Recovered 3 runs that crashed in vLLM teardown after training.
  - Fixed port collisions and the teardown crash.

### 2026-11-18 — Move to PRAGYA, Seed/Reward-Seed Flags, Clipping Audit, Reproduction Runs
- Set up the `col864` conda environment on PRAGYA (`trl 1.17.1`, `vllm 0.32.0`) and added the `--seed` and `--reward-seed` flags, `pip freeze` logging, and fp32 weight-delta saving.
- Confirmed that with `num_iterations=1` the PPO clip can never fire, so the logged `clip_ratio` is 0. Shao et al.'s clipping explanation therefore cannot apply to the Nov 3 runs.
- Trained coin-flip seeds 0, 2 and 3 and `Edge v2` seeds 0 and 2. PRAGYA reproduces Colab: `Edge v2` gains `+0.159`, against `+0.160` on Colab.
- Found the bf16 cast in the weight-drift computation. With fp32 deltas, drift is $1.5$–$1.7 \times 10^{-4}$. Coin-flip deltas are mutually orthogonal, and the two `Edge v2` deltas have cosine `+0.26`.

### 2026-11-04 — Status After the Nov 3 A100 Session Ended
- The A100 session stopped after finishing all four 200-step sibling-free training runs (`Edge v2`, `Uniform v2`, `Uniform-filtered`, `Edge-random`), the relative weight-drift table, the 500-problem partial-prompt contamination probe, and all four 150-problem $N=64$ evaluations. Remaining Colab balance is 80.07 CU.
- The job stopped during the $N=1,024$ boundary passes (`Uniform v2` at 2/34, `Uniform-filtered` at 4/34, `Edge-random` not started) before reaching the queued `Base` vs. `Edge v2` crosscoder.
- Step-200 checkpoints for `Edge v2`, `Uniform-filtered`, and `Edge-random` (and step-160 for `Uniform v2`) are stored locally in `project/results/resume/`.

### 2026-11-03 — Sibling-Free Controls: `Uniform-filtered`, `Edge-random`, Weight Drift, and Contamination Probe
- Scored the 1,000-problem training pool at $N=8$ (`pool_scored_n8.jsonl`) and built `uniform_filtered_v2.jsonl` (221 sibling-free problems with $1 \le c \le 7/8$).
- Trained `Edge v2`, `Uniform v2`, `Uniform-filtered`, and `Edge-random` for 200 steps and evaluated each on the 150-problem `MATH-500` subset at $N=64$.
- Found that `Uniform-filtered` (`0.573`) matches `Edge v2` (`0.567`) at pass@1, `Edge-random` (`0.464`) accounts for about one-third of the pass@1 improvement over `Base` (`0.406`), and no arm improves pass@64 over `Base` (`0.880`). `Edge v2` retains a small, statistically significant lead at pass@16 (`0.836` vs. `0.819` and `0.822`).
- Measured relative Frobenius weight drift at $6.2 \times 10^{-5}$ to $8.4 \times 10^{-5}$ across arms, and ran the 40%/60%/80% prefix contamination probe across all 500 `MATH-500` problems.

### 2026-10-25 — $N=1,024$ Boundary Resampling Completed (`Base`, `Edge v2`, `Instruct`)
- Retrained `Edge v2` and `Uniform v2` on the sibling-free sets (`grpo_edge_v2.tar`, `grpo_uniform_v2.tar`) and ran $N=1,024$ sampling (16 chunks of 64) on the 34 boundary problems.
- `Base` solved 20/34, `Edge v2` solved 18/34 (McNemar $p = 0.625$), and `Instruct` solved 17/34. Three of the six problems that looked Edge-only at $N=64$ were solved by `Base` at $N=1,024$, two stayed at $0/1,024$ for all models, and one (`geometry/561`) was solved $1/1,024$ by `Edge v2` and $14/1,024$ by `Instruct`.
- Updated `paper/icml2027/paper.tex` and `paper.pdf` with the $N=1,024$ results.

### 2026-10-21 — `Uniform v1` Run, Literature Audit, and CPU Leakage/Noise Audit
- Completed the 200-step `Uniform v1` run on 225 seed-1 problems (`pass@1 = 0.575`, `pass@64 = 0.873`, 19 unsolved). A `Pass@k=4` run finished 200 training steps, but its evaluation stalled on SymPy at problem 10/150 and the VM stopped before the checkpoint was copied. Added a 2-second SymPy timeout to the grader.
- Audited train–test overlap (9 template siblings, 0 exact matches), McNemar $p$-values, $N=64$ binomial sampling noise, the 8 gained chains of thought, and the 3 looping `Base` completions responsible for all 1,772 `"Wait"` tokens.

### 2026-10-20 — `Base`, `Instruct`, `Edge v1` Evaluations and Layer-14 Crosscoder v1/v2
- Evaluated `Base` and `Instruct` at $N=64$ on the 150-problem `MATH-500` subset (`pass@1`: `0.406` vs. `0.718`; `pass@64`: `0.880` vs. `0.880`, with 4 problems gained and 4 lost).
- Fixed the separate unit-norm bug in the Layer-14 Sparse Crosscoder by switching to joint decoder normalization and the sum-of-squares reconstruction + norm-weighted L1 objective. Trained Crosscoder v2 (`99.1%` of features in $[0.4, 0.6]$) and `Edge v1` (`pass@1 = 0.569`, `pass@64 = 0.900`) on an A100 session.

### 2026-10-19 — Project Setup and 1-Page Proposal
- Built the `col864_eval` package, unit tests, and `proposal.tex` / `proposal.pdf`.

##### Nov 24, 21:15 IST: Base representation distance (pre-registered): NOT SUPPORTED

Question: does Base already separate the training template from no template more at 1.5B than at 7B, explaining why
the 1.5B update stays in the training context? Pre-registration `results/prereg_base_repr.md`, script
`scripts/base_repr_dist.py` (checksums `logs/prereg_base_repr.sha256`, verified OK before analysis). Jobs
199672-199674 (fp32 forward passes, Base only, fixed text, 150 problems). Output `results/base_repr.json`.

| Base (T) | format | D_cos | D_rel | KL share K(X)/K(T) |
|---|---|---|---|---|
| Math-1.5B (cot) | ours / sober / chat-nosys | 0.0026 / 0.0023 / 0.0019 | 0.044 / 0.052 / 0.041 | 0.61 / 0.84 / 0.61 |
| | none / fs4 | 0.0079 / 0.0122 | 0.088 / 0.122 | 0.060 / 0.048 |
| Math-7B (cot) | ours / sober / chat-nosys | 0.0047 / 0.0055 / 0.0045 | 0.057 / 0.069 / 0.058 | 0.74 / 0.76 / 0.80 |
| | none / fs4 | 0.0167 / 0.0161 | 0.113 / 0.140 | 0.46 / 0.51 |
| Qwen2.5-1.5B (ours) | cot / sober / chat-nosys | 0.0036 / 0.0048 / 0.0025 | 0.068 / 0.084 / 0.055 | 0.26 / 0.26 / 0.26 |
| | none / fs4 | 0.0141 / 0.0194 | 0.134 / 0.175 | 0.011 / 0.015 |

- P1 FAIL: D(none) is larger at 7B (0.0167) than at 1.5B (0.0079), diff -0.0088 [-0.0139, -0.0045] (independent
  bootstrap; only 49 shared problem ids). Relative L2 agrees (0.113 vs 0.088). Q2 (0.0141) sits between them while
  having the largest KL ratio (~100), so distance does not order the KL ratios either.
- P2 PASS: Spearman(-D, KL share) +0.90 at 1.5B and 7B (also +0.90 at Q2). Per checkpoint 0.5-1.0. Caveat: with
  five formats this mostly reflects two clusters (chat formats close and well reached; none/fs4 far and less reached).
- Reading: Base 7B separates the template more than Base 1.5B does, yet its update reaches the no-template context.
  The size difference in where the update acts is not explained by how far apart Base holds the two contexts.
  Cross-model cosine comparisons carry a caveat (different hidden sizes, outlier dimensions), but the result is
  opposite to the prediction, not merely null.
- Paper: one paragraph added to Limitations (backup `logs/main.tex.bak_repr`). No extensions, as pre-registered.
