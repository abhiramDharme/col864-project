# COL864 Project Tracker

**Project:** Outcome-Only GRPO on Qwen2.5-Math-1.5B: Difficulty Filtering, High-k Evaluation, and Feature Diffing  
**Models:** `Qwen/Qwen2.5-Math-1.5B` (Base), `Qwen/Qwen2.5-Math-1.5B-Instruct`, and 200-step GRPO runs  
**Benchmarks:** `MATH-500` (150-problem level-stratified subset and full 500-problem contamination probe)

---

## Current Status (2026-11-04)

For one training seed and 200 steps of outcome-only GRPO on `Qwen2.5-Math-1.5B`:
- **Pass@1 rises and pass@64 stays flat.** Every GRPO arm with a true verifier reward increases pass@1 by 15 to 17 percentage points over the base model. At pass@64, every trained arm is statistically indistinguishable from the base model (`0.880`).
- **The edge difficulty band is not needed for the pass@1 gain.** Filtering out prompts where the base model scored `0/8` or `8/8` (`Uniform-filtered`, keeping `1–7/8`) matches the `1–3/8` edge band at pass@1 (`0.573` vs. `0.567`). Dropping zero-gradient prompts is enough.
- **The edge band shows a small advantage only at pass@16.** On the sibling-free retrain, `Edge v2` reaches `0.836` at pass@16 against `0.819` for `Uniform v2` and `0.822` for `Uniform-filtered`; both paired 95% bootstrap intervals exclude zero. This reflects shifting already-solvable problems into a higher sampling rate rather than solving new problems at large budgets.
- **A random coin-flip reward gives about a third of the pass@1 gain.** Running GRPO on the same edge prompts with a `Bernoulli(0.5)` reward raises pass@1 from `0.406` to `0.464` (`+0.057`), compared with `0.567` (`+0.160`) under the true verifier reward. By pass@16 and pass@64, the gap between the true reward and the coin-flip reward disappears.
- **Resampling at 1,024 draws confirms there is no expansion of the solvable set.** On the 34 boundary problems (at most 2 successes in 64 draws in any arm), the base model solves 20, the sibling-free Edge model solves 18 (two-sided McNemar $p = 0.625$), and Instruct solves 17.
- **Weights barely move.** Across 200 steps, the relative Frobenius norm change $\|\theta_{\text{ft}} - \theta_{\text{base}}\|_F / \|\theta_{\text{base}}\|_F$ is $6.2 \times 10^{-5}$ to $8.4 \times 10^{-5}$, with MLP blocks changing about three times as much as attention blocks.
- **Compute status:** No Colab session is active. Remaining balance is 80.07 compute units. Local weight checkpoints at step 200 are saved in `project/results/resume/` for `Edge v2`, `Uniform-filtered`, and `Edge-random` (and step 160 for `Uniform v2`, plus the earlier `grpo_edge_v2.tar` and `grpo_uniform_v2.tar` archives).
- **Still open:** Finishing the $N=1,024$ boundary evaluation for `Uniform v2` (stopped at 2/34), `Uniform-filtered` (stopped at 4/34), and `Edge-random`; updating `paper/icml2027/paper.tex` with the November 3 control runs; running a second training seed; and evaluating on `MATH-Perturb`.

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

#### Relative Weight Change (`results/weight_drift.json`)
Relative Frobenius norm $\|\theta_{\text{ft}} - \theta_{\text{base}}\|_F / \|\theta_{\text{base}}\|_F$ after 200 steps:

| Arm | All Parameters | Attention | MLP | Embeddings / Head |
| :--- | :---: | :---: | :---: | :---: |
| `Edge v2` | $8.43 \times 10^{-5}$ | $3.49 \times 10^{-5}$ | $1.13 \times 10^{-4}$ | $1.40 \times 10^{-4}$ |
| `Uniform v2` | $7.63 \times 10^{-5}$ | $3.30 \times 10^{-5}$ | $1.06 \times 10^{-4}$ | $1.11 \times 10^{-4}$ |
| `Uniform-filtered` | $8.24 \times 10^{-5}$ | $3.65 \times 10^{-5}$ | $1.15 \times 10^{-4}$ | $1.20 \times 10^{-4}$ |
| `Edge-random` | $6.20 \times 10^{-5}$ | $2.94 \times 10^{-5}$ | $9.40 \times 10^{-5}$ | $4.47 \times 10^{-5}$ |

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
| **Shao et al.** (2025, [arXiv:2506.10947](https://arxiv.org/abs/2506.10947)) | Shows `Qwen2.5-Math` improves on `MATH-500` even with random rewards, with a smaller effect at 1.5B. | Motivated our `Edge-random` (`Bernoulli(0.5)`) control, which gains $+0.057$ at pass@1. |
| **Wu et al.** (2025, [arXiv:2507.10532](https://arxiv.org/abs/2507.10532)) | Probes `MATH-500` pretraining contamination on `Qwen2.5-Math` via partial-prompt completion. | Motivated our 40%/60%/80% prefix probe on `Qwen2.5-Math-1.5B`. |
| **Huang et al.** (ICML 2025, [arXiv:2502.06453](https://arxiv.org/abs/2502.06453)) | Introduces `MATH-Perturb` (`Simple` and `Hard`) to separate reasoning from memorization. | Planned out-of-distribution check. |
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

---

## Chronological Log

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
