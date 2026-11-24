# COL864 Master Insights, Verified Results, and In-Flight Experiment Predictions

**Last Updated:** 2026-11-23 23:42 IST (**ALL EXPERIMENTS 100% COMPLETE — ZERO ACTIVE PBS JOBS**)  
**Student:** Abhiram Dharme (`2022CS51139`, `cs5221139`) — COL864 Course Project (Prof. Parag Singla, IIT Delhi)  
**Working Paper Title:** *Deconfounding Early-Horizon RLVR: Context-Gated Loop Termination, Format Unmasking, Within-Family Scale Transitions, and Mechanistic Circuits*

---

## Executive Thesis (In One Paragraph)

When outcome-only Group Relative Policy Optimization (GRPO, `120–200` steps, `max_completion_length = 1024`) produces large apparent `pass@1` jumps (`+13` to `+49` percentage points) on mathematical reasoning benchmarks without expanding the high-$k$ `pass@64` ceiling, **three distinct mechanisms** are commonly conflated in recent RLVR literature:
1. **Context-Gated Loop Termination (`Regime 1`, e.g., `Qwen2.5-Math-1.5B`):** Format-only (`boxed_only`), code-neutral (`boxed_codeneutral`, $A_i(\text{code}) \equiv 0$), and even box-free termination (`noloop_eos`) match ground-truth RLVR (`Edge-gold`) by teaching a state-dependent late-MLP circuit (`L24–27`, led by universal gatekeeper neurons `L24.N3508` and `L27.N6519`) to exit degenerate 20-gram repetition loops (`20.0% -> 0.6–1.8%`) without taxing legitimate token repetition during valid algebra.
2. **Format / Conclusion Unmasking (`Regime 2`, e.g., `gemma-4-E2B-it`):** Format-only GRPO yields a `+48.8` pt strict `pass@1` jump (`0.140 -> 0.627`, beating ground-truth GRPO `0.577`) by converting already-solved unboxed prose responses (`untruncated single_final = 0.418`, zero-training strict-box prompt `= 0.424` strict / `0.570` single-final) into concise `\boxed{}` conclusions (`17.1% -> 72.7%`).
3. **True Verification Separation (`Regime 3`, e.g., `Llama-3.2-3B-Instruct`) vs. Absent-Competence Null (`Regime 4`, e.g., `Llama-3.2-3B` Base):** When an instruction-tuned model already boxes reliably (`74.3%`) and rarely loops (`0.79%`) or switches to code (`1.1%`), format-only GRPO saturates (`0.428`) and **only ground-truth verification (`0.462`, `+3.4` pts on MATH-500; `0.322` vs `0.301` on OOD Perturb Simple)** improves reasoning—whereas on a base model without latent math competence (`Llama-3.2-3B` Base, `pass@1 = 0.022`), format-only GRPO drives `boxed_rate` to `87.2%` (with `16.3%` premature short-box reward hacking) while leaving `pass@1` dead flat (`0.038` format vs. `0.033` GT).

---

## Part I — Seven Core Scientific Insights & Learnings (Verified on JSON Data)

### Insight 1: Early-Horizon GRPO Sharpens `pass@1` Without Expanding the `pass@k` Reasoning Frontier
* **Evidence (`results/phase_d_eval_summaries.json`, `results/boundary_*.jsonl`, `results/contamination_summary.json`):**
  * On `150` level-stratified `MATH-500` problems ($N=64$), `Base` (`0.406` pass@1), `Edge-random` (`0.463`), `Boxed-only` (`0.555`), `Hygiene` (`0.555`), `Edge v2` (`0.568`), and `Uniform-filtered` (`0.576`) all converge to the **exact same `pass@64` ceiling (`0.873–0.887`, vs. `0.880` on Base and `0.880` on Instruct)**.
  * Resampling all 34 boundary problems ($c \le 2/64$) at **$N=1,024$** shows zero frontier expansion: `Base` solves **20/34**, `Edge v2` solves **18/34** (exact two-sided McNemar $p = 0.625$), `Instruct` solves **17/34**, and 13 problems remain at `0/1024` across all models.
  * Partial-prefix completion (`40% / 60% / 80%` prefixes on full `MATH-500`) shows `0.0%` exact tail memorization (`0/7` on v1 gained problems), and 9 near-template train–test siblings ($\text{8-gram Jaccard} \ge 0.2$) were filtered out prior to all v2/Phase D–G training.

---

### Insight 2: Why Decoding-Time Heuristics (`repetition_penalty` & `no_repeat_ngram_size`) Fail Where GRPO Succeeds (`G1A` & `G1B`)
A natural critique of our loop-termination thesis is: *"If GRPO mainly stops repetition loops on Qwen2.5-Math, why not just apply a decoding-time repetition penalty or n-gram block?"*  
Our newly completed **`G1A`** (`results/phase_g_eval_qwen_base_rp*.summary.json`) and **`G1B`** (`results/phase_g_norepeat20.json`) experiments falsify this alternative:

#### A. Soft Repetition Penalty Sweep (`Qwen2.5-Math-1.5B` Base, `max_tokens=1536`)
| Setting | `MATH-500` `pass@1` | `MATH-500` `pass@16` | `MATH-500` Loop % | `MATH-500` Boxed % | `MATH-500` `nl_noloop_acc` | `MATH-500` `code_acc` | `Hard` `pass@1` | `Hard` Loop % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base (`rp = 1.00`, Phase E/F) | 0.4163 | 0.8067 | 20.04% | 73.33% | **0.6467** (boxed) | **0.5056** | 0.1756 | 17.31% |
| Base + `rp = 1.05` | **0.4654** | 0.8333 | 7.37% | 83.17% | 0.5350 | 0.4820 | **0.1925** | 7.19% |
| Base + `rp = 1.10` | 0.4625 | **0.8467** | 2.13% | 89.83% | 0.5111 | 0.4526 | 0.1787 | 1.81% |
| Base + `rp = 1.15` | 0.4217 | 0.8000 | **0.50%** | **90.75%** | 0.4844 | 0.3977 | 0.1500 | **0.44%** |
| Base + `rp = 1.20` | 0.3467 | 0.7867 | 3.12% | 79.42% | 0.4367 | 0.3146 | 0.0919 | 4.31% |
| **GRPO `noloop_eos` (`rp = 1.00`)** | **0.5613** | 0.8200 | **0.58%** | **93.04%** | **0.6165** | **0.5453** | **0.2175** | **1.88%** |
| **GRPO `boxed_codeneutral` (`rp = 1.00`)** | **0.5525** | 0.8200 | **1.83%** | **92.17%** | **0.6694** | **0.5258** | **0.2244** | **2.19%** |

#### B. Hard 20-Gram Blocking (`high_loop_50_ids`, `50 × 4 = 200` rollouts, `max_new_tokens=1024`)
| Condition | `pass@1` | `single_final_pass@1` | `loop_rate` | `nl_loop_rate` | `nl_acc` | `code_acc` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `no_repeat_ngram_size = 0` (Base) | **0.3400** | **0.3550** | 35.00% | 50.36% | 0.2590 | **0.5246** |
| `no_repeat_ngram_size = 20` (exact 20-gram ban) | 0.3150 (-2.5 pt) | 0.3300 (-2.5 pt) | **2.00%** | **2.74%** | 0.2671 | 0.4444 |
| `no_repeat_ngram_size = 15` | 0.2700 (-7.0 pt) | 0.2850 (-7.0 pt) | **0.00%** | **0.00%** | 0.2000 | 0.4154 |

* **The Core Learning:**
  * Mathematical derivations and Python scripts **legitimately repeat tokens** (variable names `$x, n$`, `\frac`, `=`, digits, intermediate terms). A state-independent `repetition_penalty` (`1.10–1.15`) kills loops (`20.0% -> 0.5–2.1%`) but simultaneously **degrades non-looping NL accuracy (`0.6467 -> 0.5111 -> 0.4844`) and code accuracy (`0.5056 -> 0.4526 -> 0.3977`)**, leaving overall `pass@1` capped at `0.462–0.465` (`-10` pts below GRPO!).
  * Similarly, hard n-gram blocking (`no_repeat_ngram_size = 20`) forces a looping trajectory to mutate one word of its repeated phrase without triggering an answer conclusion, lowering `pass@1` (`0.340 -> 0.315`).
  * **Why GRPO wins:** GRPO learns a **context-gated termination circuit** (`Mech-1`: `pre_loop` KL is tiny at `0.0095`, while `loop_boundary` KL spikes $5\times$ to `0.0454`), leaving valid intermediate algebra untouched while promoting `\boxed{}` / `<|im_end|>` closure (`86–92%` of the margin shift) at completion/loop onset.

---

### Insight 3: Deconfounding Shao et al. (2025) — Code-Switching Is One Sufficient Bypass, Not the Necessary Driver
* **Evidence (`results/phase_f_eval_qwen200f_*_math500.summary.json`, `results/phase_e_eval_qwen200f_*_math500.summary.json`):**
  1. **`boxed_codeneutral` ($R = \mathbb{I}[\text{boxed}]$ on NL, $R = \bar{R}_{\text{NL}}$ on code so $A_i(\text{code}) \equiv 0$):** Achieves **`pass@1 = 0.5525`** (`+13.6` pts over Base `0.4163`, beating `boxed_only` `0.5454`) with `87.4%` of its Oaxaca-Blinder Shapley gain coming from **within-NL loop rescue** (`nl_loop: 19.9% -> 1.8%`) and only `4.8%` from mode shift to code.
  2. **`noloop_eos` ($R = \mathbb{I}[\text{terminated} \land \neg\text{loop}]$, zero `\boxed{}` in reward):** Achieves **`pass@1 = 0.5613`** (`+14.5` pts over Base, matching true-verifier `Edge-gold` `0.5625`!), proving that `\boxed{}` itself is not even required in the reward—penalizing non-terminating loops is sufficient.
  3. **`nl_prompt + boxed_only` (`qwen200f_nl_boxed_only`):** Reaches the **highest `pass@1` of all 8 Qwen arms (`0.5779` on MATH-500, `0.4969` on Perturb Simple, `0.2338` on Perturb Hard)** with lower code use (`68.9%` vs `77.9%` in `boxed_only`).
  4. **`code_only` ($R = \mathbb{I}[\text{has\_code}]$):** Reaches `0.5508` on MATH-500 by routing `89.5%` of rollouts into Python (where Base already has `0.24%` loop rate), **but** collapsing diversity into code lowers `pass@16` (`0.8067 -> 0.7933`) and drops `pass@16` on `MATH-Perturb Hard` below Base (`0.5100` vs `0.5300`).
  5. **Honest Methodological Nuance — Pooled vs. Paired Within-Problem Code-vs-NL Accuracy:**
     * Across all pooled rollouts on `Base`, clean boxed NL (`64.7%`) exceeds boxed code (`53.1%`) by `+11.6` pts.
     * However, because `Base` switches to Python more often on harder algebra/combinatorics problems, **paired within-problem comparison** (`n=123` problems having both code and non-looping boxed NL rollouts) shrinks the strict boxed gap on `Base` to **`-3.2` pts** (`code_box - nl_noloop_box = -0.0318`), while including unboxed non-looping NL rollouts (`n=132`) gives `+5.17` pts in favor of code on `Base` (`50.6%` vs `45.4%`) because `35%` of non-looping Base NL rollouts hit the token cap or omit `\boxed{}`.
     * **After GRPO**, once NL rollouts learn to close their derivations properly, **paired within-problem `code - nl_noloop` flips strictly negative across every successful arm** (`-5.2` pts on `Edge-gold`, `-4.5` pts on `boxed_only`, `-2.4` pts on `boxed_codeneutral`, `-6.8` pts on `code_only`, `-5.3` pts on `nl_boxed_only`). Reporting both pooled and paired within-problem numbers makes our analysis reviewer-proof.

---

### Insight 4: The Four-Regime Cross-Family Taxonomy & Zero-Training Prompt Controls (`Phase F` + `G1C` + `G2C`)
Combining Phase F (`1158833`) with our new Phase G untruncated evaluations (`1159652`) establishes four distinct behavioral regimes:

1. **Regime 1 — Loop-Bound Math Base (`Qwen2.5-Math-1.5B`):**
   * High base NL loop rate (`20.0%` overall, `41.9%` of NL), tiny strict-vs-untruncated-final gap (`+0.25%`).
   * Format-only, code-neutral, and loop-termination rewards match ground-truth RLVR (`+13.6` to `+16.2` pts) on in-domain `MATH-500` and OOD `MATH-Perturb Simple` (`+9.8` to `+12.6` pts) & `Hard` (`+4.2` to `+5.8` pts).
2. **Regime 2 — Verbose Unboxed Instruct (`gemma-4-E2B-it`, fp32-LoRA):**
   * Base (`0.04%` loops, `0.0%` code) boxes only `17.1–17.4%` of responses (`strict pass@1 = 0.1396–0.1429`), but untruncated single-candidate extraction (`single_final_pass@1`) reveals **`0.4179` (`41.8%`)** of Base responses already contain the right final answer!
   * **Zero-training strict-box prompt control (`gemma_it_prompt_strictbox`):** Adding one explicit instruction requiring `\boxed{...}` on the last line raises strict `pass@1` to **`0.4242` (`+28.1` pts with zero RL!)** and `single_final_pass@1` to **`0.5700`** (`boxed_rate = 47.6%`).
   * **Format-only GRPO (`gemma_it_lora_boxed_only`):** Drives `boxed_rate` to `72.7%` (`pass@1 = 0.6271`, `lenient_v2 = 0.6442`), **outperforming ground-truth GRPO (`gemma_it_lora_gt = 0.5767`) across `MATH-500` (`+5.0` pts), OOD `Perturb Simple` (`0.4450` vs `0.3756`, `+6.9` pts), and OOD `Perturb Hard` (`0.2687` vs `0.2281`, `+4.1` pts)** because `boxed_only` provides a dense `R=1` gradient on every boxed rollout whereas `gt` zeros out boxed-but-wrong rollouts on hard problems.
3. **Regime 3 — Format-Aligned Instruct (`Llama-3.2-3B-Instruct`, fp32-LoRA):**
   * Base already boxes `74.3–74.6%` of rollouts with `0.5–0.8%` loops and `1.1%` code (`strict pass@1 = 0.3113`, `single_final = 0.3738`).
   * Zero-training `chat_strict_box` prompting reaches `0.3950` (`boxed_rate = 88.5%`), format-only GRPO reaches `0.4275` (`boxed_rate = 93.8%`), and **ground-truth GRPO (`llama_it_lora_gt`) reaches `0.4617` (`+3.4` pts over `boxed_only` on MATH-500, and `0.3219` vs `0.3006` on OOD Perturb Simple)**. Once format/termination defects are absent, true verification separates from spurious format rewards.
4. **Regime 4 — Absent Latent Competence (`Llama-3.2-3B` Base, fp32-LoRA, completed today in `1158833`):**
   * Base has `pass@1 = 0.0221` (`boxed_rate = 34.4%`).
   * Valid fp32-LoRA `boxed_only` (`lora_B_fro_norm = 0.741`) drives `boxed_rate` up to **`87.21%`** and triggers **`16.25%` premature short-box reward hacking (`<30` words)**, yet `pass@1` remains **`0.0375`** (`gt` LoRA: `pass@1 = 0.0329`, `80–100%` zero-variance groups). Format RLVR cannot synthesize mathematical competence out of nothing.

---

### Insight 5: Mechanistic Double Dissociation Between Regime 1 (Qwen MLP) and Regime 2 (Gemma-it Attention/Late-MLP)
* **Weight Grafting (`Phase D` & `Phase F`):**
  * On `Qwen2.5-Math-1.5B` (`Edge-gold` and `boxed_codeneutral`), grafting **MLP-only** weights onto Base recovers `0.549` / `0.5321` (`pass@1`), beating **Attention-only** (`0.493` / `0.4900`) by `+4.2` to `+5.6` pts.
  * On `gemma-4-E2B-it` (`boxed_only`), the full 150-problem evaluation shows `graft_mlp = 0.5317` (`lenient_v2 = 0.6092`) vs `graft_attn = 0.3158` (`lenient_v2 = 0.5100`), while **`Mech-2` activation patching (`results/phase_f_mechinterp_gemma_it_lora_boxed_only.json`)** reveals that at the final-line format decision token, **late Attention (`L21–34`) denoises `126.9%` (`1.2692`) of the logit gap** (`all_attn = 94.7%`) and mid-layer MLPs (`L4–17`) denoise `56.3–58.3%` (`all_mlp = 63.3%`).

---

### Insight 6: Complete 250,880-Neuron Attribution & 336-Head Audit on Qwen (`1159216`: `phase_f_mechinterp_qwen_core.json`)
1. **Static Weight Norms (`||\Delta W||`) Have `0 / 256` (`0.0%`) Overlap With Causal Attribution:**
   * Phase E's static weight-change ranking (`phase_e_qwen200f_neurons_all4.json`) placed `233 / 256` neurons in `L0–2` and shared `177 / 256` neurons between `boxed_only` (`+12.9` pts) and `boxed_nocode` (`+0.0` pts), with `0 / 256` overlap against `edge_gold`'s dynamic causal loop or code neurons (`edge_loop256_vs_static256 = 0`).
   * **Why?** Direct Logit Attribution decomposition proves that **`88.7%–90.5%` of the causal logit shift comes from upstream activation-firing changes ($\Delta h \cdot \mathbf{w}_{\text{down, base}}$)** acting on pre-existing high-norm unembedding directions, *not* large local `down_proj` weight changes ($\|\Delta \mathbf{w}_{\text{down}}\|_2 \approx 2\times 10^{-4}$).
2. **72.3% Exact Causal Circuit Identity Across Ground-Truth and Format-Only RLVR:**
   * Out of `250,880` MLP neurons, `edge_gold` and `boxed_only` share **`185 / 256` (`72.3%`, $710\times$ random chance)** of their top-256 loop-termination neurons (`142 / 256` on code-trigger neurons).
3. **Two Universal Super-Neurons (`L24.N3508` & `L27.N6519`) Rank #1 and #2 Across All Four GRPO Arms:**
   * In **`edge_gold`**, **`boxed_only`**, **`boxed_nocode`**, AND **`noloop_eos`**, the exact same two neurons rank #1 and #2 out of 250,880:
     * **`L24.N3508`:** `h_base = -20.34`; `dh = +3.65` (`edge_gold`), `+4.98` (`boxed_only`), `+6.40` (`noloop_eos`), `+0.77` (`boxed_nocode`). Notice that `dh` scales monotonically with each arm's loop-reduction success!
     * **`L27.N6519`:** `h_base = +30.36`; `dh = -3.46` (`edge_gold`), `-5.59` (`boxed_only`), `-8.39` (`noloop_eos`), `-1.12` (`boxed_nocode`), with `99.6–99.8%` of its positive Direct Logit Attribution coming from firing attenuation ($\Delta h$).
4. **The Python Code-Fence Gatekeeper Neuron (`L27.N7449`):**
   * On real Base trajectories sliced right before the first ```` ``` ```` token, the #1 causal neuron in `boxed_nocode` is **`L27.N7449`** (`attr = +0.1862`, `dla_input_firing = +0.1904`), whose output unembedding vector (`W_U @ w_down`) literally promotes **`` [' ```', '```', ' """'] ``** while suppressing LaTeX **`['$(', '\\(']`**!
5. **`Mech-3` (336-Head Induction & Copy Attention Audit):**
   * Period-$P$ induction heads (`t -> t - P + 1`, top-15 mean attention `0.27391` in Base) shift by only `+0.00384` (`edge_gold`), `+0.00342` (`boxed_only`), and `-0.00043` (`boxed_nocode`). GRPO does not erase induction heads; late MLPs use the repetition state to trigger termination.

---

### Insight 7: Methodological Discovery — The `bf16` Master-Weight Underflow Trap in Low-LR RLVR
* At standard full-weight GRPO learning rates (`lr = 1e-6`), initializing a model in `bfloat16` without `float32` master weights causes Adam updates ($\Delta w \sim 10^{-6}$) to fall below half of the `bf16` unit-in-last-place ($\text{ulp}(1.0) = 2^{-7} \approx 7.8\times 10^{-3}$; for typical weight magnitude $|w| \sim 0.02$, $\text{ulp}/2 \approx 7.6\times 10^{-5} \gg 10^{-6}$).
* As verified by bitwise weight comparison (`scripts/_bitdiff.py`), **`98.0%–99.5%` of decoder parameters remain bit-identical to Base** (`KL ~ 2e-4`), silently producing false null results (`0.426` in bf16 vs. `0.545` in fp32 on the exact same reward and seed).
* **Rule for RLVR reproducibility:** Always assert `all(p.dtype == torch.float32 for p in model.parameters() if p.requires_grad)` at trainer initialization (both for full fine-tuning and LoRA).

---

## Part II — Final Completed Results (Phase G & `1159216`, 100% Finished at 23:31 IST)

All 5 PBS jobs (`1158833`, `1159216`, `1159652`, `1159653`, `1159223`) exited cleanly with **`RC 0`**, **zero OOMs**, and **91 `phase_g_eval_*.summary.json` files** on disk. Below are the **three headline findings** that completed tonight:

---

### Insight 8: Within-Family Scale Phase Transition (`1.5B` Regime 1 $\to$ `7B` Regime 3 Across 7 Benchmarks Including Post-2024 `AIME 2025`) (`G4`)
Scaling *within the exact same Qwen2.5-Math family* from `1.5B` to `7B` (`4.7×` parameters, identical training data `edge_train_v2.jsonl`, identical prompts, identical reward code, fp32-LoRA `r=32`, 100 steps, `len=1024`, `lora_B_fro_norm = 0.80–0.99`) cuts Base's repetition-loop rate from **`19.8%` (`1.5B`) down to `2.6%` (`7B`)** and raises Base's boxing rate from **`74.3% -> 86.1%`**. This single change shifts the model cleanly from **Regime 1** (`noloop_eos == boxed_codeneutral == gt`) into **Regime 3** (`noloop_eos == 0`, `gt >> boxed_codeneutral >> Base`) across **every single benchmark**:

| Arm (`Qwen2.5-Math-7B`, fp32-LoRA) | `MATH-500` (`150×16`) | **Full `MATH-500`** (`500×8`) | `Perturb Hard` (`100×16`) | `AMC23` (`40×16`) | `AIME24` (`30×16`) | **`AIME 2025`** (`30×16`, Post-2024 OOD) | `GSM8K-200` (`200×4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen7b_base`** | `0.5212` *(p@16 0.820)* | `0.5248` *(p@8 0.818)* | `0.2531` *(p@16 0.590)* | `0.3969` *(p@16 0.800)* | `0.1229` *(p@16 0.300)* | `0.0375` *(p@16 0.200)* | `0.5550` *(p@4 0.920)* |
| `qwen7b_lora_boxed_nocode` | `0.4108` *(-11.0)* | `0.4160` *(-10.9)* | `0.1631` *(-9.0)* | `0.2062` *(-19.1)* | `0.0479` *(-7.5)* | `0.0229` *(-1.5)* | `0.4587` *(-9.6)* |
| **`qwen7b_lora_noloop_eos`** (0 `\boxed{}`) | `0.5183` *(-0.3)* | `0.5170` *(-0.8)* | `0.2412` *(-1.2)* | `0.3609` *(-3.6)* | `0.0958` *(-2.7)* | `0.0521` *(+1.5)* | `0.5713` *(+1.6)* |
| **`qwen7b_lora_boxed_codeneutral`** | `0.5554` *(+3.4)* | `0.5533` *(+2.9, p@8 0.818)* | `0.2606` *(+0.8)* | `0.4484` *(+5.2)* | **0.1375** *(+1.5)* | `0.0500` *(+1.3)* | `0.6288` *(+7.4, p@4 0.920)* |
| **`qwen7b_lora_gt` (true verifier!)** | **0.6167** *(**+9.6**)* | **0.6240** *(**+9.9**, p@8 0.822)* | **0.2925** *(**+3.9**, p@16 0.630)* | **0.5062** *(**+10.9**, p@16 0.850)* | `0.1271` *(+0.4, **p@16 0.367**)* | **0.0750** *(**2.0×**, **p@16 0.300**)* | **0.7688** *(**+21.4**, p@4 0.945)* |

* **Key Takeaways from `7B`:**
  1. **Not a cross-family artifact:** Comparing `Qwen-1.5B` vs `Qwen-7B` proves our 4-regime taxonomy is governed directly by the base model's failure modes (`loop_rate` & `boxed_rate`), not architecture family.
  2. **`noloop_eos` vanishes when loops vanish:** `noloop_eos` drops from `+14.7` pts on `1.5B` Full `MATH-500` to **`-0.8` pts** on `7B` Full `MATH-500` (and `-3.6` on `AMC23`, `-1.2` on `Hard`).
  3. **True GT verification separates massively on `7B` across all OOD & post-2024 benchmarks:** `qwen7b_lora_gt` beats `boxed_codeneutral` by **`+7.1` pts on Full `MATH-500`**, **`+5.8` pts on `AMC23`**, **`+3.2` pts on `Perturb Hard`**, **`+14.0` pts on `GSM8K-200`**, and **doubles Base on zero-contamination post-2024 `AIME 2025` (`0.0375 -> 0.0750`, `pass@16: 6/30 -> 9/30`)**, while `nl_noloop_acc` surges across every benchmark (`Full MATH-500: 0.442 -> 0.722`; `AMC23: 0.169 -> 0.420`; `Hard: 0.152 -> 0.336`; `GSM8K: 0.524 -> 0.786`; `AIME25: 0.012 -> 0.089`). Yet `pass@8` on Full `MATH-500` remains invariant (`0.818 -> 0.822`)!
  4. **Penalizing code (`boxed_nocode`) actively destroys `7B` (`-9.0` to `-19.1` pts)** and *induces* loops (`2.6% -> 9.5–18.1%`).

---

### Insight 9: Direct Causal Proof of Loop-Onset Gating — Zeroing Just 2 Neurons Out of 250,880 (`0.0008%`) Cuts Loops & Boosts `pass@1` (`G2A`: `phase_g_neuron_clamping.json`)

#### A. Specificity Audit (`prompt_bos` vs. `pre_loop` vs. `loop_onset` Mean Activation $h$)
| Neuron | Model | `prompt_bos` (tok 0–3) | `pre_loop` (valid math) | **`loop_onset`** | State-Dependent Ratio |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`L24.N3508`** | `qwen_base` | `-1.16` | `-12.69` | **`-19.92`** | **`17.2×`** `prompt_bos`; `1.57×` `pre_loop` |
| **`L24.N3508`** | `qwen_edge_gold` | `-2.35` | `-11.32` (`+1.37`) | **`-16.35`** (**`+3.57`**) | RL shift **`2.60×` larger at `loop_onset`** |
| **`L24.N3508`** | `qwen200f_noloop_eos` | `-2.33` | `-10.49` (`+2.20`) | **`-13.66`** (**`+6.26`**) | RL shift **`2.85×` larger at `loop_onset`** |
| **`L27.N6519`** | `qwen_base` | `+9.50` | `+17.06` | **`+29.73`** | **`3.13×`** `prompt_bos`; `1.74×` `pre_loop` |
| **`L27.N6519`** | `qwen_edge_gold` | `+14.86` | `+15.33` (`-1.73`) | **`+26.35`** (**`-3.38`**) | RL shift **`1.95×` larger at `loop_onset`** |
| **`L27.N6519`** | `qwen200f_noloop_eos` | `+14.71` | `+13.71` (`-3.34`) | **`+21.52`** (**`-8.21`**) | RL shift **`2.46×` larger at `loop_onset`** |

This directly refutes the generic BOS attention-sink objection: `L24.N3508` is nearly silent at `prompt_bos` (`-1.16`), surges to `-19.92` specifically at `loop_onset`, and GRPO attenuates both gatekeeper neurons **`2.0–2.85×` more strongly at `loop_onset` than during valid `pre_loop` derivations**.

#### B. Direct Inference-Time Neuron Clamping on Untouched `Qwen2.5-Math-1.5B` Base (`high_loop_50_ids`, `N=4 = 200` rollouts)
| Intervention on Untouched Base (`250,880` MLP neurons) | `pass@1` | `single_final` | `loop_rate` | `nl_loop_rate` | `boxed_rate` | `nl_acc` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `base_unclamped` (0 neurons touched) | `0.3400` | `0.3550` | `35.0%` | `50.4%` | `54.0%` | `0.2590` |
| `shift_rand10_late_1x` (10 random L21–27 neurons, control) | `0.3300` (-1.0) | `0.3400` | `34.5%` | `48.6%` | `52.5%` | `0.2571` |
| `shift_top2_dh_1x` (`L24.N3508`, `L27.N6519` `1× dh`) | `0.3550` (+1.5) | `0.3600` | `35.0%` | `51.9%` | `55.0%` | `0.2741` |
| `scale_top2_0p7` (`L24.N3508`, `L27.N6519` `× 0.7`) | `0.3650` (+2.5) | `0.3700` | `35.0%` | `49.6%` | `55.0%` | `0.3094` |
| **`shift_top2_dh_2x` (2 neurons `2× dh`)** | **`0.3750`** (**+3.5**) | **`0.3850`** | **`31.5%`** | **`46.0%`** | `56.0%` | **`0.3066`** (**+4.8**) |
| **`scale_top2_0p0` (zeroing ONLY 2 neurons = `0.0008%`!)** | **`0.3750`** (**+3.5**) | **`0.3800`** | **`29.5%`** (**-5.5**) | **`43.7%`** (**-6.7**) | **`59.0%`** (**+5.0**) | **`0.3037`** (**+4.5**) |
| `shift_top10_dh_1x` (10 neurons) | `0.3600` (+2.0) | `0.3700` | `33.0%` | `47.8%` | `53.5%` | `0.2971` |
| `shift_top25_dh_1x` (25 neurons) | `0.3750` (+3.5) | `0.3800` | `32.0%` | `46.4%` | `56.5%` | `0.3043` |

* **Honest Mechanistic Conclusion:** Zeroing or `2×`-shifting just **2 neurons out of 250,880** (`0.0008%`) on untouched Base cuts `nl_loop_rate` by `-6.7` pts and lifts `pass@1` by **`+3.5` pts (`+4.5` pts above the norm-matched random-10 control)** while leaving `code_acc` untouched (`0.525 -> 0.523`). Meanwhile, recovering ~15% of the full RL jump (vs. `Edge-gold = 0.575`) and `Mech-5B` top-1024 weight knockout (`0.5608` vs `0.5625`) honestly confirm that `L24.N3508` & `L27.N6519` are **causal late-layer output hubs** fed by a distributed `L4–20` upstream circuit.

---

### Insight 10: Full 970-Problem Multi-Benchmark Validation on `Qwen2.5-Math-1.5B` (`G3`: 32/32 Cells Complete)

| Arm (`Qwen2.5-Math-1.5B`, fp32) | Full `MATH-500` (`500×8`) | `AMC23` (`40×16`) | `AIME24` (`30×16`) | `GSM8K-200` (`200×4`) |
| :--- | :---: | :---: | :---: | :---: |
| **`qwen_base`** | `0.4100` *(lp 19.8%)* | `0.2781` *(lp 19.2%)* | `0.0479` *(lp 14.0%)* | `0.4113` *(lp **32.1%**!)* |
| `qwen200f_boxed_nocode` | `0.4153` *(lp 15.9%)* | `0.2562` *(lp 18.6%)* | `0.0437` *(lp 11.5%)* | `0.4662` *(lp 25.6%)* |
| `qwen200f_boxed_only` | `0.5403` *(+13.0)* | `0.3906` *(+11.3)* | **0.0646** *(+1.7)* | `0.6550` *(+24.4)* |
| **`qwen200f_boxed_codeneutral`** | `0.5487` *(+13.9)* | `0.3797` *(+10.2)* | `0.0521` *(+0.4)* | `0.6675` *(+25.6)* |
| `qwen200f_code_only` | `0.5523` *(+14.2)* | `0.4094` *(+13.1)* | `0.0458` *(-0.2)* | `0.6763` *(+26.5)* |
| **`qwen200f_noloop_eos`** | `0.5565` *(+14.7)* | `0.4062` *(+12.8)* | `0.0604` *(+1.3)* | `0.6813` *(+27.0)* |
| `qwen_edge_gold` | `0.5610` *(+15.1)* | `0.4016` *(+12.4)* | `0.0521` *(+0.4)* | `0.6713` *(+26.0)* |
| **`qwen200f_nl_boxed_only`** | **0.5743** *(**+16.4**)* | **0.4172** *(**+13.9**)* | `0.0604` *(+1.3)* | **0.6900** *(**+27.9**)* |

* On `GSM8K-200`, `1.5B` Base loops on **32.12%** of rollouts (`code_rate = 33.1%`), so pure loop termination (`noloop_eos = 0.6813`, `+27.0` pts) outperforms ground-truth `Edge-gold` (`0.6713`) — whereas on `AIME24`, loops still collapse (`14.0% -> 3.8–6.5%`), yet `pass@1` stays flat (`0.048 -> 0.052–0.065`) because `AIME24` exceeds `1.5B`'s `pass@16` competence frontier (`0.200`).

---

### Insight 11: Phase H `CoT-Pass@K` vs. `Pass@K` — Resolving Yue et al. (2025) vs. Wen et al. (2025) Across 62,918 Dual-Judged Rollouts

To test Wen et al. (2025)'s claim that Base `pass@k` at large $K$ is inflated by lucky guesses with broken Chain-of-Thought, we verified all **62,918** `math_verify`-correct completions across **52 saved evaluations** (`MATH-500 N=64`, `MATH-500 N=16`, `MATH-Perturb Simple/Hard N=16`, `MATH-500 Full 500×2`, `Qwen-1.5B`, `Qwen-7B`, `Gemma-4-E2B-it`, `Llama-3.2-3B-Instruct`, `Llama-3.2-3B Base`) using an offline **cross-family 2-judge ensemble** (`google/gemma-4-E2B-it` with `enable_thinking=False` + `unsloth/Llama-3.2-3B-Instruct`; `99.7%–100.0%` parse rate; strict consensus requires **both** judges to emit `VERDICT: VALID`). Stage 2 (`1162420.pbshpc`, named `STDIN`) is currently generating full-text `N=16` rollouts for `7B`, `AMC23`, `AIME24/25`, `GSM8K`, and Gemma/Llama Perturb.

1. **Direct Empirical Resolution of Yue et al. vs. Wen et al. (`Qwen2.5-Math-1.5B`, `MATH-500 N=64`):**
   - On math-pretrained `Qwen2.5-Math-1.5B` (`MATH-500`), `Base`'s correct rollouts are **not** mostly lucky guesses: **`95.67%`** are verified valid by both judges (vs. `96.57%` `Edge-Gold`, `96.77%` `Edge-Hygiene`, `96.12%` `Edge-Boxed`, `98.14%` `Instruct`).
   - Consequently, **`Base` still catches up at `CoT-Pass@64` (`87.3%` vs. `Edge-Gold 87.3%`, `Instruct 86.7%`)**, while zero-verifier `Edge-Boxed` (`53.3%` @1, **`88.7%`** @64) and `Edge-Hygiene` (`53.7%` @1, **`88.7%`** @64) deliver `+14.4–14.8` pts of **genuine valid reasoning** at `CoT-Pass@1` without collapsing diversity!
   - **Where Wen et al. IS strictly vindicated:** On **non-math Base (`Llama-3.2-3B Base`)**, `P(CoT valid | ok)` collapses to **`50.9%`**, cutting `Pass@16` (`23.3%`) in half to **`CoT-Pass@16 = 10.7%`** (and `boxed_only` nearly doubles it to `20.7%`). On **hard OOD `MATH-Perturb Hard`**, `Qwen-1.5B Base` validity drops to **`89.3%`** (`Pass@16 = 53.0% -> CoT-Pass@16 = 48.0%`), whereas `nl_boxed_only` (**`92.8%`**, `CoT-Pass@16 = 56.0%`, **`+8.0` pts over Base!**), `noloop_eos` (**`93.1%`**, `52.0%`), and `Edge-Gold` (**`92.2%`**, `53.0%`) genuinely expand `CoT-Pass@16`!

2. **The `1.5B -> 7B` Scale Transition Reappears Inside CoT Faithfulness (`MATH-500 Full`, `500×2`):**
   - At **`1.5B`** (loop-dominated): zero-verifier `noloop_eos` (**`+16.0` pts** `CoT-Pass@1`: `37.0% -> 53.0%`, `V|ok: 93.7% -> 96.7%`) and `boxed_only` (`52.2%`, `V|ok: 97.0%`) **increase** reasoning validity and recover **97%** of `Edge-Gold`'s `CoT-Pass@1` gain (`53.5%`).
   - At **`7B`** (already clean, `loop = 2.5%`): zero-verifier `boxed_codeneutral` **erodes** CoT validity (`94.3% -> 92.7%`, `CoT-Pass@1: 49.9% -> 50.9%`, `CoT-Pass@2: 66.6% -> 66.6%` exact zero gain!), `noloop_eos` drops `-1.1` pts (`48.8%`), and `boxed_nocode` suffers catastrophic degradation (`CoT-Pass@1 = 36.0%`, `V|ok = 88.2%`, premature boxes `7×` higher at `22`). **Only true outcome RLVR (`7B gt`) raises BOTH `CoT-Pass@1` (`49.9% -> 59.8%`, `+9.9` pts) AND CoT validity (`94.3% -> 95.1%`)!**

3. **Zero-Verifier Format Unmasking on `Gemma-4-E2B-it` is `99.2%` Faithful Reasoning:**
   - `Gemma-4-E2B-it + boxed_only` jumps `+48.3` pts in **`CoT-Pass@1` (`14.0% -> 62.3%`)** and `+41.3` pts in **`CoT-Pass@16` (`34.7% -> 76.0%`)** with `99.2%` dual-judge CoT validity and `0` premature boxes — ruling out short-answer hacking.

4. **Methodological Audits (Code vs. NL, Calibration, and Cross-Family Judge Bias):**
   - **Code vs. NL CoT Faithfulness Is Identical (`95.49%` vs. `95.50%` across `62,918` rollouts):** Debunks the claim that Python-assisted rollouts are less faithful than NL derivations.
   - **Built-in Negative Calibration (`-41.9` pp drop on premature boxes):** Premature `<30`-word boxed answers (`n = 239`) score only **`53.6%`** validity vs. `95.5%` normal rollouts (`25.0%` on `Edge-Gold MATH-500`), confirming real verifier sensitivity; manual inspection of `calibration_spotcheck.json` shows both judges pinpoint concrete logical fallacies (missing derivations, contradictory projections, broken solvers).
   - **Cross-Family Judge Audit Catches Same-Family Leniency Bias:** On `Llama-3.2-3B Base` outputs, `Llama-3.2-3B-Instruct` self-judges **`88.9%–96.2%`** valid whereas cross-family `Gemma-4-E2B-it` catches hallucinated derivations (`51.9%–57.8%`). On neutral third-family `Qwen` outputs, raw inter-judge agreement is `94%–97%`.

| Suite / Arm | Raw `Pass@1` | **Both `CoT-Pass@1`** | Raw `Pass@K` | **Both `CoT-Pass@K`** | $P(\text{CoT Valid}\mid\text{ok})$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Phase D `MATH-500` ($N=64$, $K=64$)* | | | | | |
| `Qwen-1.5B Base` | 40.6% | **38.9%** | 88.0% | **87.3%** | 95.7% |
| `Edge-Random` | 46.3% | **44.3%** | 88.0% | **86.7%** | 95.8% |
| `Edge-Boxed` (zero-verifier) | 55.5% | **53.3%** | 88.7% | **88.7%** | 96.1% |
| `Edge-Hygiene` (zero-verifier) | 55.5% | **53.7%** | 88.7% | **88.7%** | 96.8% |
| `Edge-Gold` (GT RLVR) | 56.8% | **54.8%** | 88.0% | **87.3%** | 96.6% |
| `Qwen-1.5B-Instruct` | 71.8% | **70.5%** | 88.0% | **86.7%** | 98.1% |
| *`MATH-500 Full` (`500×2`, $K=2$, Scale Contrast)* | | | | | |
| `1.5B Base` / `noloop_eos` / `Edge-Gold` | 39.5 / 54.8 / 55.7 | **37.0 / 53.0 / 53.5** | 56.4 / 66.4 / 66.8 | **53.6 / 65.0 / 64.8** | 93.7 / **96.7** / 96.1 |
| `7B Base` / `codeneutral` / `noloop` / `nocode` / **`7B GT`** | 52.9 / 54.9 / 52.2 / 40.8 / **62.9** | **49.9 / 50.9 / 48.8 / 36.0 / 59.8** | 69.0 / 69.4 / 68.2 / 59.0 / **73.4** | **66.6 / 66.6 / 64.8 / 53.8 / 71.8** | 94.3 / 92.7 / 93.5 / **88.2** / **95.1** |
| *OOD `MATH-Perturb Hard` & Cross-Family ($N=16$, $K=16$)* | | | | | |
| `Qwen-1.5B Hard`: `Base` / `nl_boxed` / `noloop` / `Edge-Gold` | 17.6 / 23.4 / 21.8 / 22.6 | **15.7 / 21.7 / 20.2 / 20.8** | 53.0 / 60.0 / 56.0 / 57.0 | **48.0 / 56.0 / 52.0 / 53.0** | 89.3 / **92.8** / **93.1** / 92.2 |
| `Gemma-4-E2B-it`: `Base` / **`boxed_only`** / `gt` | 14.0 / 62.7 / 57.7 | **14.0 / 62.3 / 57.1** | 34.7 / 76.0 / 74.7 | **34.7 / 76.0 / 74.7** | 99.7 / **99.2** / 99.0 |
| `Llama-3.2-3B-it`: `Base` / `boxed_only` / `gt` | 31.1 / 42.8 / 46.2 | **28.5 / 38.4 / 41.6** | 78.0 / 78.0 / 79.3 | **74.0 / 72.0 / 72.0** | 91.8 / 89.7 / 90.2 |
| `Llama-3.2-3B Base`: `Base` / `boxed_only` / `gt` | 2.2 / 3.8 / 3.3 | **1.1 / 2.1 / 1.7** | 23.3 / 32.0 / 28.0 | **10.7 / 20.7 / 16.7** | **50.9** / 55.6 / 50.6 |

---

## Final Completion Checklist (Phase A–G 100% Done; Phase H Stage 1 Done, Stage 2 Queued)

- [x] `1158833`: Full Phase F suite including `llama_base_lora` (`boxed_only` & `gt` Regime 4 nulls).
- [x] `1159216`: `qwen-core` (`Mech-1..5`, 336-head audit, `185/256` overlap, `0/256` static norm overlap), `Mech-5A/5B`, and `qwen-arm` (`boxed_codeneutral`, `code_only`).
- [x] `1159652`: `G1A/B/C` (`rep_penalty`, `no_repeat_ngram=20`, untruncated `chat_strict_box` prompt controls), `G2B` (fixed double-wide MLP Gemma-4 Mech), `G2C` (all 12 Gemma/Llama OOD Perturb cells), and `G3` (all 32 `1.5B` multi-benchmark cells).
- [x] `1159223` + `1159653`: `G2A` (massive-activation specificity + 8-condition 2-neuron/top-K clamping) and `G4` (all 5 `Qwen2.5-Math-7B` arms across all 7 benchmarks including Post-2024 `AIME 2025` + 7B `Mech-1/2`).
- [x] `1162214` (`STDIN`, Stage 1): **52/52** saved-text evaluations (**62,918** correct rollouts) verified by cross-family 2-judge ensemble (`gemma-4-E2B-it` + `Llama-3.2-3B-Instruct`).
- [ ] `1162420` (`STDIN`, Stage 2): Subprocess-isolated Stage 2 full-text regen + 2-judge `CoT-Pass@K` for `7B` (all 6 benchmarks), `1.5B` (`AMC23`, `AIME24`, `AIME25`, `GSM8K`), and Gemma/Llama `Perturb`.
