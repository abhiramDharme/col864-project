# Pre-registered rules: template-gating analysis and Shao's recipe at 1.5B (tracker Section 6.15)

Written 2026-11-21, before any gating forward pass or any Shao-recipe training step had run.

**Already known when this was written:**
- everything in Sections 6.13–6.14, including MATH-Perturb Hard and Simple
- sanity check 2b (Section 6.15): under `none`, 1.5B true-reward runs match Base on pass@1, answer rate, cap rate, length and code rate. About 38–40% of their samples are textually identical to Base's under shared sampling seeds, against 13–16% under `ours` and 6–20% under `shaotmpl`.

That last observation motivated G1 below, so G1 is a test of its *mechanism* (KL on fixed text), not an independent discovery.

## Step 3. Is the RL update gated by the prompt format? (inference only)

**Pairs (trained vs its Base):**
- 1.5B, trained with `qwen-boxed`: `Edge v2` s0, s2 (true reward); coin flip `grpo_edge_random_v2_s2_pragya`
- 1.5B, trained with `qwen25-math-cot`: `Edge v2` s17_shaot (true reward); coin flip s17_shaot
- 7B, trained with `qwen25-math-cot`: `random150`, `format150`, `gt150` (Shao et al.)

**Prompt formats:**
- `ours` (`qwen-boxed`)
- `fs4` (`qwen-fewshot4`), needed for the 12 points of G3
- `shaotmpl` (`qwen25-math-cot`)
- `sober` (same system prompt as `shaotmpl`, different user turn)
- `chat-nosys`: Qwen chat template with an empty system turn, and the user turn = problem + boxed instruction
- `none`

**Text scored:** one Base sample per problem (sample 0, first 1,024 response tokens) from two sources:
- (i) Base's own response under that format ("own")
- (ii) Base's response under `ours`, the same text for every format ("fixed")

Both models are teacher-forced on identical token sequences, so any difference comes from the context and the weights, not from different sampled text.

**Problems:** 1.5B uses the 150-problem subset. 7B uses the first 150 problems of `MATH-500` in file order.

**Measures:**
- **K_t:** mean over response tokens of the full-vocabulary KL(trained ‖ Base), per problem.
- **A_t(l):** relative hidden-state change ‖h_trained − h_Base‖ / ‖h_Base‖ at layer l, averaged over response tokens. Also reported at the last prompt token.

**Predictions:**
- **G1 (gating).** For every pair, K_train-template / K_none > 2 on the "fixed" text.
  - Paired bootstrap over problems (2,000 resamples) for the log ratio; the 95% CI must exclude 0.
  - This is the hypothesis's central test. If K_none is at least half of K_train-template, the update is *not* gated: the update is present without the template, but it does not change the score.
- **G2 (what carries the gate).** Descriptive, with no pass/fail:
  - the ordering of K across `ours`, `shaotmpl`, `sober`, `chat-nosys` and `none`
  - whether formats that share the training system prompt (`sober` for Shao-trained models) sit closer to the training template than formats that only share the chat scaffolding (`chat-nosys`)
  - This connects to the Section 6.14 transfer pattern: `sober` kept 0.58 of `random150`'s gain, `ours` 0.15.
- **G3 (transfer link).** Across the 7B pairs × off-training templates (3 × 4 = 12 points), the Spearman correlation between K_t / K_train and the `MATH-500` transfer ratio T_t is > 0.
  - Descriptive, with a bootstrap CI over problems for K only. With 12 points this is a weak test, and it is reported as such.
- **Own vs fixed text.** If G1 holds on "fixed" but not on "own", the gate is in the text the model writes, not in the context. Both are reported.
- **Layers.** A_t(l) by layer for the train template vs `none`. Descriptive: at what depth do the two modes separate?

## Step 4. Recipe or size? Shao et al.'s code at 1.5B

**Code:** `ruixin31/Spurious_Rewards` at the cloned commit, `scripts/rlvr_deepscaler_grpo_qwen_random.sh` and `..._ground_truth.sh`. The only changes are:
- `BACKBONE_PATH=Qwen/Qwen2.5-Math-1.5B`
- GPU layout: 4 GPUs (actor and ref colocated on 2, 2 vLLM engines), instead of 4 + 4. Global batch sizes are unchanged, so the algorithm is unchanged.
- `--max_ckpt_num 3`, so that the step-50/100/150 checkpoints are kept
- `--seed`
- the in-run eval set (`--extra_eval_task_fast`) trimmed to `MATH-TTT@1`, to save time
- no wandb

**Everything else unchanged:**
- lr 5e-7, KL 0, temperature 1.0
- 64 prompts × 16 samples per step; train batch 128, so 8 updates per rollout batch
- 3,072 generation tokens
- DeepScaleR prompts, the Qwen chat template with its default system prompt (= `qwen25-math-cot`)
- reward `random0.5` or `math`

**Runs:**
- random reward, seeds 1 and 2
- ground truth, seed 1
- Each stops after the step-150 checkpoint, matching the released 7B checkpoints.

**Eval:** the 150-problem subset under all five templates, 64 samples (the Section 6.14 1.5B protocol), at steps 50, 100 and 150. Gains are against 1.5B Base under the same template.

**Decision rule** (fixed now; uses the step-150 gain under `qwen25-math-cot`):
- Our 16 coin-flip seeds under this template had SD 0.036.
- **"Recipe produces random-reward gains at 1.5B":** both random seeds gain > +0.07, which is about 2 SD of our recipe's seed distribution.
- **"No recipe effect; the 1.5B/7B difference is model size (or something else in Shao's 7B setup)":** both random seeds gain < +0.03.
- **Otherwise inconclusive:** add 2 random seeds and apply the rule to the 4-seed mean (> +0.07 / < +0.03).
- **Sanity condition:** the ground-truth run gains > +0.07 under `qwen25-math-cot`. If it does not, the port is broken and no conclusion is drawn.

**If random gains appear** (descriptive):
- the split-half best-template gain and the transfer ratios, as in Section 6.14
- prediction **P6:** the random runs' best-template gain is < +0.03, i.e. the gain is template-specific
- a comparison of compute with our recipe (rollouts and updates per step)

## Not done

- No new 7B training.
- Step 3 uses one sample per problem and per source. Multiple-sample averaging is added only if the per-problem K is too noisy (bootstrap CI half-width > 25% of the mean).

## Amendment 1 (2026-11-21, after the step-3 results below, before any control in this amendment ran)

**Already seen:**
- **1.5B, step 3:** G1 holds for all 5 pairs. K_train / K_none is 12–19× for true reward and 2.6–3.0× for coin flip.
- **7B, step 3:** G1 fails for `random150` (1.32×, CI 1.23–1.45) and passes for `format150` (3.05×) and `gt150` (2.35×). G3 fails: Spearman +0.07 over 12 points.
  - 7B KL is 10–100× larger than 1.5B KL in every format. For example, K_none for `random150` is 0.024, against 0.0002 at 1.5B.
- **Wording from now on:** "context-dependent update", not "gated", until the part of the context that switches it on is located.

**C1. Random-update baseline** (does the KL ratio belong to the learned update, or to how sensitive Base is in each format?)
- For each pair, build Base + R: in every weight tensor, R is a Gaussian direction scaled to the Frobenius norm of that tensor's true update (trained − Base, computed in fp32 at 1.5B and from the bf16 weights at 7B).
- Compute K_t for Base + R exactly as for the trained model (fixed text, all 6 formats).
- Pairs: 1.5B `edge_v2_s0`, `edge_v2_s17_shaot`, `coin_s2`; 7B `gt150`, `random150`. Random seed 0.
- **Rule:** the context-dependence belongs to the learned update if the trained model's K_train / K_none exceeds the norm-matched random update's ratio by at least 2×, with the bootstrap CI of the log difference above 0.
- One caveat is fixed now: a norm-matched Gaussian direction is functionally much weaker than a learned update, so its absolute KL may sit near the bf16 floor. A **scaled** random update (norm multiplied until its K_ours matches the trained model's K_ours within a factor of 2, by doubling) is also reported, and the rule is applied to it as well. Both are reported, and the scaled one is primary if the unscaled K is below 1e-5.

**C2. Base per-token entropy by format** (H_t, mean over the same response tokens), reported next to K_t, together with K_t / H_t.

**C3. Which part of the template switches the update on** (1.5B; fixed text only)
- Components of `qwen-boxed`: S = the system turn ("You are a helpful assistant."), M = the chat markers (`<|im_start|>user`, `<|im_end|>`, `<|im_start|>assistant`), I = the boxed instruction in the user turn.
- All 8 on/off combinations.
  - Without M, S becomes a plain-text first line, and the prompt ends with "\n" before the response.
  - With M and without S, there is no system turn.
- Pairs: `edge_v2_s0`, `edge_v2_s2`, `coin_s2`.
- For `edge_v2_s17_shaot` (`qwen25-math-cot`, where the instruction *is* the system prompt): S × M, 4 combinations.
- Also at 7B for `gt150` and `random150`: S × M, 4 combinations.
- **Reported:** K and the layer profile A(l) per combination.
- **"The switch":** the smallest set of components whose presence recovers ≥ 75% of K_train relative to K_none: (K_combo − K_none) / (K_train − K_none). Descriptive.

**C4. Causal test: mixed-template training** (1.5B, our recipe)
- True reward, `edge_train_v2`, seeds 17–20.
- `TRAIN_TEMPLATE=mixed:qwen-boxed+none+qwen-fewshot4`: one template per training prompt, drawn uniformly and fixed per prompt.
- Few-shot prompts get the eval stop string "\n\nQuestion:".
- The reward is unchanged (boxed answer, `grade_completion`).
- Evaluated on the 150 problems under all 5 templates, and with the step-3 KL test.
- **Predictions:**
  - **M1:** the mean gain under `none` (against Base under `none`) is > +0.02, with the t-interval over the 4 seeds excluding 0. Every current 1.5B run gains +0.001 to +0.004 there.
  - **M2:** K_ours / K_none < 3 (the true-reward `qwen-boxed` runs are 12–15).
- **Readings:**
  - M1 fails while the gain under `ours` is still > +0.07: the `none` null is a property of that format (for example Base near its ceiling there), not of context-dependence.
  - M1 holds: the null came from training in a single context.

**C5. Sharpening vs correction** (7B, inference only; `MATH-500`, all 5 templates)
- For each template, Base's majority answer per problem comes from its 64 samples, with all correct samples counted as one answer.
- Problems are split into Base-majority-right (BR) and Base-majority-wrong (BW).
- For `majority150`, `incorrect150`, `gt150`, `format150` and `random150`, report:
  - the gain on BR and on BW
  - each stratum's contribution to the total gain (stratum gain × stratum share)
- **Prediction (P7):** for the self-consistency rewards (`majority150`, `incorrect150`), the BW contribution is smaller than `gt150`'s. Paired bootstrap over problems, under the training template and averaged over the 4 off-templates.
- **Reading:** if the self-consistency rewards gain mostly on BR while `gt150` also gains on BW, then "transfers as well as ground truth" hides two different mechanisms, sharpening versus correction.

**Step 4 additions:**
- Check (done before training): Shao's code builds the prompt with the tokenizer's chat template and no extra system prompt or suffix (`ttrl/datasets/prompts_dataset.py`, `preprocess_data`). Qwen2.5-Math-1.5B and -7B ship the same default system prompt, so training is under `qwen25-math-cot` at both sizes.
- The recipe checkpoints also get the step-3 KL test and C1.

## Amendment 2 (2026-11-22 ~02:30 IST)

Written before any result named here existed. At that time, the recipe run random_s1 was at rollout step ~5 of 150, and random_s2 and gt_s1 had not started.

**Already seen:**
- C1–C5 results.
- 1.5B checkpoints are stored in fp32, but every eval (vLLM) and every KL and control forward pass ran in bf16.
- After the bf16 cast, the 1.5B update keeps 46% of its norm. Only 6% of weights differ from Base, and the rounded update has cosine 0.35 with the fp32 update (`edge_v2_s0` and `edge_v2_s17_shaot`).
- 7B checkpoints are released in bf16, so there the evaluated model is the released one.

**R1. Recipe or size, for where the update acts** (adds to step 4; same KL protocol as step 3, fixed text, bf16, as for every other pair)
- **Statistic:** K_shaotmpl / K_none for each random-reward recipe checkpoint (`shao15_random_s1_step150`, `shao15_random_s2_step150`), with its bootstrap 95% CI over problems.
- **Reference points:**
  - 7B random150: 1.32.
  - Our 1.5B coin-flip runs: 2.6–3.0.
  - The cut is their geometric midpoint, 1.84.
- **Rule:**
  - A seed is "7B-like" if its CI lies entirely below 1.84, and "1.5B-like" if entirely above.
  - Both seeds 7B-like: the recipe (KL 0, lr 5e-7 with 8 updates per rollout batch, 64×16 rollouts) produces the update that reaches every format.
  - Both 1.5B-like: model size does.
  - Anything else: inconclusive.
- **Guard:**
  - A near-null update also has a ratio near 1 (a norm-matched random update gives 0.9).
  - So the "recipe" reading also requires K_shaotmpl of the random checkpoints to exceed our 1.5B coin-flip runs' K_shaotmpl (4.1e-4 for `coin_s17_shaot`).
  - Otherwise the result is reported as "update too small to classify".
- **Descriptive:** the same ratio for `gt_s1` (7B gt150: 2.35), and C1 (trained ratio ÷ norm-matched random ratio) for all three.
- **Export check before any of this is used:** relative weight change ‖W_exported − W_base‖/‖W_base‖ in 1e-5–1e-2. Outside that range the export is broken (Shao's export loads with `strict=False`).

**R2. fp32 check of the 1.5B context-dependence claims** (1.5B, `edge_v2_s0`, `edge_v2_s17_shaot`, `coin_s2`)
- The step-3 KL test repeated with Base and trained models both in fp32.
- Accuracy repeated in fp32 for `edge_v2_s0` and `edge_v2_s17_shaot`, under the training template and `none`, with 64 samples on the 150 problems.
- **Holds:**
  - The fp32 ratio for each true-reward pair is > 5 (bf16: 12–19). This is a fixed number rather than a CI comparison, because the bf16 and fp32 numbers share problems and text.
  - The fp32 gain under `none` is < +0.02 for both runs.
- **Fails:** either condition fails. Then the 1.5B context-dependence is reported as partly a property of the bf16-rounded model.

**R3. Does RL recover the template cost?** (inference only)
- Split-half, to keep shared sampling noise out of the correlation: Base's 64 samples per problem are split into A (samples 0–31) and B (32–63).
- **1.5B** (runs `edge_v2_s0`, `edge_v2_s2` trained under `ours`; `edge_v2_s17_shaot`, `edge_v2_s18_shaot` trained under `shaotmpl`; mean over runs within each group; 150 problems):
  - gain g_i = p_trained,train(i) − p^B_base,train(i)
  - cost c_i = p_base,none(i) − p^A_base,train(i)
- **7B** (5 checkpoints, train template `shaotmpl`, 500 problems):
  - template-specific part s_i = [p_ckpt,shaot − p^B_base,shaot] − [p_ckpt,none − p^B_base,none]
  - cost c_i = p^A_base,none − p^A_base,shaot
- **Predictions:**
  - **H1:** Spearman(g, c) > 0 with the bootstrap CI (over problems) excluding 0, for each 1.5B group; and Spearman(s, c) > 0 the same way, for each 7B checkpoint.
  - **H2 (specificity, 1.5B):**
    - In the regression g ~ p_base,none + p^A_base,train, the `none` coefficient exceeds the coefficient of the same regression with `fs4` in place of `none` (paired bootstrap, CI of the difference excluding 0).
    - This guards against `none` accuracy only proxying for difficulty.
- **Descriptive (headline figure):**
  - mean g in 5 bins of c
  - per-problem p_trained,train vs p_base,none, slope and intercept

**R4. What the 7B random update does without a template** (descriptive; existing `none` samples, Base vs random150, also gt150 for comparison)
- response length
- truncation rate (3,072 cap)
- answer rate
- code rate
- entropy of the per-problem answer distribution
- agreement with Base's majority answer
- the fraction of problems whose majority answer changes, split into right→wrong, wrong→right and wrong→other-wrong

**R5. Final-layer anomaly** (7B random150 and gt150, 1.5B `edge_v2_s0`; 40 problems, fixed text)
- Under transformers 5.19, the last `hidden_states` entry is already after the final RMSNorm, so the 0.7–0.9 in Section 6.15 was post-norm.
- **Recomputed:**
  - A(l) for the final decoder layer's pre-norm output (hook)
  - post-norm A with the top-k dims removed (k = 1, 2, 4, 8, 16), by Base's mean |h|
  - the centred-logit change ‖Δz − mean(Δz)‖ / ‖z_b − mean(z_b)‖
- **Reported:** the share of ‖Δh‖² in the top-k dims. Descriptive.

## Amendment 3 (2026-11-22 ~03:30 IST)

Written before any fp32 result (R2 jobs queued) and before any OLMo output.

**Reporting rule for precision:**
- Training rollouts were sampled by vLLM in bf16, so the bf16-rounded model is the one that generated the training data and the one that was evaluated.
- Where fp32 and bf16 disagree, both are reported, and the bf16 number is labelled as the deployed model.

**R2b. C1 in fp32** (1.5B `edge_v2_s0`, `edge_v2_s17_shaot`, `coin_s2`; `gating_controls.py`, size `1p5b_fp32`)
- Base, trained and Base + R models are all held in fp32, and R is added in fp32.
- Calibration is as in C1, against the fp32 trained K.
- The rule is unchanged: the trained ratio exceeds the norm-matched random ratio by ≥ 2×, with the CI of the log difference > 0, at scale 1 and at the KL-matched scale.

**Already seen (computed on CPU before R2b ran)**, survival of each update after rounding Base + ΔW to bf16 (`results/bf16_survival.txt`):

| Update | Norm kept | Cosine | Weights changed |
|---|---|---|---|
| Learned | 0.42–0.47 | 0.32–0.35 | 5–6% |
| Norm-matched Gaussian (scale 1) | 0.42–0.46 | 0.32–0.35 | 5–6% |
| Gaussian ×128 (×32 for `coin_s2`) | 1.00 | 0.97–1.00 | 75–95% |

So rounding treats the learned update and a norm-matched Gaussian alike. At the bf16 KL-matched scale the random direction survives intact, while the learned update does not.

**O. Second model family: OLMo-2-0425-1B base**
- The base tokenizer has no chat template and adds no BOS.
- OLMo-2-Instruct's template is `<|endoftext|><|system|>\n…\n<|user|>\n…\n<|assistant|>\n`. Its tags are plain text, not special tokens.
- **Templates** (`col864_eval/prompts.py`), all starting with `<|endoftext|>`:
  - `olmo-native` (training): system turn "You are a helpful assistant.", user turn = problem + "\n" + boxed instruction, then `<|assistant|>\n`. This mirrors `qwen-boxed`.
  - `olmo-raw`: the same words without tags. This is the S+I, no-markers combination of C3.
  - `olmo-none`: the problem only.
  - `olmo-fewshot4`: the Qwen few-shot format.
- Evals stop on `<|user|>` and `<|system|>` (plus "\n\nQuestion:" for few-shot).
- Grading, sampling and the 150-problem subset are as for Qwen 1.5B.

**Gate** (`scripts/olmo_gate.py`; training only if it passes):
- Base pass@1 ≥ 0.15 (lenient) under at least one of the 4 templates.
- ≥ 150 sibling-free pool problems with 1–3 of 8 correct under `olmo-native`. The pool is scored as for Qwen: N = 8, T 0.7, top-p 0.95, 2,048 tokens.
- **If it fails:** use Llama-3.2-3B base if gated access is available, otherwise drop the step and list "Qwen only" as a limitation. This step does not block R1/R2.

**If it passes:**
- **Training:** our 1.5B recipe (TRL GRPO, lr 1e-6, KL 0.01, 200 steps, 8 samples per prompt, 1,024 tokens) under `olmo-native`.
  - Edge set: 221 sibling-free pool problems with 1–3/8, seed-1 draw. If fewer than 221, all of them.
  - 4 true-reward seeds and 4 coin-flip seeds.
- **Evaluation:** the 4 templates (bf16, deployed). KL test, C1 and C3 run in fp32 from the start; S × M × I for `olmo-native` uses the OLMo tags.
- **Predictions** (each tested on the 4-seed mean with a t-interval):
  - **O1 (sanity):** true-reward gain under `olmo-native` > +0.03, CI excluding 0. If it fails, nothing below is interpreted.
  - **O2:** true-reward K_native / K_none > 2, with the bootstrap CI of the log ratio > 0, for at least 3 of 4 seeds (the replication of G1).
  - **O3:** true-reward transfer ratio to `olmo-none` < 0.3.
  - **O4:** per-problem Spearman(gain under `olmo-native`, Base cost) > 0, CI excluding 0, using the R3 split-half definition with cost measured against the best other Base template (highest mean Base pass@1 among `olmo-raw`, `olmo-none`, `olmo-fewshot4`).
  - **O5:** coin-flip gain under `olmo-native` has a 4-seed CI that includes 0.
- **Descriptive:** C1 ratio, C3 switch, best-template gain.

## Amendment 4 (2026-11-22 ~05:15 IST)

Written after the fp32 KL test (R2, KL part) and fp32 C1 (R2b) results, and before any Shao-recipe KL result, any bf16-weights result, and the fp32 accuracy evals.

**What prompted it (already seen):**
- In bf16 arithmetic, a norm-matched Gaussian update gives K ≈ 1.38–1.41e-4 under `ours` for all three pairs, whatever its norm. In fp32 the same perturbations give 1.5–2.7e-7, scaling with the norm.
- So bf16 teacher-forced KL has an arithmetic floor of about 1.4e-4 at 1.5B. The bf16 K_none of every 1.5B run (1.4–1.8e-4, Section 6.15) is at that floor.
- fp32 ratios K_train/K_none (fixed text):

  | Pair | fp32 | bf16 |
  |---|---|---|
  | `edge_v2_s0` | 17.9 | 15.0 |
  | `edge_v2_s17_shaot` | 31.0 | 18.6 |
  | `coin_s2` | 15.9 | 3.0 |

  The coin-flip bf16 ratio was floor-limited.

**New condition, `bf16w`:**
- Trained weights are rounded to bf16 (the deployed model), and the forward pass runs in fp32. Base is stored in bf16, so it is exact in fp32.
- Run for:
  - `edge_v2_s0`, `coin_s2`, `edge_v2_s17_shaot`, `coin_s17_shaot` (`1p5b_bf16w`)
  - the three Shao-recipe checkpoints (`1p5b_shaorec_bf16w`)
- fp32 is also added for `coin_s17_shaot`, mixed s17/s18 (`1p5b_fp32_more`) and the Shao-recipe checkpoints (`1p5b_shaorec_fp32`).

**Floor prediction:** under `bf16w`, K_none < 1.4e-4 for every pair. That would make the floor arithmetic, not a property of the rounded weights. If it fails, the floor belongs to the deployed model and the bf16 numbers stand as they are.

**R1 (recipe vs size), precision:**
- R1 is computed in all three conditions: bf16 (as pre-registered), `bf16w` and fp32.
- The classification rule and the 1.84 threshold are unchanged.
- The primary condition becomes `bf16w`. It is the deployed model measured without the arithmetic floor. The 7B reference ratios were measured in bf16, but 7B K values (≥ 1e-2) sit about 100× above the floor.
- The guard compares K_shaotmpl with `coin_s17_shaot` measured in the same condition, instead of the fixed bf16 value 4.06e-4.
- Where conditions disagree, all are reported (Amendment 3 rule).

**OLMo outcome (seen):** the gate failed.
- Base pass@1: native 0.025, raw 0.038, none 0.015, fs4 0.044.
- Pool: 111 sibling-free problems at 1–3/8.
- No Hugging Face token is configured on the cluster, so Llama-3.2-3B (gated) is not accessible. Per the plan, step 5 is dropped and "Qwen only" is listed as a limitation.

## Amendment 5 (2026-11-22 ~15:10 IST)

Written before:
- any Shao-recipe KL or accuracy result (the 3 runs are at steps 140, 18 and 18 of 150)
- the 7B bf16w jobs (195521–195525)
- the 1.5B bf16w control jobs (195526–195528)
- the mixed-template diagnostic run (D1) and the Qwen2.5-1.5B gate (Q2)

It supersedes Amendment 4's statement that "the classification rule and the 1.84 threshold are unchanged".

**Why R1 must change.**
- The 1.84 cut was the geometric midpoint of 7B random150 (1.32) and our 1.5B coin flips (2.6–3.0, bf16).
- The coin-flip values were set by the bf16 arithmetic floor (Amendment 4). In bf16w they are 34.8 (`coin_s2`) and 45.5 (`coin_s17_shaot`). So 1.84 no longer separates the reference points.

**Primary conditions, from now on, for the paper and for every rule below:**
- Accuracy: bf16 vLLM (the deployed model, which also generated the training rollouts).
- KL, C1 and C3: `bf16w` (weights rounded to bf16, forward pass in fp32). For C1 the random update is rounded to bf16 as well. At 7B, `bf16w` is the released bf16 weights in fp32 arithmetic.
- bf16-arithmetic and fp32-weights numbers are reported in an appendix table only.

**R1 (revised): does the recipe or the model size decide where the update acts?**
- **Statistic:** K_shaotmpl / K_none on fixed text, in `bf16w`, for `shao15_random_s1_step150` and `shao15_random_s2_step150`, with the bootstrap 95% CI over problems (`gating_kl.py`, size `1p5b_shaorec_bf16w`).
- **Reference points, all `bf16w`, fixed text:**
  - r7 = 7B random150 (size `7b_bf16w_random150`, job 195521)
  - c = geometric mean of the two 1.5B coin-flip ratios = √(34.84 × 45.47) = 39.80
- **Threshold:** T = √(r7 × c).
  - It is computed from job 195521 before the recipe KL output is opened.
  - If 195521 has not finished by then, r7 = 1.32 (bf16) is used, giving T = 7.25. The bf16w value is then reported as a check.
- **Rule:**
  - A seed is "7B-like" if its CI upper bound is < T, and "1.5B-like" if its CI lower bound is > T.
  - Both seeds 7B-like: the recipe decides where the update acts. Both 1.5B-like: model size does. Anything else: inconclusive.
- **Guard (kept):**
  - The "recipe" reading also requires each random checkpoint's K_shaotmpl (bf16w) to exceed `coin_s17_shaot`'s, 2.23e-4.
  - Otherwise the result is "update too small to classify".
- **Descriptive:**
  - `gt_s1`'s ratio vs 7B gt150 in bf16w
  - C1 in bf16w for all three (size `1p5b_shaorec_bf16w`, job 195528)
  - R1 in bf16 and fp32 (appendix)
- **Export check (unchanged):** relative weight change 1e-5–1e-2 and no missing tensors (`scripts/export_check.py`).

**7B checks (descriptive):**
- **(a)** 7B KL ratios in bf16w vs bf16. Expected to change by < 10%, since 7B K is 0.017–0.06 and the floor is ≤ 3e-4.
- **(b)** 7B C1 at scale 1 is floor-limited in bf16: random K is 2.8–3.1e-4 in every format, higher without a template, and nearly the same for both pairs whatever their update norm.
  - The bf16w scale-1 numbers replace them.
  - The KL-matched comparisons (random K 2.9e-2 and 6.9e-2) are expected to be unchanged.

**D1: Why does mixed-template training not attach to the bare format?**
- **Run:** seed 17 of the mixed-template configuration (`mixed:qwen-boxed+none+qwen-fewshot4`, same data, rewards and hyperparameters), rerun as `grpo_edge_v2_s17_mixed_diag_pragya`.
  - Logging: `logging_steps` 1, and the template of each step's prompt group.
  - Each optimizer step holds exactly one prompt group, so each step's gradient norm is that template's contribution.
- **Per template t (ours, none, fs4):**
  - n_t steps
  - mean reward
  - mean within-group reward variance
  - zero-variance group fraction
  - mean grad norm
  - G_t = share of Σ_steps ‖g‖² from t's steps
  - relative gradient weight w_t = G_t / (n_t / 200)
- **Readings for the bare format:**
  - **Data explanation:** w_none < 0.5. Bare-format steps contribute less than half their share of squared gradient.
  - **Resistant format:** w_none ≥ 0.8, and the diagnostic run reproduces the null (bf16 gain under `none` ≤ +0.01).
  - Otherwise: partial. Report the numbers.
- **Descriptive:** the same per-template table for the original 4 mixed runs where the existing logs allow it (rewards and zero-variance only; their grad norm was logged every 5 steps).

**Q2: Qwen2.5-1.5B (general, not Math) as a non-math-pretrained control.**
- This is the same family, so it does not replace the second-family limitation. It tests whether the effects need math-specific pretraining.
- **Gate (as for OLMo):**
  - Base pass@1 ≥ 0.15 (lenient) on the 150 problems under at least one of `qwen-boxed`, `none`, `qwen25-math-cot` and `qwen-fewshot4`
  - and ≥ 150 sibling-free pool problems at 1–3/8 under `qwen-boxed` (N = 8, T 0.7, top-p 0.95, 2,048 tokens)
- **If it passes:**
  - Training and evaluation: our recipe under `qwen-boxed`, 4 true-reward and 4 coin-flip seeds; 5-template evals in bf16; KL, C1 and C3 in bf16w.
  - O1–O5 as in Amendment 3, with `qwen-boxed` in place of `olmo-native`, `none` in place of `olmo-none`, and the best other template among `none` / `qwen25-math-cot` / `qwen-fewshot4` for O4.
  - Added **O2b:** coin-flip K_train / K_none > 2 with the CI of the log ratio > 0 for at least 3 of 4 seeds. This is the "every update is context-dependent" claim.
