# Pre-registered rules: template sweep, transfer, and the 1.5B template test (tracker Section 6.14)

Written 2026-11-21, before any eval in this batch produced a result.

**Already known when this was written** (Section 6.13): the `qwen-boxed` and Shao-template results for
7B Base, `random150`, `gt150` and `format150`. Those numbers motivated this sweep, so they are not
counted as confirmation of anything below.

**Protocol note:**
- `qwen-boxed` has been this project's evaluation template since Oct 19. It is recorded in
  `col864_eval/prompts.py`, the Oct 20 tracker entries, and every 1.5B result.
- It was not chosen after seeing any 7B result.
- `qwen-boxed` is the SimpleRL-Zoo template. Shao et al. v2, Table 4 lists it, with "Assistant"
  capitalized in the system prompt.

## Templates (all zero-shot unless noted)

| Name | What it is | Source |
| :--- | :--- | :--- |
| `none` | the raw problem text, no template | Wu et al. (2507.10532), "w/o Template" |
| `qwen-boxed` | system "You are a helpful assistant."; user = problem + "Please reason step by step, and put your final answer within \boxed{}." | SimpleRL-Zoo / Yue et al.; our protocol |
| `qwen25-math-cot` | system "Please reason step by step, and put your final answer within \boxed{}."; user = problem | Qwen default; **Shao et al.'s training and evaluation template** |
| `sober` | the Sober `MATH_QUERY_TEMPLATE`, verbatim, with Qwen's chat template (default system prompt auto-prepended) | Hochlehnert et al. (2504.07086), `bethgelab/sober-reasoning` |
| `qwen-fewshot4` | the Qwen2.5-Math eval repo's `cot` format ("Question: …\nAnswer: …", splitter "\n\n\n"), first 4 of `examples["math"]`, stop on "\n\nQuestion:" | `QwenLM/Qwen2.5-Math` `evaluation/` |

**Settings, identical across templates:**
- 64 samples, T 0.7, top-p 0.95, 3,072 new tokens, sampling seed 0, full `MATH-500`
- the few-shot jobs run with `max_model_len` 5,120, so the prompt does not eat the 3,072-token budget

**Grading** (primary, all templates):
- Use the last `\boxed{…}` if present.
- Otherwise use the text after the last "answer is" (for example "The answer is X" or "the final answer is: X"), up to the end of the line, with `$` and a trailing period stripped.
- Then apply the same `answers_equal` as everywhere else.
- The fallback is needed because the few-shot and no-template prompts do not ask for a box.
- Boxed-only grading is also reported.

Pass@1 is the mean over problems of the correct fraction among 64 samples.

## Q1. Per-template and best-template gains

**Models:**
- 7B Base
- `random150`, `random100`
- `gt150`, `format150`
- the Q4 checkpoints, when available

**Per-template gain:** G_t(m) = pass@1_t(m) − pass@1_t(Base), with a bootstrap 95% CI over problems
(2,000 resamples).

**Best-template gain** (the question Chandak et al. raise):
- B(m) = max_t pass@1_t(m) − max_t pass@1_t(Base), with each model allowed its own best template.
- The bootstrap redoes the max inside each resample.
- This asks whether RL beats a Base that has been prompted as well as possible, among these five.

## Q2. Transfer to templates not used in training

- The training template for all of Shao's checkpoints is `qwen25-math-cot`.
- Transfer ratio for model m on template t: T_t(m) = G_t(m) / G_train(m).

**Predictions** (the "spurious-reward gain is mostly adaptation to the training prompt" hypothesis):
- **P2a.** The mean of T_t over the four off-training templates is lower for `random150` than for `gt150`.
  - Paired bootstrap over problems, 95% CI of the difference excludes 0.
  - Also reported for `format150`.
- **P2b.** `gt150` gains, with CI > 0, on all five templates. This is the "real capability shows up whatever the prompt" side.
- **P2c.** On at least 3 of the 4 off-training templates, `random150`'s gain CI includes 0 or is below `format150`'s.

**The critical case is `none`** (Wu et al. report "noticeably boost" for random reward at 7B):
- I report G_none(`random150`) and its CI regardless of outcome.
- Wu's own RL training template is not stated in the text read so far. If `random150` gains under `none`, I will check their code (`wumingqi/LLM-Math-Evaluation`) for the template they trained with before interpreting the result.

## Q3. The 1.5B test (our recipe, Shao's template)

**Step 1 (eval only).** Run 1.5B Base on our 150-problem protocol subset under all five templates.

**Go/no-go rule for training:**
- Base under `qwen25-math-cot` must have lower pass@1 than under `qwen-boxed` *and* a higher cap rate.
- If yes, go to step 2.
- If not, stop, and report that the template cannot explain the 1.5B result.

**Step 2 (training, only if go).**
- Coin-flip reward with our recipe and `edge_train_v2` prompts, unchanged except that the training prompts are rendered with `qwen25-math-cot`.
- Seeds 17–32 (16).
- Each run is evaluated on the 150 problems under both `qwen25-math-cot` and `qwen-boxed`.

**Predictions:**
- **P3a.** The mean gain under `qwen25-math-cot` (against Base under the same template) is > 0, with the t-interval excluding 0.
- **P3b.** The gain under `qwen25-math-cot` exceeds the gain under `qwen-boxed`. Paired across seeds, t-interval excluding 0.
- **Control:** our existing 32 `qwen-boxed`-trained seeds give +0.011 under `qwen-boxed`. The same 32 seeds are *not* re-evaluated under the Shao template unless step 2 runs, in which case 8 of them are, as a cross-check.

## Q4. Training trajectory and other spurious rewards

**Additional released checkpoints:**
- `incorrect` and `majority_vote` at step 150
- `format` and `ground_truth` at steps 50 and 100

Each is evaluated under all five templates.

**Reported (descriptive, no test):**
- The template-specific part of the gain, G_train − mean of the off-template G, against step (50/100/150), for format and ground truth. Does it appear by step 50 and plateau?
- Transfer ratios of `incorrect150` and `majority_vote150` next to `random150`, `format150` and `gt150`.

## Q5 (later). Clean benchmark

The same models and templates on a benchmark that postdates the model or perturbs `MATH`, such as
MATH-Perturb or AIME 2025. Its design will be fixed in a separate note before it runs.

## Not done

- No new 7B training.
- Shao et al.'s Fig. 19 (training and evaluating on the same alternative prompt) is not re-run. It is cited.

## Amendment 1 (2026-11-21, written before any new-template result existed)

Added after external review. Only the Section 6.13 results (`qwen-boxed` and the Shao template) were
known when this was written.

**A1. Best-template gain, split-half version (replaces the in-sample max as the primary number).**
- For each of 1,000 random half-splits of the problems:
  - pick each model's best template on half A (RL and Base chosen separately)
  - score both on half B
  - take the difference
- Report the mean difference over splits.
- The CI comes from a bootstrap over problems, with a fresh split inside each resample.
- The in-sample max is still reported for reference.

**A2. Hand-check of the fallback grading** for `none` and `qwen-fewshot4`:
- Read 20 Base and 20 `random150` samples under `none`, and 20 Base under `qwen-fewshot4`.
- Check that the extracted answer belongs to *this* problem, not to a new "Problem:" or "Question:" block the model invents.
- If at least 2 of 20 are wrong for that reason, the text is cut at the first new-problem marker before extraction (`\n\nProblem:`, `\nProblem:`, `\n\nQuestion:`, `\nQuestion:`, `\n\n\n`), for that template, for every model. This is decided before looking at any gain.
- Already checked: none of the 4 few-shot examples overlaps `MATH-500`. There is no exact match, and the maximum 8-gram overlap is 0.

**A3. Shao et al.'s Fig. 19, read from the published SVG panels.**
- Each panel has three curves.
  - The legend order is Ground Truth, Format, Random.
  - The colours are assigned by matching the default-prompt panel to the main-text numbers: random ends near 0.71, about +21; format near 0.63–0.65.
- Approximate MATH-500 values (smoothed curves, ±0.02) at step 0 → step 150:

| Template | Base at step 0 | random | format | ground truth |
| :--- | :---: | :---: | :---: | :---: |
| Default | 0.49 | 0.71 | 0.65 | 0.78 |
| Math Problem: | 0.56 | 0.72 | 0.70 | 0.78 |
| SimpleRL-Zoo (≈ `qwen-boxed`) | 0.63 | 0.66 | 0.71 | 0.78 |
| Sober | 0.62 | 0.71 | 0.69 | 0.79 |
| lipsum | 0.69 | 0.71 | 0.68 | 0.77 |

- So random reward was trained under every template, each time evaluated with its own training template.
- It ends at 0.66–0.72 whatever the template, so its gain is roughly a shared level minus where the template starts Base.
- This is cited as context, not re-run.

**A4. Q3 additions, if go:**
- 2 true-reward seeds trained with `qwen25-math-cot`, as a reference.
- All 16 coin-flip seeds and the 2 true-reward seeds evaluated under all five templates (150 problems), not two.
- P3a and P3b are unchanged. The five-template transfer ratios at 1.5B are reported descriptively, next to the 7B ones.

**A5. Q5 design: clean benchmark.**
- **Data:** MATH-Perturb Simple and Hard (`Kaffaljidhmah2/MATH-Perturb`, 279 problems each, all Level 5, perturbed from MATH train and test problems).
  - Stored as `data/math_perturb_{simple,hard}.jsonl`.
  - AIME 2025 is not used: with 30 problems, one problem is 3.3 points.
- **Models:** 7B Base, `random150`, `format150`, `gt150`.
- **Settings:** five templates, 64 samples, otherwise the same.
- **Reported:**
  - the per-template gain on each split
  - the split-half best-template gain
  - the transfer ratio, compared with `MATH-500`
- **Prediction (P5):** `gt150`'s gain survives on MATH-P-Hard under every template, with CI > 0. `random150`'s best-template gain on MATH-P-Hard is at most its `MATH-500` best-template gain.

## Amendment 2 (2026-11-21, after the 1.5B go/no-go, before any 1.5B training or 7B new-template result)

**Already seen at the time of writing:** 1.5B Base on the 150-problem subset (pass@1 with fallback grading, answer rate, cap rate).

| Template | pass@1 | answer rate | cap rate |
| :--- | :---: | :---: | :---: |
| `qwen-boxed` | 0.422 | 0.757 | 0.238 |
| `qwen25-math-cot` | 0.286 | 0.657 | 0.347 |
| `none` | 0.525 | 0.894 | 0.017 |
| `sober` | 0.376 | 0.895 | 0.191 |

- **Go/no-go: GO.** Under Shao's template Base has lower pass@1 and a higher cap rate.
- Without a template, 1.5B Base is its strongest (0.525). In 6 spot-read samples it ends with EOS after a normal solution. The A2 hand-check still applies.

**A6. Few-shot context limit.**
- Qwen2.5-Math has 4,096 positions, so `max_model_len` 5,120 is not allowed (the first 4-shot job failed on this).
- `qwen-fewshot4` keeps 4 shots. Each request's new-token budget is min(3,072, 4,096 − prompt length − 8). All other templates keep 3,072.
- The 4-shot cap rate is therefore not directly comparable with the other templates, and I will report the mean budget.

**A7. 1.5B training runs (step 2 of Q3).**
- 16 coin-flip runs (`grpo_edge_random_v2`, seeds 17–32, reward seed = seed) and 2 true-reward runs (`grpo_edge_v2`, seeds 17–18).
- All are trained with `TRAIN_TEMPLATE=qwen25-math-cot`, suffix `_shaot_pragya`, recipe otherwise unchanged.
- Each is evaluated on the 150 problems under all five templates.
- **Cross-check (A4):** existing `qwen-boxed`-trained runs, evaluated under the other four templates:
  - coin flip, seeds 2–9 (8 runs)
  - true reward, `Edge v2` seeds 0 and 2
- Base for the 1.5B gains: 1.5B Base under the same template, on the same 150 problems.
- **P3a and P3b are unchanged.** P3a: the mean coin-flip gain under `qwen25-math-cot` is > 0. P3b: it exceeds the gain under `qwen-boxed`, paired across seeds.
