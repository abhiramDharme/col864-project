# Pre-registered rules: analysis of Shao et al.'s released 7B checkpoints

Written 2026-11-20, before any 7B checkpoint eval or 7B probe had produced a result.
The only 7B result already seen is our own 7B Base eval on 150 problems (pass@1 0.496, answer rate 0.883).

## Models and harnesses

**Models.** `Qwen/Qwen2.5-Math-7B` (Base) and four checkpoints from
`stellalisy/rethink_rlvr_reproduce-<reward>-qwen2.5_math_7b-lr5e-7-kl0.00-step<k>`:

| Tag | Reward | Step |
| :--- | :--- | :---: |
| `random150` | random | 150 |
| `random100` | random | 100 |
| `gt150` | ground truth | 150 |
| `format150` | format | 150 |

**Harnesses.** All use the full MATH-500 (500 problems) and 3,072 tokens.

| Harness | Template | Decoding |
| :--- | :--- | :--- |
| `ours` | `qwen-boxed` | N=64, T=0.7, top-p 0.95 |
| `shaotmpl` | `qwen25-math-cot` (Shao's template) | N=64, T=0.7, top-p 0.95 |
| `shaogreedy` | `qwen25-math-cot` | greedy, n=1 |

**Primary harness:** `shaotmpl`, because it is the setting in which the gain was claimed. `ours` is
the robustness check.

## Q1. Reproduction and step count (descriptive)

- Report greedy pass@1 for every model next to Shao et al.'s reported numbers: Base 49.4; random
  +21.4; the reward table's values.
- The reported gains come from training curves that run to step 300. The released random-reward
  checkpoints stop at step 150. So any shortfall is reported as "step 150, not 300", not as a failed
  reproduction.

## Q2. Answering more often vs. answering better

Per problem i:
- a_i is the answer rate.
- q_i is the accuracy among answered samples.

The problem-stratified decomposition (the same code as `decode_control.py`) is:

> Δpass@1 = mean_i[(a'_i − a_i)·q_i] + mean_i[a'_i·(q'_i − q_i)] + residual

The q term is taken only on problems where both models answer at least 4 of 64.

- Reported for each checkpoint against Base, under both N=64 harnesses.
- **Format comparison:** the random checkpoint's accuracy term minus the format checkpoint's accuracy
  term, with a paired bootstrap 95% CI over problems (2,000 resamples).
- If the random checkpoint's answering term is at least 75% of its total gain, I will say its gain is
  mainly termination/format, as at 1.5B. If its accuracy term's CI excludes the format checkpoint's
  accuracy term, the random reward does something beyond format.

## Q3. Memorization-conditioned gains

**Memorization score M_i** comes from the 7B Base prefix probe: greedy continuation of the first 40,
60 or 80% of the problem text.
- **Primary score, fixed now:** M_i = mean of the ROUGE-L between continuation and true tail at
  40, 60 and 80%.
- **Secondary scores:**
  - `exact_trunc` at 60% (the continuation starts with the exact true tail; Wu et al.'s metric)
  - `answer_correct` at 40% (the model answers correctly when shown only 40% of the problem)

**Regression,** per checkpoint and harness:

> gain_i = b0 + b1·M_i + b2·p_i + b3·p_i² + e_i

- gain_i is that checkpoint's pass@1 on problem i minus Base's.
- p_i is Base pass@1 on that problem, with a quadratic term because gains are bounded by the ceiling.
- Inference uses a bootstrap over problems (2,000 resamples) for b1 and its 95% CI.
- The partial correlation of gain with M given (p, p²) is also reported.

**Predictions:**
- **P3a (memorization account, Wu et al.).** For `random150`, b1 > 0 and its CI excludes zero.
- **P3b (specificity).** b1(random150) − b1(format150) > 0, using a paired bootstrap over problems.
  This separates "random reward retrieves memorized answers" from "any reward that fixes termination
  helps the problems Base already nearly knows".
- **Secondary:** the same regression with the answering term per problem, (a'_i − a_i)·q_i, as the
  outcome instead of gain_i. This shows whether memorization predicts terminating, answering
  correctly, or both.

**Holm correction** over the three memorization scores, for P3a only.

**1.5B comparison:** the corrected probe is re-run on 1.5B Base (`contamination_summary_1p5b_v2.json`).
I report the distribution of M at each size, and the fraction of problems with `exact_trunc` at 60%.

## Q4. Sharpening

- Base majority answer: the most common answer among its 64 samples. All samples graded correct are
  treated as one answer.
- maj@64 = the fraction of problems whose majority answer is correct.

**Predictions:**
- **P4a (pure sharpening).** pass@1(random150) is no higher than Base maj@64, and the two are close.
  I report the difference with a bootstrap CI.
- **P4b (same answers).**
  - Agreement = the fraction of a model's answered samples that give Base's majority answer.
  - Base's own agreement is measured on samples 33–64, with the majority taken from samples 1–32, so
    that it is not inflated by self-inclusion.
  - Sharpening predicts that agreement rises, *including on problems where Base's majority answer is
    wrong*.
  - If the random checkpoint instead gains on problems where Base's majority is wrong, it is not only
    sharpening.

## Q5. Code reasoning controlling for termination

- Code rate (a ```` ```python ```` block) among **answered** samples only.
- Reported for each model, together with the raw code rate.
- Shao et al.'s claim predicts that `random150` has a higher code rate than Base even among answered
  samples. Our 1.5B result predicts the raw code rise mostly disappears once only answered samples
  are counted.

## Q6 (optional). Weight deltas

Cosine between (checkpoint − Base) deltas, per tensor and overall. This runs only if the checkpoints
are stored in fp32; bf16 deltas at lr 5e-7 are mostly rounding noise.

## Not done

No training and no recipe ablation. The checkpoints are single runs, so nothing here measures seed
variance at 7B.
