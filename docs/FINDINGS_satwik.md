# Novel findings (COL864 project)

Scope: results we judged both meaningful and not found in prior work. Novelty is "not found in a shallow literature
search" (Shao et al. 2506.10947; Wu et al. 2507.10532; Chandak et al., LessWrong; Yao et al.), not "proven absent".
Check the Shao et al. appendix and citing papers before claiming priority. Details and sources: `PROJECT_TRACKER.md`
(Sections 6.13-6.15), `paper/draft_nov21/main.tex`.

Excluded as overlapping prior work: "RL gains are template-bound" and "Base's baseline under Shao's template is weak"
(Wu et al., Chandak et al.); memorization (Wu et al.; ours is a null result).

## 1. The size gap in random-reward accuracy survives fair evaluation, but is much smaller
Fair evaluation = each model scored under its own best test template, chosen on half the problems and scored on the
other half (1,000 splits); the same method at both sizes. 1.5B used Shao et al.'s exact OpenRLHF recipe
(rollout 64 x 16, lr 5e-7, no KL, step 150), 150-problem subset; 7B used Shao's released checkpoints, full MATH-500.

| Gain vs Base | 1.5B, Shao recipe | 7B, Shao checkpoints |
|---|---|---|
| Random, under Shao's training template | +0.018, +0.091 (2 seeds) | +0.202 |
| Random, best template | +0.001, +0.001 | +0.055 [+0.030, +0.077] |
| Ground truth, best template | +0.100 (1 seed) | +0.153 |

- Under the training template the gap is +0.20 vs ~+0.05. Under fair evaluation it is +0.055 vs ~0. Most of the
  famous +0.20 is evaluation (7B Base scores 0.408 under Shao's template, 0.565 with no template), but a real gap remains.
- Why 1.5B is ~0 under fair evaluation: 1.5B Base is best with no template (0.525) and the random runs leave the
  no-template score unchanged (0.526). All of the 1.5B random gain sits under chat templates where Base starts lower.
- Recipe: under the training template, Shao's recipe gives about +0.05 at 1.5B vs +0.004 for our TRL coin flip
  (16 seeds), so the recipe matters for the template-specific gain. Under fair evaluation both recipes give ~0.
- More 1.5B seeds would tighten the same-template number (seeds differ by 0.07), but both seeds give +0.001 under
  fair evaluation, so extra seeds are unlikely to change the fair-evaluation comparison.
- Prior work found: no size comparison under a common fair evaluation, and no 1.5B run with Shao's own code
  (Chandak et al. corrected the 7B Base number only; Wu et al. did not compare sizes).
- Caveat: 1.5B uses 150 problems, 7B uses 500.

## 2. Code-reasoning frequency does not explain random-reward gains
- Shao et al. measure code frequency over all samples (Base 0.653 -> random 0.793 under Shao's template, 64 samples).
- Over answered samples only: Base 0.757, random 0.808, GT 0.784, format 0.808 (64 samples); greedy: 0.831 / 0.832 /
  0.789 / 0.797. About two-thirds of the raw rise is answering more often.
- Code-rate rise ordering does not match gain ordering (GT gains most, rises least).
- Strongest test (1.5B, 32 coin-flip seeds, randomized): raw correlation between code rate and gain r = +0.82;
  partial correlation controlling for answer rate = -0.07.
- Wording: "no support for code reasoning as the mechanism". Not "ruled out": answered-only code rate still rose
  +0.051 under Shao's template, and an unchanged frequency does not exclude accuracy changes.
- Prior work found: none testing answered-only code rate or this randomized partial correlation.

## 3. Released checkpoints evaluated under several templates (7B)
- Same Shao checkpoints, five test templates, full MATH-500, 64 samples.
- Shao's +0.202 for random is a same-template difference. Each model's own best template (chosen on one half of
  the problems, scored on the other, 1,000 splits): random +0.055 [+0.030, +0.077], format +0.094, GT +0.153.
- Base is best under no template (0.565) vs 0.408 under Shao's.
- Transfer ratios (random 0.26, format 0.39, GT 0.47) are a restatement of the template-specific split and their
  CIs are unchecked; appendix only, not a finding.
- Prior work found: Chandak et al. corrected Base baselines only and did not re-evaluate RL checkpoints.

## 4. Where random reward's +0.202 comes from (7B, Shao's template, 64 samples)
Answered = sample with an extracted answer. Counts: Base 25,893 / 32,000 = 80.9%, random 30,485 / 32,000 = 95.3%.
Code answer = answered sample with a ```python block. Script `scripts/code_split_7b.py`, `results/code_split_7b.json`.

Four-part split, pooled over samples, order-free (Shapley average over the 24 orderings):

| Reward (gain) | Answering more | Shift to code | Code answers more accurate | Text answers more accurate |
|---|---|---|---|---|
| Random (+0.202) | 41% | -1% | 30% | 30% |
| Format (+0.250) | 44% | 0% | 33% | 23% |
| GT (+0.311) | 33% | 0% | 46% | 21% |

- Accuracy among answered: code 0.523 -> 0.608, text 0.440 -> 0.780 (random). Text is ~19% of answers, so the two
  contribute about equally in points. The shift-to-code term is -1% to +1% under every ordering tried.
- The answering share depends on the decomposition. All versions are exact (no residual); for random:
  pre-registered per-problem at Base accuracy 27% (item 4 of the earlier list, `shao7b_analysis.py`); per-problem at
  trained accuracy 49%; pooled at Base accuracy 36%; pooled order-free 41%.
  Two causes: (1) ordering, which term is evaluated at the Base vs trained accuracy (interaction of more answers and
  higher accuracy); (2) pooling: per problem, newly finished answers fall on problems where Base was less accurate,
  so per-problem weighting lowers the answering share (36% -> 27% at Base accuracy).
- Every version is below the pre-registered 75% threshold, so "random is not mainly termination" holds regardless.
  Report the pre-registered 27% as the test, with the 27-49% range; use the order-free 41% for the four-part table.
- Caveat: pooled code/text accuracies mix problems; which problems get text answers changes after training. Within
  the same problem, code minus text accuracy goes from +0.074 [+0.052, +0.096] (Base) to -0.061 [-0.088, -0.033]
  (random).
- Prior work found: none. Not comparable row-for-row with Abhiram's LoRA runs (different recipe and template).

## 5. Where the update acts differs with size (KL; separate from item 1)
- Full-vocabulary KL(trained || Base) on Base-generated text, per training/test template (bf16w).
- 1.5B (Shao recipe) ratio of KL under training template to KL with no template: random 12.3 / 17.6, GT 21.8.
  7B: random 1.3, GT 2.4, format 3.2. The 7B update is about as large with a bare prompt (2.3e-2) as with the
  training template; at 1.5B the bare-prompt KL is tiny (~7e-5).
- 1.5B update is real: 7-14x a norm-matched random update, yet gives ~+0.05 accuracy.
- 7B random checkpoint is no more context-dependent than a matched random update (0.45); GT is (2.02).
- Pre-registered R1 rule on this KL ratio: the Shao-recipe 1.5B runs (12.3, 17.6) classify as 1.5B-like, not
  7B-like (threshold T = 7.27), so where the update acts follows model size, not recipe. This is a statement about
  the update, not about accuracy (item 1).
- The 1.5B GT ratio depends on precision (fp32 7.2 vs bf16w 21.8). This is unexplained; report both.
- Limits: 2 random seeds and 1 GT seed at 1.5B, 1 checkpoint per reward at 7B, n = 150 problems for KL.

## 6. Base representation distance does not explain the size difference (pre-registered negative)
- Hypothesis: Base 1.5B holds training-template and no-template states further apart than Base 7B, so its update
  stays template-bound. Result: the opposite. Cosine distance (Shao's template vs none, response tokens, layers
  1-28): 1.5B 0.0079, 7B 0.0167, difference -0.009 [-0.014, -0.005]; relative L2 agrees.
- Within each model, formats Base holds closer to the training template get a larger KL share (Spearman +0.90 at
  1.5B, 7B, Qwen2.5-1.5B), but with five formats this is mostly chat formats vs none/fs4.
- `results/prereg_base_repr.md`, `results/base_repr.json`.
