# Pre-registration: does Base's own representation of the template predict where the RL update acts?

Written 2026-11-24, before any distance below was computed. Script: `scripts/base_repr_dist.py`; its checksum and
this file's go in `logs/prereg_base_repr.sha256` before `compute` is run. Time-box: forward passes only, no training.

## Hypothesis
The 1.5B update stays tied to the training template because Base 1.5B already represents the response under the
training template far from how it represents it under no template; at 7B the two states are close, so the update
lands in shared machinery. (Connects to Persona-Hierarchy-style context representations.)

## Measurement (Base models only)
- Same setup as the KL experiment (`gating_kl.py`): MATH-500 first 150 problems of the model's Base-sample file,
  "fixed" text = Base sample 0 under `ours`, truncated to 1024 tokens, teacher-forced under each of the six formats
  (ours, shaotmpl, sober, chat-nosys, none, fs4). Response token ids are identical across formats.
- Forward pass in fp32 (Base weights are stored in bf16, so fp32 is exact).
- For format X and training template T, at layer l = 1..L (hidden_states[1..L]; layer 0 = embeddings is excluded
  because identical tokens give identical embeddings):
  D_l(X) = mean over response tokens of 1 - cos(h_X, h_T); per problem, then mean over problems.
- Summary distance D(X) = mean over l = 1..L of D_l(X). All three models have L = 28.
- Secondary metric (reported, not used for pass/fail): relative L2, ||h_X - h_T|| / ||h_T||, same averaging.

## Models and training templates (those with trained checkpoints and bf16w fixed-text KL)
| Model | T | KL source (results/gating_kl.json, fixed text) |
|---|---|---|
| Qwen2.5-Math-1.5B | shaotmpl | 1p5b_shaorec_bf16w: random_s1, random_s2, gt_s1 |
| Qwen2.5-Math-7B | shaotmpl | 7b_bf16w_{random150, gt150, format150} |
| Qwen2.5-1.5B (Q2, secondary) | ours | q2_bf16w_true s0-3, q2_bf16w_coin s0-3 |

## Predictions and decision rule
P1 (across models, primary): D(none) at Math-1.5B > D(none) at Math-7B, both with T = shaotmpl.
  Pass if the point estimate is larger AND the 95% paired-by-problem bootstrap CI (2,000 reps; same 150 problem ids
  where both files share them, else each model bootstrapped independently) of the difference excludes 0.
  Fail if the 7B value is equal or larger. Otherwise "not supported".
P2 (within model, primary): for each of Math-1.5B and Math-7B, over the five non-training formats X,
  Spearman(-D(X), S(X)) > 0, where S(X) = K(X) / K(T) is the KL share (mean per-token KL, fixed text), taken as the
  geometric mean over that model's checkpoints listed above. Pass requires rho > 0 in BOTH models. (n = 5 per model,
  so this is a sign test of the prediction, not a significance test; per-checkpoint rho also reported.)
The hypothesis is supported only if P1 and P2 both pass; it fails if P1 fails or P2 is not positive in both models.

Secondary (reported, not part of the rule):
- Q2 ordering: D(none) Q2 (T = ours) vs Math-1.5B vs Math-7B, compared with their KL ratios (~100, 12-22, 1.3-3.2).
- P2 for Q2.
- Per-layer profiles D_l(X); relative-L2 version of P1 and P2.

## Outcome handling
Supported: short section linking the template-tied update to Base's representation of the template.
Not supported: one sentence in Limitations. No extensions (no extra model sizes, no causal alignment test) in
this project.
