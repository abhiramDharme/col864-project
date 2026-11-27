# Pre-registered rules: the model-size 2×2, right-hand column (tracker Section 6.12)

Written 2026-11-20, before any run in this batch produced a result.
Only two smoke tests were running when this was written (seeds 97 and 98, excluded from the analysis).

## Question

Random-reward gains are reported to be weaker at 1.5B than at 7B. Our 1.5B recipe also differs from
the 7B studies' recipe. Is "no consistent gain at 1.5B" partly "no gain with this recipe"?

Each option changes **one** factor from our recipe:
- Option A changes clipping.
- Option B changes the per-update batch size.

The KL penalty stays at 0.01 in both, so that it is not a second factor. At lr 1e-6 the KL term is
very small. A KL-0 variant is a possible follow-up.

## Cells

All cells use the coin-flip reward. Everything not listed matches our recipe: lr 1e-6 with linear
decay, beta 0.01, epsilon 0.2, 8 rollouts per prompt at temperature 0.8, a 1,024-token training cap,
`loss_type=dapo`, and `scale_rewards=group`. Per-completion logs are written for every new run.

| Cell | Prompts | Recipe | Seeds |
| :--- | :--- | :--- | :--- |
| Edge × ours | `edge_train_v2` | 8 completions per update, one update per generation batch, 200 updates (200 prompts) | 0, 2–16 and 17–32 (existing, n=32) |
| Easy × ours | `easy_train_v2` | same | 17–24 (existing, n=8) |
| Edge × A | `edge_train_v2` | **A: off-policy mini-batches.** Generation batch 256 = 32 prompts × 8; optimizer batch 16; **16 updates per generation batch**; 100 updates (200 prompts) | 17–24 (new) |
| Easy × A | `easy_train_v2` | A | 17–24 (new) |
| Edge × B | `edge_train_v2` | **B: large per-update batch.** 64 completions = 8 prompts per update, one update per generation batch (on-policy, so the clip cannot fire); 200 updates = 1,600 prompts, about 7.2 passes over the 221 prompts | 17–24 (new) |
| Easy × B | `easy_train_v2` | B | 17–24 (new) |

Reward seed = seed. Gains are measured against the same-environment PRAGYA Base (pass@1 0.421), using
the standard eval (150 MATH-500 problems, 64 samples, T=0.7).

## Predictions and tests

**P1 (clipping, Shao et al.).**
- If clipping that arises in a realistic recipe produces random-reward gains, the A cells should show
  a positive mean gain. The primary test is a 95% t-interval (df = 7) excluding zero, per cell.
- The B cells should not, because their clip cannot fire.
- I report A's whole-run clip fraction. If it stays below 0.1% of tokens, A is uninformative about
  clipping, and I will say so.

**P2 (noise swamping).**
- If per-update noise hides a small consistent drift, B should show a smaller seed spread than our
  recipe on the same prompts.
- Test: a one-sided F-test, alpha = 0.05.
  - Edge × B (n=8) vs. Edge × ours (n=32).
  - Easy × B (n=8) vs. Easy × ours (n=8).
- B should also show a mean gain whose interval excludes zero.
- **Known confound:** B sees 8× more prompts (multiple passes), so a B gain could come from more
  training rather than less noise. A smaller spread with *no* mean shift would point to noise alone.

**P3 (model strength, Chen et al.).** Easy > Edge in mean gain within each recipe. Reported with a
Welch interval; no multiplicity correction. Under our recipe the observed difference was −0.052,
with interval [−0.123, +0.019].

**P4 (termination).** Within each new cell, the gain should track the change in eval answer rate
(r > 0.8).

## Reported regardless of outcome

For every cell:
- mean, SD and 95% interval of the gain
- change in answer rate
- training truncation rate
- whole-run clip fraction
- second-half training entropy
- KL maximum
