# Pre-registered rules: termination mechanism (tracker Section 6.9)

Written 2026-11-20, before any run or eval in this batch produced a result.
The only job running when this was written was a 10-step smoke test (seed 99, which is excluded).

Background (tracker Section 6.8): across 32 coin-flip runs, the pass@1 gain tracks how often the model
terminates with an answer instead of degenerating. Response length gives r = -0.98, hitting the cap
gives r = -0.99, and the answer rate gives r = +0.99.

## A. Anti-degeneration decoding on Base (no training)

**Question:** how much of the `Edge v2` gain does decode-time termination alone recover on `Base`?

**Settings** are the same as every eval: 150 MATH-500 problems, 64 samples, temperature 0.7, top-p
0.95, 3,072 tokens, sampling seed 0. The decoding presets are defined in `stage_eval150_fast`:

| Preset | Change |
| :--- | :--- |
| `plain` | none (PRAGYA re-run of Base; this is the reference) |
| `turnstop` | stop on the template's turn tokens `<|im_start|>` and `<|im_end|>`. Base's only EOS is `<|endoftext|>`, and vLLM strips special tokens from the text, so the existing `"<|im_end|>"` stop string never matches. |
| `turnstop_tmpl` | `turnstop` plus the stop strings `"Please reason step by step"`, `"\nHuman:"` and `"\nUser:"` (re-emitting the prompt's instruction, or starting a new speaker turn) |
| `rp105`, `rp110` | repetition penalty 1.05 or 1.10 |
| `turnstop_tmpl_rp105` | **headline preset, fixed in advance** |
| `turnstop_tmpl_rp110` | sensitivity check |

How the stop strings were chosen:
- They come from the prompt template and generic turn markers, not from mining Base's test-set
  failures.
- One count was looked at before writing this: 980 of 9,600 Base samples contain the instruction text.
  It was used only to confirm that the failure mode exists.

**Primary quantity:**

> recovered fraction = (Base[preset] - Base[plain]) / (Edge v2[plain] - Base[plain])

- Edge v2[plain] is the mean of the full-text PRAGYA evals of Edge v2 seeds 0 and 2.
- Base[plain] is the PRAGYA re-run, not the Colab file.
- The headline is the `turnstop_tmpl_rp105` value. All presets are reported, and the best preset is
  not promoted to the headline after the fact.

**Selection control for the "+0.03 accuracy given an answer" figure:**
- Answers recovered from previously degenerate samples may come disproportionately from harder
  problems.
- So I compare Edge v2[plain] with Base[headline] using a **problem-stratified** decomposition:
  - per problem: answer rate a_i and accuracy given an answer q_i
  - Δpass@1 = mean_i[(a_i' - a_i)·q_i] + mean_i[a_i'·(q_i' - q_i)]
  - q_i' - q_i is taken only on problems where both models answer at least 4 of 64
- I also report the raw pooled version for comparison.

**Additivity check:** Edge v2 seed 0 evaluated with `turnstop`, `turnstop_tmpl` and the two combined
presets. If the Edge v2 gain is mostly termination, these decoding fixes should add little to Edge v2.

## B. Seed-variance mechanism: logging, and masking capped completions (coin-flip reward)

**Arms.** All use the Edge v2 prompts, coin-flip reward, `num_iterations=1`, epsilon 0.2 and 200 steps.
Seeds are 17-32, with reward seed = seed.

| Arm | `mask_truncated_completions` | Seeds |
| :--- | :---: | :---: |
| A: `…_s<seed>_logged_pragya` | False | 17-32 (16) |
| B: `…_s<seed>_masktrunc_pragya` | True | 17-32 (16) |

Every run logs, for each training completion:
- its length
- truncation (TRL's rule: the last token is not EOS or pad; the training cap is 1,024 tokens)
- the coin-flip reward
- the GRPO advantage, recomputed exactly as TRL computes it

**Known detail:** with masking, a capped completion is removed from the loss, but its reward still
enters the group mean and std, so it still shifts the advantages of the other 7 completions.

**H1 (primary): masking shrinks the seed spread.**
- Comparison: SD of the pass@1 gain in B (n=16) against the mask=False runs (n=32). The mask=False runs
  are the 16 existing `num_iterations=1` seeds plus the 16 seeds in A; logging does not change training.
- Test: one-sided F-test on the variances, alpha = 0.05.
- Robustness: a Brown-Forsythe test and a bootstrap 95% CI on the SD ratio.
- "Shrinks a lot" is defined as an SD ratio of 0.5 or less.
- Secondary: A vs. B alone (16 vs. 16).

**H2 (mechanism, arm A only).**
- Per-run statistic S = the token-weighted mean advantage on truncated training completions:
  S = Σ_trunc adv_i·len_i / Σ_trunc len_i.
- Prediction: corr(S, pass@1 gain) < 0, one-sided permutation p < 0.05, 20,000 permutations.
- Reason: positive advantage on capped completions reinforces not stopping.
- Secondary statistics:
  - the unweighted mean advantage on truncated completions
  - correlation of S with the change in eval answer rate
- Contrast: S should *not* predict the gain in arm B, because those completions are masked.

**Also reported:** B's mean gain with a t-interval, and the spread of B's change in length and answer
rate.

## C. Termination-only reward (supporting control, lowest priority)

`grpo_edge_termination_v2`: reward 0 if the completion hits the training cap, otherwise a coin flip.
The coin flips come from the same RNG stream as arm A. `mask_truncated_completions` is False.

- Seeds 17-20 (4).
- Reported: mean gain and SD, and the answer-rate decomposition.
- No hypothesis test. This is close to known format-reward baselines and serves only as a supporting
  control.
