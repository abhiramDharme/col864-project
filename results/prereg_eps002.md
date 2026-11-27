# Pre-registered rules: binding-clip test (num_iterations=2, epsilon=0.02)

Written 2026-11-19, before any epsilon=0.02 result was seen (pilot job 191484 had logged no steps yet).

## What the test can and cannot show

At the standard epsilon=0.2, clipping does not bind in our runs (the logged clip fraction is about 8e-5
of tokens in all three num_iterations=2 runs). Chen et al. report the same at 7B (under 0.2% of tokens).
So epsilon=0.02 is an artificially tight clip.

- A positive result shows only that **strong, artificial clipping can produce pass@1 gains under random
  rewards at 1.5B**. It does not show that Shao et al.'s clipping mechanism operates in normal
  (epsilon=0.2) training.
- Prior work (the clip-low/clip-high paper) already varied clipping under random rewards and showed that
  clip-high lowers entropy. The open question here is narrower: **does that entropy drop turn into
  pass@1 at 1.5B, measured across enough seeds?**

## Fixed settings

- These match the existing ni=2 control runs: Edge v2 prompts, coin-flip reward, lr 1e-6 linear decay,
  beta 0.01, and 8 generations per prompt.
- num_iterations=2 and max_steps=400 optimizer steps, which is the same 200 prompts.
- epsilon=0.02, symmetric (epsilon_high falls back to epsilon, giving a clip range of [0.98, 1.02]).
- Seeds 0, 2, 3, 4, 5, 6, 7, 8. Reward seed = seed, except seed 0, which uses 42.
  These are the same seeds as the ni=2, epsilon=0.2 control arm.
- Eval: MATH-150, 64 samples each, at temperature 0.7.

## Gate 1: pilot (seed 0), checked on the first ~60 logged steps before the other 7 seeds launch

Both conditions must hold:

1. **Clipping binds.** The mean logged `clip_ratio/region_mean` is above 0.01 (1% of tokens).
   - The logged value averages over both passes. The first pass has ratio exactly 1 and never clips,
     so this threshold is conservative.
2. **No divergence.**
   - No NaN or inf in the loss or grad_norm.
   - KL stays below 0.075, which is 10x the largest value seen in the epsilon=0.2 controls (7.5e-3).
   - Entropy stays above 0.05. The controls' minimum was 0.096.

**If the gate fails**, the 8-seed batch is not run as specified. I report the observed clip fraction and
ask before changing epsilon.

**After the full pilot run**, the same divergence checks apply to its whole training log.

## Main result

The main result counts only if the **95% t-interval (df=7) for the mean pass@1 gain over Base across the
8 epsilon=0.02 seeds excludes zero**.

Secondary comparison: the epsilon=0.02 mean minus the 8-seed ni=2, epsilon=0.2 control mean, using
Welch's t-test. This is reported with its stated sensitivity: with 8 vs 8 seeds and SD of about 0.06,
only differences above about 0.065 are detectable. A null difference is not evidence that the two are
equal.

## Also logged

- Entropy, KL and clip fraction for every run, taken from `train_stats_*.json`.
- The epsilon=0.02 runs enter the behaviour analysis (`scripts/behaviour_seeds.py`) with the condition
  label `ni2_eps002`. If clipping produces a gain, I check whether the same behaviour that tracks gains
  across the random seeds also tracks it.
