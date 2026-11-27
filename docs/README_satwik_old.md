# COL864 Project: Outcome-Only GRPO, Difficulty Filtering, and High-k Evaluation

This repository contains the code, evaluation harness, experiment artifacts, and progress tracker for our COL864 study on `Qwen/Qwen2.5-Math-1.5B`.

> **Paper Repository:** The LaTeX source for the paper draft is maintained separately in [`abhiramDharme/col864-icml2027`](https://github.com/abhiramDharme/col864-icml2027).

---

## Summary of Findings (Through 2026-11-04)

1. **Sharpening vs. High-$k$ Ceiling ($N=64$, 150 Stratified `MATH-500` Problems):**
   - Outcome-only GRPO for 200 steps raises `pass@1` from `0.406` (`Base`) to `0.567` (`Edge v2`, $1 \le c \le 3/8$) and `0.560` (`Uniform v2`).
   - Removing zero-variance prompts from the uniform pool (`Uniform-filtered`, $1 \le c \le 7/8$) reaches `0.573` at `pass@1`, matching the `1–3/8` edge band.
   - A coin-flip reward on the edge prompts (`Edge-random`, `Bernoulli(0.5)`) reaches `0.464` at `pass@1` (`+0.057` over `Base`), accounting for roughly one-third of the `pass@1` gain.
   - At `pass@64`, every trained arm (`0.867`–`0.880`) is statistically compatible with `Base` (`0.880`). `Edge v2` shows a small, statistically significant advantage over both uniform arms only at `pass@16` (`0.836` vs. `0.819` and `0.822`).

2. **Boundary Resampling at $N=1,024$ (34 Boundary Problems):**
   - Across the 34 problems that had $c \le 2/64$ in at least one arm, `Base` solves **20/34**, `Edge v2` solves **18/34** (two-sided exact McNemar $p = 0.625$), and `Instruct` solves **17/34**.
   - Three of the six apparent `Edge`-only gains at $N=64$ (`geometry/347`, `prealgebra/1187`, `geometry/65`) are solved by `Base` at $N=1,024$; two (`prealgebra/874`, `precalculus/768`) remain at $0/1,024$ across all models; and the single `Edge v2` hit missed by `Base` (`geometry/561`, $1/1,024$) is solved $14/1,024$ by `Instruct`.

3. **Weight Drift & Pretraining Contamination Probe:**
   - Relative Frobenius weight change $\|\theta_{\text{ft}} - \theta_{\text{base}}\|_F / \|\theta_{\text{base}}\|_F$ after 200 steps is $6.2 \times 10^{-5}$ to $8.4 \times 10^{-5}$, with MLP blocks moving about $3\times$ as much as attention blocks (`results/weight_drift.json`).
   - On a 40% / 60% / 80% partial-prompt completion probe across all 500 `MATH-500` problems (`results/contamination_summary.json`), `Base` produces 0% exact tail matches and boxes the right answer on 8.6% of problems at a 60% prefix (`0/7` on the problems gained at $N=64$).

---

## Repository Structure

```text
.
├── README.md                  # Repository overview and quick start
├── PROJECT_TRACKER.md         # Full project progress, tables, literature review, and dated log
├── requirements.txt           # Python dependencies
├── col864_eval/               # Core evaluation library
│   ├── data.py                # MATH-500 loading and stratified subset selection
│   ├── prompts.py             # Qwen-boxed prompt formatting
│   ├── generate.py            # vLLM batched rollout generation
│   ├── grade.py               # Answer extraction and SymPy verification (with 2s timeout)
│   ├── passk.py               # Unbiased pass@k estimator
│   ├── partition.py           # Problem regime partitioning and reflection marker counter
│   └── report.py              # Summary table generation
├── scripts/                   # Experiment and audit scripts
│   ├── run_eval.py            # Run N=64 vLLM evaluation on MATH-500
│   ├── run_grpo.py            # TRL GRPO training (Edge, Uniform, Uniform-filtered, Edge-random, Pass@k)
│   ├── run_crosscoder.py      # Layer-14 joint-norm Sparse Crosscoder training
│   ├── audit_leakage.py       # 8-gram Jaccard sibling audit, McNemar tests, Wait loop check
│   ├── phase_a_cpu.py         # 10,000-resample paired bootstrap CIs and loop-filtered marker counts
│   ├── phase_b_remote.py      # Sibling-free retraining and N=1,024 boundary resampling
│   ├── phase_bc_nov3.py       # Nov 3 4-arm control pipeline, weight drift, and contamination probe
│   ├── detach_nov3.py         # Detached remote runner with 40-step weight snapshots
│   └── supervise_nov3.py      # Supervisor script for remote jobs
├── tests/                     # Unit tests for pass@k, grading, prompts, and partitions
├── data/
│   └── math500_test.jsonl     # Full 500-problem MATH-500 benchmark
├── results/                   # Stored experiment artifacts, training splits, and summaries
│   ├── edge_train_v2.jsonl            # 221 sibling-free Edge training problems (1-3/8)
│   ├── uniform_train_v2.jsonl         # 220 sibling-free Uniform training problems
│   ├── uniform_filtered_v2.jsonl      # 221 sibling-free Filtered-Uniform problems (1-7/8)
│   ├── pool_scored_n8.jsonl           # 1,000-problem MATH train pool scored at N=8 by Base
│   ├── boundary_ids.json              # 34 boundary problem IDs
│   ├── boundary_base.jsonl            # Base N=1,024 counts on the 34 boundary problems
│   ├── boundary_edge.jsonl            # Edge v2 N=1,024 counts on the 34 boundary problems
│   ├── boundary_instruct.jsonl        # Instruct N=1,024 counts on the 34 boundary problems
│   ├── boundary_uniform.jsonl         # Partial Uniform v2 N=1,024 counts (2/34)
│   ├── boundary_uniform_filtered.jsonl# Partial Uniform-filtered N=1,024 counts (4/34)
│   ├── gained_chains/                 # Extracted CoT traces for the 8 N=64 gained problems
│   ├── phase_a_summary.json           # Bootstrap intervals and loop-filtered marker counts
│   ├── weight_drift.json              # Per-layer and per-module relative L2 weight drift
│   ├── contamination_probe.jsonl      # Per-problem 40%/60%/80% prefix completions on MATH-500
│   ├── contamination_summary.json     # Aggregate contamination probe metrics
│   ├── crosscoder_summary.json        # Layer-14 Sparse Crosscoder v2 summary
│   ├── crosscoder_summary.f32         # 16,384 relative decoder norms (float32)
│   ├── train_stats_grpo_*.json        # Per-step reward and zero-variance group logs
│   └── progress_*.txt                 # Execution logs from the A100 runs
└── artifacts/                 # Additional project documents
    ├── proposal.tex           # 1-page course proposal source
    └── proposal.pdf           # Compiled 1-page course proposal
```

*(Note: Multi-gigabyte model checkpoint archives `results/*.tar` and `results/resume/` are kept locally on disk and excluded from Git via `.gitignore`.)*

---

## Running Tests & Audits Locally

```bash
# Run unit tests
pytest

# Run the leakage, template-sibling, and McNemar audit
python scripts/audit_leakage.py

# Recompute paired bootstrap intervals and loop-filtered marker counts
python scripts/phase_a_cpu.py
```
