# rlvr-audit

[![CI](https://github.com/abhiramDharme/col864-project/actions/workflows/ci.yml/badge.svg)](https://github.com/abhiramDharme/col864-project/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Mechanistic, distributional, and behavioral auditing toolkit for **Reinforcement Learning with Verifiable Rewards (RLVR / GRPO)** on language models.

This codebase investigates why early-horizon RLVR produces large single-template `pass@1` gains—even under format-only or random rewards—by isolating three coupled factors across model scales (`1.5B` to `32B`) and families (`Qwen2.5-Math`, `Qwen2.5`, `DeepSeek-Math`, `Llama-3`, `Gemma-2/4`):

1. **Prompt-induced behavioral bottlenecks** (repetition loops vs. answer-format masking vs. code-mode suppression).
2. **Token-position and context-space update locality** (position-resolved KL divergence and causal prefix handoff decoding).
3. **Parameter-space localization** (post-hoc MLP vs. attention weight grafting, dynamic gradient attribution vs. static `||ΔW||`, and sparse neuron interventions).

---

## Summary of Empirical Findings

### 1. Chat Templates Induce Scale-Dependent Looping (`1.5B` → `32B`)

Evaluating untrained base models across five prompt templates (`none`, `qwen-boxed`, `qwen25-math-cot`, `sober`, `fs4`) on full `MATH-500` (500 problems) shows that small base models rarely loop on raw prompts but collapse into repetition loops under standard chat wrappers. On general `Qwen2.5` base models, chat-template looping drops sharply with scale (`63.8%` → `2.2%` → `0.6%` → `1.15%` → `1.30%`), after which template drops reflect code-mode suppression rather than looping.

| Model (Untrained Base) | `none` `p@1` (Loop%) | `qwen-boxed` `p@1` (Loop%) | `qwen25-math-cot` `p@1` (Loop%) | `sober` `p@1` (Loop%) |
| :--- | :---: | :---: | :---: | :---: |
| `Qwen2.5-Math-1.5B` | `0.5085` (`1.00%`) | `0.4055` (`20.62%`) | `0.2903` (`23.45%`) | `0.5650` (`1.95%`) |
| `Qwen2.5-Math-7B` | `0.5677` (`0.32%`) | `0.5300` (`2.05%`) | `0.4135` (`10.00%`) | `0.5790` (`0.43%`) |
| `Qwen2.5-1.5B` | `0.4098` (`2.25%`) | `0.0428` (`63.80%`) | `0.0220` (`67.55%`) | `0.0900` (`44.90%`) |
| `Qwen2.5-3B` | `0.4890` (`1.47%`) | `0.4823` (`2.17%`) | `0.3880` (`2.72%`) | `0.4198` (`2.32%`) |
| `Qwen2.5-7B` | `0.5787` (`0.70%`) | `0.5245` (`0.60%`) | `0.3945` (`1.92%`) | `0.5340` (`5.85%`) |
| `Qwen2.5-14B` | `0.6292` (`0.63%`) | `0.5693` (`1.15%`) | `0.4677` (`5.25%`) | `0.4502` (`7.47%`) |
| `Qwen2.5-32B` | `0.6855` (`0.65%`) | `0.5590` (`1.30%`) | `0.4590` (`1.15%`) | `0.5370` (`2.65%`) |

### 2. Zero-Advantage Code-Neutral GRPO & Scale Dissociation

In group-relative RL, compound no-Python rewards (`boxed_nocode`) impose negative advantage $A_i(\text{code}) < 0$ on code trajectories. Assigning code rollouts the group's non-code mean (`boxed_codeneutral`) guarantees $A_i(\text{code}) \equiv 0$ identically (verified in `tests/test_rlvr_rewards.py`). On `Qwen2.5-Math-1.5B`, both `boxed_codeneutral` (`0.549`) and box-free `noloop_eos` (`0.557`) match ground-truth GRPO (`0.561`) by ending natural-language loops (`19.6%` → `1.0–2.0%`). Under KL-regularized training at `7B`, base looping vanishes and ground truth separates across all seven benchmarks (including post-2024 `AIME 2025`), cross-template transfer (`Random 0.26 < Format 0.39 < GT 0.47`), and dual-judge `CoT-Pass@K`.

![Scale Transition](docs/figures/scale_transition.png)

### 3. Causal Opening-Token Prefix Gate (`Hybrid Prefix Decoding`)

Measuring next-token `KL(trained || base)` on frozen rollouts under `T_train` vs. `none` reveals a `94–104×` KL ratio concentrated in the **first 10 response tokens** at `1.5B` (decaying to `~2×` after token 200). Directly testing causality via hybrid prefix handoff decoding on full `MATH-500` (`500 × 4`, `qwen-boxed`):

| Decoding Protocol (`Qwen2.5-Math-1.5B`) | `gt` `pass@1` (Loop%) | `noloop_eos` `pass@1` (Loop%) |
| :--- | :---: | :---: |
| Untouched base (`k = 0`) | `0.3995` (`20.85%`) | `0.3990` (`20.45%`) |
| Trained first `5` tokens → untouched base | `0.5385` (`2.40%`) | `0.5440` (`2.15%`) |
| Trained first `10` tokens → untouched base | `0.5475` (`2.45%`) | `0.5430` (`2.60%`) |
| Trained first `50` tokens → untouched base | `0.5550` (`1.60%`) | `0.5395` (`1.40%`) |
| Full trained (`k = 1536`) | `0.5660` (`1.60%`) | `0.5670` (`1.25%`) |
| Reverse: base first `10` tokens → full trained | `0.4500` (`14.30%`) | `0.4480` (`13.25%`) |
| Reverse: base first `200` tokens → full trained | `0.4030` (`20.30%`) | `0.4050` (`19.90%`) |

Generating only the first 5–10 tokens with the RLVR checkpoint recovers **84–89%** of the full training gain when finished by the untouched base model; letting the base model generate the first 10 tokens removes **70%** of the gain even when finished by the trained model.

![Fair Evaluation and KL Context Ratio](docs/figures/template_kl.png)

### 4. Submodule Weight Grafting & Static `||ΔW||` Refutation

- **MLP Weight Grafting:** Grafting only MLP weight deltas onto the untouched base model recovers **`85%`** (`Qwen2.5-Math-1.5B`), **`80%`** (`Gemma-4-E2B-it`), and **`86.2%`** (`Qwen2.5-Math-7B GT`, `0.625` vs. `0.642` full; attention-only `46.0%`).
- **Dynamic Attribution vs. Static `||ΔW||`:** Ranking MLP neurons by static `||ΔW||` places `233/256` top neurons in `L0–2`, shares `0/256` overlap with gradient attribution (`L14–27`), and degrades untouched `1.5B` base accuracy by `-12.6` pts (`MATH-500`) / `-13.1` pts (`GSM8K`) when ablated (`k=256`). Selecting neurons strictly on disjoint `MATH-train` rollouts (zero test overlap) and zeroing the top-128 gradient-attributed neurons with zero RL training lifts untouched base accuracy from `0.405 → 0.492` (`MATH-500`, loops `5.35%`) and `0.401 → 0.526` (`GSM8K`, loops `11.6%`), while an exact layer-by-layer matched random control remains flat (`0.409` / `0.384`).
- **Precision Note:** Full-weight GRPO at `lr = 1e-6` in pure `bfloat16` underflows below half-ULP (`~6.1e-5`), leaving `98–99.5%` of weights bit-identical to base. All training drivers enforce `float32` master weights or `float32` LoRA parameters.

---

## Repository Layout

```text
.
├── rlvr_audit/                     # Core installable library
│   ├── data.py                     # Benchmark & deterministic stratified loaders
│   ├── grading.py                  # Nested \boxed{}, single-final, and timeout-bounded SymPy grading
│   ├── metrics.py                  # Unbiased pass@k, loop/code detectors, Oaxaca-Blinder Shapley
│   ├── prompts.py                  # Canonical 5-template renderer and family stop tokens
│   └── rewards.py                  # GRPO reward functions (incl. exact A_i(code) == 0 code-neutral)
├── experiments/                    # Reproducible experiment drivers
│   ├── eval_templates.py           # 5-template sweep + position/layer KL dissection
│   ├── eval_hybrid_prefix.py       # Causal k-token prefix handoff + MATH-train attribution + cap audit
│   ├── train_grpo.py               # Matched fp32 Full-FT GRPO trainer (multi-seed, template-mixing)
│   ├── mech_circuits.py            # MLP vs. attention weight grafting + top-k neuron clamping
│   ├── mech_sparse_budding.py      # Unembedding projection audit + sparse neuron budding
│   └── eval_sparse_baselines.py    # Full-FT LR sweeps, matched LoRA, RMSNorm, layer-matched controls
├── data/                           # Benchmark splits (MATH-500, Perturb-S/H, AMC23, AIME24/25, GSM8K)
├── results/                        # Structured JSON summaries grouped by experiment
│   ├── templates/
│   ├── hybrid_prefix/
│   ├── grpo_scale_matrix/
│   ├── mech_circuits/
│   └── cot_faithfulness/
├── tests/                          # CPU unit tests (grading, metrics, prompts, reward invariants)
├── docs/figures/                   # Rendered figures used in README
├── pyproject.toml
└── requirements.txt
```

---

## Installation & Quickstart

### Core Package & Tests (CPU)

```bash
pip install -e ".[dev]"
pytest
```

### GPU Environment (Training & vLLM Evaluation)

```bash
pip install -e ".[gpu]"
```

### Example Commands

```bash
# 1. Five-template behavioral sweep on full MATH-500
python experiments/eval_templates.py \
  --mode eval --tag qwen15b_base \
  --model Qwen/Qwen2.5-Math-1.5B --n-samples 8 --save-rollouts

# 2. Position- and layer-resolved KL dissection (T_train vs. none)
python experiments/eval_templates.py \
  --mode kl_dissect --tag 15b_gt \
  --base-model Qwen/Qwen2.5-Math-1.5B --trained-model <ckpt_path> \
  --rollouts-jsonl results/templates/qwen15b_base_qwen-boxed_rollouts.jsonl

# 3. Causal hybrid prefix handoff decoding (trained first k tokens -> base)
python experiments/eval_hybrid_prefix.py \
  --mode hybrid_prefix --tag 15b_gt \
  --base-model Qwen/Qwen2.5-Math-1.5B --trained-ckpt <ckpt_path> --n-samples 4

# 4. Matched float32 Full-FT GRPO with exact zero-advantage code-neutral reward
python experiments/train_grpo.py \
  --base-model Qwen/Qwen2.5-Math-1.5B --run-name qwen15b_codeneutral_s42 \
  --reward boxed_codeneutral --seed 42 --steps 200 --lr 1e-6 --beta 0.0
```

---

## Scope & Ongoing Work

- **Early-horizon scope:** All training runs target `100–200` GRPO steps (`768–1024` completion cap) and do not preclude new strategy acquisition under long-horizon RL (`1,000+` steps).
- **Sparse neuron budding controls:** `experiments/eval_sparse_baselines.py` contains apples-to-apples controls (Full-FT learning-rate sweeps selected on a disjoint `MATH-train` validation split, parameter-matched LoRA, RMSNorm-only tuning, and 3-seed layer-matched random controls) currently running to establish fair sparse-vs-dense comparisons.
- **Base-only selection negative result:** Attributing loop neurons purely from base activations (`h_pre_loop - h_loop_onset`) without an RL checkpoint degrades accuracy (`0.23–0.32`), indicating that causal localization currently requires the RL activation delta.

---

## License

Released under the [MIT License](LICENSE).
