# Where and What RLVR Changes: A Scale-Dependent Dissection of Spurious Rewards

[![CI](https://github.com/abhiramDharme/col864-project/actions/workflows/ci.yml/badge.svg)](https://github.com/abhiramDharme/col864-project/actions/workflows/ci.yml)

**Authors:** Abhiram Dharme (`cs5221139@iitd.ac.in`), Satwik (`cs5221150@iitd.ac.in`)  
**Institution:** Department of Computer Science and Engineering, Indian Institute of Technology Delhi  
**Paper:** [paper/main.pdf](paper/main.pdf) | **Slides:** [COL864_Final_Presentation.pptx](COL864_Final_Presentation.pptx) | **Novelty Audit:** [NOVELTY_AUDIT.md](NOVELTY_AUDIT.md)

---

## Overview

Reinforcement learning with verifiable rewards (RLVR / GRPO) delivers large mathematical `pass@1` gains within a few hundred updates—yet even *spurious* rewards (format-only `\boxed{}` checks or random coin flips) can rival ground-truth verifiers on `Qwen2.5-Math`. Competing studies attribute these gains to Python code reasoning, pretraining contamination, prompt-template sensitivity, or answer-extractor bias.

This repository systematically dissects **what** early-horizon RLVR fixes, **where** in token-position and context space updates fire, and **which** internal parameters carry the change—spanning **`0.5B–32B`** scales, **4 model providers** (`Qwen2.5-Math`, `Qwen2.5`, `Qwen3.5`, `DeepSeek-Math`, `Llama-3`, `Gemma-2/4`), **5 prompt templates**, **7 mathematical benchmarks** (including post-2024 `AIME 2025`), and **`85,473` dual-judge CoT rollouts**.

### Core Findings

1. **Chat Templates *Induce* Severe Looping on Small Base Models (Sharp `1.5B → 3B → 7B → 32B` Scale Transition):**
   - Untrained `Qwen2.5-Math-1.5B` barely loops without a chat wrapper (`1.0%` on `none`, `1.95%` on `sober`, scoring **`0.565`** with **zero RL**—already matching RLVR!). Standard chat templates (`qwen-boxed`, `qwen25-math-cot`) trigger **`20.6–23.5%`** repetition loops, crashing accuracy to `0.29–0.41`.
   - On general non-math `Qwen2.5` base, the effect is even sharper: chat-template looping collapses **`63.8% (1.5B) → 2.2% (3B) → 0.6% (7B) → 1.15% (14B) → 1.30% (32B)`**. At large scales (`14B–32B`), template gaps shift from looping to mode suppression (`32B` `none 0.686` vs. `qwen25-math-cot 0.459`, code drops `46.1% → 2.5%`).

2. **Causal Proof of the Opening-Token Prefix Gate (First 5–10 Tokens Drive 84–89% of `1.5B` RLVR Gain):**
   - Direct next-token KL dissection (`KL(trained || base | T_train) / KL(T_none)`) reveals a **`94–104×` opening-token prefix spike (`tok 1–10`)** ramping up across mid-to-late layers (`L14 → L28`) and decaying 50-fold by `tok > 200`.
   - **Direct causal verification (Hybrid Prefix Decoding, full `MATH-500` `500×4`):** Letting RLVR generate **only the first 5–10 tokens** and handing off to the **untouched base model** recovers **84–89%** of the full RLVR gain and collapses loops (`20.9% → 2.2–2.5%`). Conversely, letting base generate just the first 10 tokens before handing off to the fully trained RLVR model destroys **70%** of the gain (`0.566 → 0.450`, loops `14.3%`).

3. **Exact Zero-Advantage `boxed_codeneutral` ($A_i(\text{code}) \equiv 0$) Separates Loop Closure from Code Reasoning:**
   - Prior compound no-Python controls (`boxed_nocode`) impose negative advantage $A_i(\text{code}) < 0$, conflating withholding code reward with actively punishing code.
   - Setting code rollouts to the group's non-code mean guarantees $A_i(\text{code}) \equiv 0$ identically. At `1.5B`, both `boxed_codeneutral` (`0.549`) and box-free `noloop_eos` (`0.557`) match ground-truth GRPO (`0.561`) via within-NL loop rescue (`87.4%` by Oaxaca-Blinder Shapley decomposition); on general `Qwen2.5-1.5B`, `noloop_eos` gains **`+27.2` pts** (`0.043 → 0.315`) with only `4.5%` code. At `7B` under KL-regularized GRPO, looping vanishes and ground truth separates cleanly across all 7 benchmarks (including `2.0×` base on post-2024 `AIME 2025`), fair evaluation, and cross-template transfer (`Random 0.26 < Format 0.39 < GT 0.47`).

4. **Mechanistic Circuit: Universal `80–86%` MLP Weight Grafting & Refutation of Static `||ΔW||` Localization:**
   - Post-hoc submodule grafting recovers **`80–86%`** of RLVR's gain from **MLP weights alone** across all three tested scales/architectures: `Qwen2.5-Math-1.5B` (`85%`), `Gemma-4-E2B-it` (`80%`), and `Qwen2.5-Math-7B GT` (`86.2%`, `0.625` vs. `0.642` full; Attention-only `46.0%`).
   - Static `||ΔW||` localization places `233/256` top neurons in `L0–2`, shares **`0/256` overlap** with dynamic gradient attribution (`L14–27`), and **crashes** untouched base accuracy by **`-12.6` pts (`MATH-500`) / `-13.1` pts (`GSM8K`)** when ablated (`k=256`). By contrast, zeroing just **`128` strictly `MATH-train`-selected gradient-attributed neurons** (zero test leakage, zero RL training) lifts untouched `1.5B` base by **`+8.7` pts on full `MATH-500` (`0.405 → 0.492`, loops `5.35%`)** and **`+12.5` pts on `GSM8K` (`0.401 → 0.526`, loops `11.6%`)**, while an exact layer-by-layer matched random control stays flat (`0.409` / `0.384`).

5. **Dual-Judge `CoT-Pass@K` Audit (`126` Evals, `85,473` Correct Rollouts):**
   - Cross-family strict consensus (`Gemma-4-E2B-it` + `Llama-3.2-3B-Instruct`, calibrated via a **`-45.8` pt** validity drop on premature `<30`-word boxed controls: `49.2%` vs. `95.0%` overall) reconciles Yue et al. vs. Wen et al.: math-pretrained `Qwen` sits in the high-validity regime (`≥94%`, `CoT-Pass@64` ceiling invariant at `87.3%`), while unaligned `Llama-3.2` base (`50.9%` valid) and hard OOD problems exhibit heavy lucky-guess inflation. Cross-family judging also exposes `~40` pts of same-family leniency bias.

6. **Precision Reproducibility Trap (`bfloat16` Underflow):**
   - Full-weight GRPO in raw `bfloat16` at `lr = 1e-6` underflows below half-ULP (`~6.1e-5`), leaving `98.0–99.5%` of decoder weights bit-identical to base and fabricating false nulls (`0.426` vs. `0.545` in `float32`). All training scripts enforce `float32` master weights or `float32` LoRA parameters.

---

## Key Quantitative Tables

### 1. Causal Hybrid Prefix Decoding (`Qwen2.5-Math-1.5B`, Full `MATH-500` `500×4`, `qwen-boxed`)

| Decoding Handoff Protocol | `gt` `pass@1` (Loop%) | `noloop_eos` `pass@1` (Loop%) |
| :--- | :---: | :---: |
| All Untouched Base (`k = 0`) | `0.3995` (`20.85%`) | `0.3990` (`20.45%`) |
| **Trained first `5` tokens → Base** | **`0.5385`** (`2.40%`) | **`0.5440`** (`2.15%`) |
| **Trained first `10` tokens → Base** | **`0.5475`** (`2.45%`) | **`0.5430`** (`2.60%`) |
| Trained first `50` tokens → Base | `0.5550` (`1.60%`) | `0.5395` (`1.40%`) |
| All Trained (`k = 1536`) | `0.5660` (`1.60%`) | `0.5670` (`1.25%`) |
| **Reverse: Base first `10` tokens → Trained** | **`0.4500`** (`14.30%`) | **`0.4480`** (`13.25%`) |
| **Reverse: Base first `200` tokens → Trained** | **`0.4030`** (`20.30%`) | **`0.4050`** (`19.90%`) |

### 2. Multi-Scale Untrained Base Template Sweep (`MATH-500`, Full `500` Problems)

| Model | `none` `p@1` (Loop%) | `qwen-boxed` `p@1` (Loop%) | `qwen25-math-cot` `p@1` (Loop%) | `sober` `p@1` (Loop%) |
| :--- | :---: | :---: | :---: | :---: |
| `Qwen2.5-Math-1.5B` | `0.5085` (`1.00%`) | `0.4055` (`20.62%`) | `0.2903` (`23.45%`) | **`0.5650`** (`1.95%`) |
| `Qwen2.5-Math-7B` | `0.5677` (`0.32%`) | `0.5300` (`2.05%`) | `0.4135` (`10.00%`) | `0.5790` (`0.43%`) |
| `Qwen2.5-1.5B` (general) | `0.4098` (`2.25%`) | **`0.0428` (`63.80%`)** | **`0.0220` (`67.55%`)** | `0.0900` (`44.90%`) |
| `Qwen2.5-3B` (general) | `0.4890` (`1.47%`) | `0.4823` (`2.17%`) | `0.3880` (`2.72%`) | `0.4198` (`2.32%`) |
| `Qwen2.5-7B` (general) | `0.5787` (`0.70%`) | `0.5245` (`0.60%`) | `0.3945` (`1.92%`) | `0.5340` (`5.85%`) |
| `Qwen2.5-14B` (general) | `0.6292` (`0.63%`) | `0.5693` (`1.15%`) | `0.4677` (`5.25%`) | `0.4502` (`7.47%`) |
| `Qwen2.5-32B` (general) | **`0.6855`** (`0.65%`) | `0.5590` (`1.30%`) | `0.4590` (`1.15%`) | `0.5370` (`2.65%`) |

### 3. Zero-Leakage Neuron Clamping (`MATH-train` Selection Only, `0` RL Training on Base `1.5B`)

| Ablation (`Qwen2.5-Math-1.5B` Base) | Full `MATH-500` `p@1` (Loop%) | `GSM8K-200` `p@1` (Loop%) |
| :--- | :---: | :---: |
| Untouched Base (`k = 0`) | `0.4050` (`20.65%`) | `0.4012` (`32.50%`) |
| Layer-Matched Random (`k = 256`) | `0.4090` (`21.55%`) | `0.3837` (`32.75%`) |
| Static `||ΔW||` Top-256 (`L1–2`) | **`0.2795` (`-12.6` pts)** (`21.55%`) | **`0.2700` (`-13.1` pts)** (`39.12%`) |
| **Train-Split `grad_attr` Top-128 (`L14–27`)** | **`0.4915` (`+8.7` pts)** (`5.35%`) | **`0.5262` (`+12.5` pts)** (`11.63%`) |

---

## Repository Structure

```text
.
├── col864_eval/                          # Core evaluation package (SymPy grading, pass@k, prompts, data)
├── scripts/
│   ├── exp_w1_matched_fullft.py          # Matched fp32 Full-FT multi-seed GRPO + template-mixing (M2)
│   ├── exp_w2_template_loops.py          # 5-template behavioral audit + position/layer KL dissection
│   ├── exp_w3_topk_and_graft7b.py        # Top-k causal neuron clamping + 7B MLP vs. Attention grafting
│   ├── exp_budding_surgical.py           # Unembedding audit + sparse 0.08% Prune-and-Bud RLVR
│   ├── exp_p0_clean_selection_and_hybrid.py  # Zero-leakage train selection, hybrid prefix, cap audit
│   ├── exp_p0_fair_baselines.py          # Full-FT LR sweep, matched LoRA, RMSNorm, 3-seed layer-matched Bud
│   ├── phase_f_research.py               # Initial reward-deconfounding & cross-family suite
│   ├── phase_f_mechinterp.py             # Induction-head, logit-margin, activation & attribution patching
│   ├── phase_g_manuscript.py             # Decoding penalties, 7B LoRA, and 7-benchmark sweeps
│   └── phase_h_cot_passk.py              # Cross-family dual-judge CoT-Pass@K verifier (85,473 rollouts)
├── paper/
│   ├── main.tex / main.pdf               # Full ICLR-formatted manuscript (17 pages, 0 warnings)
│   ├── references.bib                    # 38 verified BibTeX citations
│   ├── make_figures.py                   # Vector PDF figure generator (6 figures)
│   └── figures/                          # Publication-grade vector figures
├── slides/                               # Reproducible presentation deck builder & vector assets
├── data/                                 # Benchmark splits (MATH-500, Perturb-S/H, AMC23, AIME24/25, GSM8K)
├── results_hpc/ & results_pragya/        # Clean JSON experiment summaries (raw checkpoints gitignored)
├── tests/                                # Automated CPU unit tests (17 tests covering math invariants)
├── .github/workflows/ci.yml              # GitHub Actions syntax + pytest CI
└── requirements.txt
```

---

## Quickstart & Reproduction

### 1. Run Unit Tests & Invariant Checks (CPU, <1s)
```bash
pip install -r requirements.txt
python -m py_compile col864_eval/*.py scripts/*.py tests/*.py
pytest -v tests/
```

### 2. Reproduce Core GPU Experiments (Single 80 GB A100)
```bash
# 5-template behavioral & loop decomposition (full MATH-500 x 8)
python scripts/exp_w2_template_loops.py \
  --mode eval --tag qwen15b_base --model Qwen/Qwen2.5-Math-1.5B --n-samples 8 --save-rollouts

# Causal Hybrid Prefix Decoding (trained first k tokens -> untouched base)
python scripts/exp_p0_clean_selection_and_hybrid.py \
  --mode hybrid_prefix --tag 15b_gt \
  --base-model Qwen/Qwen2.5-Math-1.5B --trained-ckpt <path_to_gt_ckpt> --n-samples 4

# Zero-leakage MATH-train neuron selection & zero-training clamping
python scripts/exp_p0_clean_selection_and_hybrid.py \
  --mode clean_select \
  --base-model Qwen/Qwen2.5-Math-1.5B --trained-ckpt <path_to_noloop_ckpt>

# Matched fp32 Full-FT GRPO (exact A_i(code) == 0 code-neutral reward)
python scripts/exp_w1_matched_fullft.py \
  --base-model Qwen/Qwen2.5-Math-1.5B --run-name qwen15b_codeneutral_s42 \
  --reward boxed_codeneutral --seed 42 --steps 200 --lr 1e-6 --beta 0.0
```

### 3. Rebuild Paper Figures & Manuscript
```bash
python paper/make_figures.py
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

---

## Ongoing Validation & Transparent Limitations

- **Sparse Prune-and-Bud RLVR (`exp_budding_surgical.py` / `exp_p0_fair_baselines.py`):** Initial single-seed runs on `Qwen2.5-Math-1.5B` showed `0.076%` sparse neuron budding (`0.582` `MATH-500`, `0.716` `GSM8K`) outperforming `1e-6` Full-FT (`0.558`, `0.671`) and random budding (`0.505`, `0.515`), while `7B` showed `0.036%` `static_dw` budding matching Full-FT (`0.626` vs. `0.626`). Full-FT learning-rate sweeps (`1e-6, 3e-6, 1e-5`), matched-parameter LoRA, RMSNorm-only baselines, and 3-seed layer-matched controls are actively running before integrating sparse budding into the final manuscript.
- **Base-only neuron selection:** Attempting to isolate loop neurons without an RL delta (`(h_pre_loop - h_loop_onset) * ∂M_loop/∂h`) degraded accuracy (`0.23–0.32`), confirming that attribution currently relies on the RL update direction.
- **Horizon & Verifier Scope:** Results target early-horizon RLVR (`100–200` steps); `1,000`-step trajectories and `Qwen2.5-32B-Instruct` CoT-judge calibration are queued next.
