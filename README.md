# COL864 project: RLVR with random and format rewards on Qwen2.5-Math

COL864 (Special Topics in AI), IIT Delhi. Abhiram Dharme and Satwik.

This repository holds two connected lines of work that share one evaluation package:

- **Part A (Abhiram):** context-gated loop termination, format unmasking, a 1.5B to 7B regime transition,
  mechanistic circuits and CoT-Pass@K. Manuscript: `paper/main.tex` / `paper/main.pdf`.
- **Part B (Satwik):** why random rewards "work" for Qwen2.5-Math: prompt-template dependence of the gains, a
  fair (best-template) comparison across model size, code-reasoning tests, and where the RL update acts (KL).
  Manuscript: `paper/draft_nov21/main.tex`; findings summary: `docs/FINDINGS_satwik.md`.

## Repository structure

```text
col864-project/
├── col864_eval/          SHARED: prompts/templates, vLLM generation, grading (SymPy), pass@k, reports
├── third_party/          Shao et al.'s grader (verbatim, see third_party/shao_grader/SOURCE.txt) [Part B]
├── data/                 Evaluation sets (see "Datasets")
├── scripts/              All training, evaluation and analysis code (Part A: phase_*.py, run_eval.py, ...;
│                         Part B: see the Part B table; PBS job files pragya_*.pbs)
├── tests/                Unit tests for col864_eval (grader, pass@k, partition, prompts, report)
├── results/              Inputs (training sets, scored pools), pre-registrations results/prereg_*.md [Part B], and Part A summaries
├── results_hpc/          Part A summary JSONs (Phases E-H)
├── paper/                Part A manuscript and figures; paper/draft_nov21/ = Part B manuscript
├── FINDINGS.md           Joint findings summary (both parts)
├── docs/                 Part B project tracker and detailed findings (FINDINGS_satwik.md / findings_satwik.tex)
├── artifacts/            Part A rollout/progress artifacts
├── PROJECT_TRACKER.md    Part A experiment ledger;  insights.md, KT.md: Part A notes
├── requirements.txt      Main environment (pinned)
└── requirements-openrlhf.txt   Separate environment for Shao et al.'s OpenRLHF recipe [Part B]
```

Shared files used by both parts: `col864_eval/*`, `scripts/run_grpo.py`, `scripts/phase_bc_nov3.py`. Part B extends
them only through opt-in environment variables (`COL864_BASE`, `COL864_MAX_STEPS`, `COL864_DTYPE`, `TEMPLATE`,
`TRAIN_TEMPLATE`, `EVAL_DATA`, `N_PROBLEMS`, ...); with none set they behave exactly as Part A's versions (checked:
identical prompts, training config and constants, and all `tests/` pass).

## Setup

```bash
conda create -n col864 python=3.12 && conda activate col864
pip install -r requirements.txt
python -m pytest tests/            # 11 tests, CPU only (pytest 8.4.2)
# Only for Shao et al.'s recipe (Part B, scripts/pragya_shao_recipe.pbs):
conda create -n spurious python=3.10 && conda activate spurious
git clone https://github.com/ruixin31/Spurious_Rewards ext/Spurious_Rewards
git -C ext/Spurious_Rewards checkout 33b9f85d5b099fabade71f562e75db719f5feaf2
pip install -r requirements-openrlhf.txt && pip install -e ext/Spurious_Rewards/code
```

Hardware: NVIDIA A100 (40/80 GB). 1.5B GRPO runs use 1 GPU; the OpenRLHF recipe uses 4; 7B evaluation and KL use 1.
Models are downloaded from the Hugging Face Hub (`Qwen/Qwen2.5-Math-1.5B`, `Qwen/Qwen2.5-Math-7B`,
`Qwen/Qwen2.5-1.5B`, and Shao et al.'s released checkpoints
`stellalisy/rethink_rlvr_reproduce-{random,format,ground_truth}-qwen2.5_math_7b-lr5e-7-kl0.00-step150`).
The `scripts/pragya_*.pbs` files are PBS job scripts for the IIT Delhi PRAGYA cluster; submit them from the repo root
(they `cd` to `$PBS_O_WORKDIR`), and change the `#PBS -P` project line for another allocation. The Python commands
inside them run anywhere.

## Datasets

| File | Contents | Used by |
|---|---|---|
| `data/math500_test.jsonl` | MATH-500 (Lightman et al.) | both |
| `data/math_perturb_{simple,hard}.jsonl` | MATH-Perturb (Huang et al. 2025), 279 each, field `problem_id` | Part A |
| `data/math_perturb_{simple,hard}_uid.jsonl` | Same 279 problems and answers, field `unique_id` (`mp_hard/1`, ...) | Part B (`EVAL_DATA=...`) |
| `data/aime25.jsonl`, `data/base_probe_400.jsonl`, `data/high_loop_50_ids.json` | AIME 2025, probes | Part A |
| `data/qwen25math_fewshot_math.json` | Qwen2.5-Math 4-shot examples (template `qwen-fewshot4`) | Part B |
| `data/shao_labels/` | Shao et al.'s incorrect-label set | Part B |
| `results/edge_train_v2.jsonl`, `results/easy_train_v2.jsonl` | 1.5B GRPO training sets (from `results/math_train_pool.jsonl`, scored in `results/pool_scored_n8.jsonl`) | both |
| `results/qwen15gen_edge_train.jsonl` | Qwen2.5-1.5B (general) training set (from `results/qwen15gen_pool_scored_n8.jsonl`) | Part B |

---

# Part A (Abhiram)

## Deconfounding Early-Horizon RLVR: Context-Gated Loop Termination, Format Unmasking, Scale-Driven Regime Transitions, and Mechanistic Circuits

**COL864 (Special Topics in AI) Research Project — IIT Delhi**  
**Authors:** Abhiram Dharme (`cs5221139@iitd.ac.in`), Satwik (`cs5221150@iitd.ac.in`)  
**Full ICLR-Format Manuscript (16 pages, 5 vector figures):** [`paper/main.pdf`](paper/main.pdf)  
**Complete Verified Insights & Raw Numbers:** [`insights.md`](insights.md) · [`PROJECT_TRACKER.md`](PROJECT_TRACKER.md)

---

### TL;DR — What We Did & Why These Results Stand Out

Recent 2025–2026 papers on Reinforcement Learning with Verifiable Rewards (**RLVR / GRPO**) make sharply conflicting claims:
1. **Yue et al. (2025):** RLVR does *not* expand the `pass@k` reasoning frontier beyond Base — it only sharpens `pass@1`.
2. **Wen et al. (2025):** Base's high `pass@k` is inflated by lucky guesses with broken Chain-of-Thought; under **`CoT-Pass@K`**, RLVR genuinely expands valid reasoning.
3. **Shao et al. (2025):** Even *spurious* (format-only / random) rewards rival ground-truth verifiers on `Qwen2.5-Math`, attributed to switching into Python code.
4. **Yan et al. (2026):** Math memorization anchors localize to mid-late MLP layers (`L18–20`).

We ran a **controlled causal, mechanistic, scale-transition, and `CoT-Pass@K` audit** across **5 models** (`Qwen2.5-Math-1.5B`, `Qwen2.5-Math-7B`, `Gemma-4-E2B-it`, `Llama-3.2-3B-Instruct`, `Llama-3.2-3B` Base), **7 math benchmarks** (`1,000` evaluation problems including **post-2024 zero-contamination `AIME 2025`** and **`MATH-Perturb Simple/Hard`**), and **`85,473` dual-judged completions (`126` `CoT-Pass@K` evaluations)**.

#### Six Headline Discoveries

1. **Refuting Shao et al.'s "Python Code Is Necessary" Claim (Context-Gated Loop Termination):**
   - On `Qwen2.5-Math-1.5B`, Shao et al.'s negative control (`boxed_nocode`: reward `\boxed{}` only if no code) fails (`0.4153` vs Base `0.4100`) because it assigns *negative advantage* to the `53.5%` of Base rollouts that already produce clean boxed solutions.
   - Our orthogonalized **`boxed_codeneutral`** reward (exact zero GRPO advantage on code: $A_i(\text{code}) \equiv 0$) jumps to **`0.5487`** on full `MATH-500` (**`87.4%` of Shapley gain from within-NL loop rescue**, only `4.8%` from mode shift to code!).
   - Removing `\boxed{}` from the reward altogether (**`noloop_eos`**) hits **`0.5565`** on full `MATH-500`, **`0.4062`** on `AMC23`, and **`0.6813` (`+27.0` pts!)** on `GSM8K` — matching ground-truth `Edge-gold` (`0.5610` / `0.4016` / `0.6713`).
   - **Decoding controls fail:** Zero-training `repetition_penalty` (`1.05–1.20`) and `no_repeat_ngram_size=20` kill loops (`19.8% → 0–3%`) yet leave `pass@1` flat or *worse* because state-independent penalties corrupt valid repeated algebraic expressions. GRPO instead learns a **context-gated** termination circuit (`KL` spikes `4.8–5.8×` specifically at `loop_boundary`).

2. **Within-Family Scale Transition (`Qwen2.5-Math-1.5B → 7B`) Including Post-2024 `AIME 2025`:**
   - Holding architecture family fixed and scaling from **`1.5B` (`19.8%` Base loops)** to **`7B` (`2.6%` Base loops)** eliminates the Regime 1 loop attractor:
     - `noloop_eos` drops from **`+14.7` pts** at `1.5B` to **`-0.8` pts** at `7B`.
     - **True ground-truth RLVR (`7B GT`) breaks cleanly away from every format/hygiene control across all 7 benchmarks:** `+9.9` pts full `MATH-500` (`0.526 → 0.625`), `+10.9` pts `AMC23`, `+21.4` pts `GSM8K`, `+5.8` pts `MATH-Perturb Hard`, and **`2.0×` Base on post-2024 zero-contamination `AIME 2025`** (`0.0375 → 0.0750` `pass@1`; `0.167 → 0.333` `pass@16`).

3. **Four-Regime Cross-Family Taxonomy:**
   - **Regime 1 (`Qwen-1.5B`):** High base loops (`19.8%`) → loop-closure rewards match GT.
   - **Regime 2 (`Gemma-4-E2B-it`):** Low loops (`0.1%`), unboxed prose (`17.4%` boxed, `41.8%` latent single-final accuracy vs `14.3%` strict) → a 1-sentence strict-box prompt (0 training) gives **`+28.1` pts** (`0.424`), and format-only LoRA (`boxed_only`) reaches **`0.627`** (beating GT `0.577` on `MATH-500` and both OOD `MATH-Perturb` splits!).
   - **Regime 3 (`Llama-3.2-3B-Instruct` & `Qwen-7B`):** Clean, already-boxed base → **GT RLVR beats format-only everywhere**.
   - **Regime 4 (`Llama-3.2-3B` Base):** Absent latent competence (`0.022`) → both format (`0.038`) and GT (`0.033`) remain null.

4. **Resolving Yue et al. vs. Wen et al. via Dual-Judge `CoT-Pass@K` (`126` Evals, `85,473` Judged Rollouts):**
   - Verified with a cross-family 2-judge ensemble (`google/gemma-4-E2B-it` + `unsloth/Llama-3.2-3B-Instruct`, strict consensus `both VALID`, `99.7–100%` parse rate, validated by a `-41.9` pt drop on premature `<30`-word boxed controls):
   - **Yue et al. holds on math-pretrained in-domain `Qwen-1.5B` `MATH-500` ($N=64$):** Base is already `95.7%` CoT-valid, so Base converges at **`CoT-Pass@64 = 87.3%`** (= `Edge-Gold 87.3%`, > `Instruct 86.7%`), while zero-verifier `Edge-Boxed`/`Edge-Hygiene` add `+14.4–14.8` pts of genuine valid reasoning at `CoT-Pass@1` and hit `88.7%` at `CoT-Pass@64`.
   - **Wen et al. holds on unaligned Base & hard OOD:** On `Llama-3.2-3B` Base, validity collapses to **`50.9%`** (`Pass@16 23.3% → CoT-Pass@16 10.7%`); on `MATH-Perturb Hard`, Base drops to `89.3%` (`48.0%` `CoT-Pass@16`) while `nl_boxed_only` reaches **`56.0%`** (`+8.0` pts!).
   - **The `1.5B → 7B` transition reappears inside CoT faithfulness:** At `1.5B`, `noloop_eos` *raises* CoT validity (`93.7% → 96.7%`). At `7B`, format rewards *erode* validity (`94.3% → 92.7%`, `88.2%` on `boxed_nocode`), while **`7B GT` boosts BOTH `CoT-Pass@1` and faithfulness across every benchmark** (`MATH-500`: `48.2% → 60.7%`, `V|ok = 97.1%`; `GSM8K`: `53.1% → 75.6%`, `V|ok = 98.4%`; post-2024 `AIME 2025`: `3.3% → 7.3%` `CoT-Pass@1`, `16.7% → 30.0%` `CoT-Pass@16`, `V|ok = 97.2%`!).
   - **Methodological bonus:** Cross-family judging exposes up to `~40` pts of **same-family judge leniency bias** (`Llama-it` self-judging `Llama-Base` at `89–96%` vs `Gemma-4-it` catching hallucinated steps at `52–58%`).

5. **Mechanistic Circuit Discovery & Direct 2-Neuron Causal Clamping:**
   - **Static weight norms (`||ΔW||`) completely mislead:** Static norms place `233/256` top neurons in `L0–2` and share **`0/256` (`0.0%`) overlap** with dynamic causal gradient attribution (which places `179/256` in `L23–27` and matches exact margin shifts to `100.4%`). Knocking out Yan et al.'s `L18–20` band barely moves `Edge-gold` (`-0.7` pts).
   - **Universal shared circuit:** Ground-truth `Edge-gold` and format-only `boxed_only` share **`185/256` (`72.3%`, `710×` chance)** exact causal neurons, leave all `336` induction heads intact (`Δ = +0.0038`), and act via `89–91%` upstream activation re-gating of **two universal loop-onset gatekeeper super-neurons (`L24.N3508`, `L27.N6519`)** that rank `#1` and `#2` across all 6 independently trained `Qwen-1.5B` arms.
   - **Direct zero-training causal proof:** Zeroing or `2×`-shifting **only those 2 neurons (`0.0008%` of MLP width)** on untouched Base cuts NL loops by `-6.7` pts and lifts `pass@1` by **`+3.5` pts (`+4.5` pts above a norm-matched random-10 control)** without hurting code accuracy. Conversely, `Gemma-4-E2B-it` format unmasking localizes to **late Attention (`L21–34`: `126.9%` denoising)**.

6. **Precision Reproducibility Trap (`bf16` Master-Weight Underflow):**
   - Training full-weight GRPO at `lr = 1e-6` in pure `bfloat16` rounds Adam updates back to zero on **`98.0–99.5%`** of decoder parameters, silently fabricating false nulls (`0.426` vs `0.545` in `float32`). All valid experiments enforce `float32` master weights / `float32` LoRA with runtime dtype assertions.

---

### Headline Results Summary

#### `Qwen2.5-Math-1.5B` vs. `Qwen2.5-Math-7B` (`pass@1`, 7 Benchmarks)

| Scale / Arm | `M500-Full` (500) | `Perturb-H` (100) | `AMC23` (40) | `AIME24` (30) | **`AIME25`** (30, post-2024) | `GSM8K` (200) | Base/Arm Loop% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1.5B` Base** | 0.4100 | 0.1756 | 0.2781 | 0.0479 | 0.0521* | 0.4113 | 19.8% |
| `1.5B` `boxed_nocode` (Shao foil) | 0.4153 | 0.1762 | 0.2562 | 0.0437 | 0.0437* | 0.4662 | 15.9% |
| `1.5B` `boxed_codeneutral` ($A_{\text{code}}\!\equiv\!0$) | 0.5487 | 0.2244 | 0.3797 | 0.0521 | 0.0458* | 0.6675 | 2.0% |
| `1.5B` `noloop_eos` (no `\boxed`) | 0.5565 | 0.2175 | 0.4062 | 0.0604 | 0.0479* | 0.6813 | **1.0%** |
| `1.5B` `Edge-gold` (GT verifier) | 0.5610 | 0.2256 | 0.4016 | 0.0521 | **0.0604*** | 0.6713 | 1.6% |
| **`1.5B` `nl_boxed_only`** | **0.5743** | **0.2338** | **0.4172** | 0.0604 | 0.0417* | **0.6900** | 1.2% |
| **`7B` Base** | 0.5258 | 0.2525 | 0.4109 | 0.1250 | 0.0375 | 0.5587 | 2.6% |
| `7B` `boxed_nocode` | 0.4062 | 0.1706 | 0.2078 | 0.0563 | 0.0250 | 0.4537 | 1.5% |
| `7B` `noloop_eos` | 0.5175 | 0.2313 | 0.3656 | 0.0979 | 0.0500 | 0.5687 | 1.3% |
| `7B` `boxed_codeneutral` | 0.5545 | 0.2587 | 0.4672 | 0.1313 | 0.0521 | 0.6300 | 0.9% |
| **`7B` `GT` (true verifier)** | **0.6248** | **0.3106** | **0.5203** | **0.1333** | **0.0750** | **0.7725** | 0.7% |

*\*`1.5B` `AIME25` from Phase H Stage 2 (`phase_h_cot_passk_summary.json`).*

---

### Repository Map (Where Everything Lives)

```text
col864-project/
├── paper/
│   ├── main.pdf                      # Complete 16-page ICLR 2026 manuscript (START HERE!)
│   ├── main.tex                      # LaTeX source (iclr2026_conference.sty)
│   ├── references.bib                # Verified BibTeX citations
│   ├── make_figures.py               # Reproduces all 5 vector PDF figures from raw JSONs
│   └── figures/                      # fig1..fig5 publication vector PDFs
├── insights.md                       # Complete numbered synthesis of all 11 core insights
├── PROJECT_TRACKER.md                # Full experimental ledger & presentation blueprint
├── scripts/
│   ├── phase_d_workshop.py           # Phase D N=64 frontier, alpha-extrapolation, grafts
│   ├── phase_f_research.py           # Orthogonalized GRPO training & cross-family evals
│   ├── phase_f_mechinterp.py         # Mech-1..5: patching, 336-head audit, 250k-neuron attr
│   ├── phase_g_manuscript.py         # Decoding controls, 2-neuron clamping, G3 & 7B scale-up
│   └── phase_h_cot_passk.py          # Dual-judge CoT-Pass@K pipeline (126 evals, 85,473 rollouts)
├── col864_eval/                      # SymPy grader, pass@k utilities, contamination probes
├── data/                             # MATH-500, MATH-Perturb Simple/Hard, AMC23, AIME24/25, GSM8K
└── results_hpc/                      # All 162 verified Phase E-G JSON summaries + Phase H CoT-Pass@K JSON
```

---

### Reproducing Figures & Paper

```bash
## 1. Regenerate all 5 publication vector PDF figures directly from results_hpc/ JSONs
python3 paper/make_figures.py

## 2. Compile the ICLR 2026 manuscript
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

---

# Part B (Satwik): why random rewards "work" for Qwen2.5-Math

Manuscript `paper/draft_nov21/main.tex`. Findings with numbers and caveats: `docs/FINDINGS_satwik.md` (LaTeX:
`docs/findings_satwik.tex`). Full experiment log: `docs/PROJECT_TRACKER_satwik.md`. Every confirmatory analysis has a
pre-registration in `results/prereg_*.md`, written before its analysis was run.

## Pipeline

Generation and training write per-sample files `results/<tag>_<n>.jsonl` (64 samples per problem, T 0.7, top-p 0.95,
3,072 tokens). These raw files (17 GB) and the trained models are **not in the repository**; the commands below
regenerate them. Analysis scripts read them and write their summary files to `results/` (Part B outputs are not committed).

**Templates** (`col864_eval/prompts.py`, selected with `TEMPLATE=` at evaluation and `TRAIN_TEMPLATE=` in training):
`qwen-boxed` (ours), `qwen25-math-cot` (Shao et al.'s training template), `none` (bare problem), `sober`
(Hochlehnert et al.), `qwen-fewshot4` (4-shot). Output-file suffixes: none / `_shaotmpl` / `_none` / `_sober` / `_fs4`.

### 1. Evaluate a model (any template, any data)

```bash
# 150-problem level-stratified MATH-500 subset (default) or N_PROBLEMS=500 for all of MATH-500
TEMPLATE=qwen25-math-cot N_PROBLEMS=500 python scripts/phase_bc_nov3.py . eval150-fast \
    stellalisy/rethink_rlvr_reproduce-random-qwen2.5_math_7b-lr5e-7-kl0.00-step150 shao7b_random150_shaotmpl \
    shao7b_random150_shaotmpl_500.jsonl
# Base: same command with Qwen/Qwen2.5-Math-7B (tag base7b_shaotmpl). Greedy: GREEDY=1.
# MATH-Perturb: EVAL_DATA=data/math_perturb_hard_uid.jsonl N_PROBLEMS=279 (files *_mph_279.jsonl / *_mps_279.jsonl)
# On PRAGYA: qsub -v TAG=...,MODEL=...,OUT=... scripts/pragya_eval.pbs
```

### 2. Train 1.5B GRPO runs (TRL, our recipe)

```bash
# true reward / coin-flip reward, seed s; TRAIN_TEMPLATE=qwen25-math-cot for "shaot" runs (suffix _shaot)
python scripts/phase_bc_nov3.py . train-single grpo_edge_v2 --seed s --reward-seed s
python scripts/phase_bc_nov3.py . train-single grpo_edge_random_v2 --seed s --reward-seed s
# Qwen2.5-1.5B (general): COL864_BASE=Qwen/Qwen2.5-1.5B with arms grpo_q2_edge / grpo_q2_edge_random
# On PRAGYA: qsub -v ARM=grpo_edge_random_v2,SEED=s,RSEED=s scripts/pragya_arm.pbs (trains, then evaluates)
```
Hyperparameters (`scripts/run_grpo.py`): lr 1e-6, 8 completions per prompt, beta 0.01, 200 steps, fp32 master weights.

### 3. Shao et al.'s own recipe at 1.5B (OpenRLHF, `spurious` environment)

```bash
qsub -v REWARD=random0.5,SEED=1,TAG=shao15_random_s1 scripts/pragya_shao_recipe.pbs   # also SEED=2; REWARD=math,SEED=1 -> gt_s1
python scripts/export_check.py        # exported checkpoints really are the trained weights
```
Recipe: rollout batch 64 x 16 samples, train batch 128, lr 5e-7, no KL, 3,072 tokens, stopped at step 150 (4 A100s).

### 4. Where the update acts (KL)

```bash
python scripts/gating_kl.py compute <size>      # GPU; sizes in SIZES (e.g. 1p5b_shaorec_bf16w, 7b_bf16w_random150, q2_bf16w_true)
python scripts/gating_controls.py compute <size> # C1 matched random update, C3 component ablation
python scripts/gating_kl.py analyze && python scripts/gating_controls.py analyze
python scripts/r1_rule.py                        # pre-registered "recipe or size" rule
python scripts/base_repr_dist.py compute {m15|m7|q2} && python scripts/base_repr_dist.py analyze
# On PRAGYA: qsub -v SIZE=<size>[,SCRIPT=gating_controls.py|base_repr_dist.py] scripts/pragya_gating.pbs
```

## Claim -> script -> output

| Claim (docs/FINDINGS_satwik.md) | Analysis | Output | Needs (step) |
|---|---|---|---|
| 7B per-template and best-template gains (random +0.055, format +0.094, GT +0.153); MATH-Perturb | `python scripts/template_sweep.py [--data mph\|mps]` | `results/template_sweep*.json` | 7B Base + 3 checkpoints x 5 templates, 500 problems (1) |
| 7B reproduction, answering-share decomposition (27%), memorization null, code rate | `python scripts/shao7b_analysis.py` | `results/shao7b_analysis.{json,txt}` | as above + greedy (1) |
| Code vs text answers: share and accuracy | `python scripts/code_split_7b.py` | `results/code_split_7b.json` | as above (1) |
| Four-part split (41/0/30/30) and reconciliation with 27% | `python scripts/decomp_reconcile_7b.py` | `results/decomp_reconcile_7b.json` | as above (1) |
| 1.5B gains per template (our runs) | `python scripts/template_1p5b.py` | `results/template_1p5b.json` | (2) + evals (1) |
| 1.5B Shao recipe: best-template gain +0.001 vs 7B +0.055 | `python scripts/best_template_shaorec.py` | `results/best_template_shaorec.json` | (3) |
| Code rate does not track gain once answer rate is controlled (32 seeds, partial r -0.07) | `python scripts/behaviour_seeds.py` | `results/behaviour_seeds_*.json` | (2) |
| Per-problem gain tracks template cost | `python scripts/template_cost.py` | `results/template_cost.json` | (1), (2) |
| KL ratios, controls, R1 verdict "size" | step 4 | `results/gating_kl.json`, `results/gating_controls.json`, `results/r1_rule.json` | (2), (3), 7B checkpoints |
| Qwen2.5-1.5B (general) outcomes O1-O5 | `python scripts/q2_analysis.py` | `results/q2_analysis.json` | (2) with COL864_BASE |
| Base representation distance (pre-registered negative) | `python scripts/base_repr_dist.py analyze` | `results/base_repr.json` | step 4 |

Other Part B scripts (sanity checks and earlier pre-registered tests, each documented in its docstring):
`decode_control.py`, `termination_test.py`, `eps002_test.py`, `sharpen_correct.py`, `random7b_none.py`,
`final_layer_check.py`, `incorrect_label_check.py`, `notemplate_null_check.py`, `mixed_diag.py`, `olmo_gate.py`,
`analyze_seeds_pragya.py`, `recover_arm.py`.

Precision: 1.5B checkpoints are trained with fp32 master weights and deployed in bf16; KL uses "bf16w" (weights
rounded to bf16, fp32 arithmetic). Where fp32 and bf16 disagree, both are reported.
