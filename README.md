# Deconfounding Early-Horizon RLVR: Context-Gated Loop Termination, Format Unmasking, Scale-Driven Regime Transitions, and Mechanistic Circuits

**COL864 (Special Topics in AI) Research Project — IIT Delhi**  
**Authors:** Abhiram Dharme (`cs5221139@iitd.ac.in`), Satwik (`cs5221150@iitd.ac.in`)  
**Full ICLR-Format Manuscript (16 pages, 5 vector figures):** [`paper/main.pdf`](paper/main.pdf)  
**Complete Verified Insights & Raw Numbers:** [`insights.md`](insights.md) · [`PROJECT_TRACKER.md`](PROJECT_TRACKER.md)

---

## TL;DR — What We Did & Why These Results Stand Out

Recent 2025–2026 papers on Reinforcement Learning with Verifiable Rewards (**RLVR / GRPO**) make sharply conflicting claims:
1. **Yue et al. (2025):** RLVR does *not* expand the `pass@k` reasoning frontier beyond Base — it only sharpens `pass@1`.
2. **Wen et al. (2025):** Base's high `pass@k` is inflated by lucky guesses with broken Chain-of-Thought; under **`CoT-Pass@K`**, RLVR genuinely expands valid reasoning.
3. **Shao et al. (2025):** Even *spurious* (format-only / random) rewards rival ground-truth verifiers on `Qwen2.5-Math`, attributed to switching into Python code.
4. **Yan et al. (2026):** Math memorization anchors localize to mid-late MLP layers (`L18–20`).

We ran a **controlled causal, mechanistic, scale-transition, and `CoT-Pass@K` audit** across **5 models** (`Qwen2.5-Math-1.5B`, `Qwen2.5-Math-7B`, `Gemma-4-E2B-it`, `Llama-3.2-3B-Instruct`, `Llama-3.2-3B` Base), **7 math benchmarks** (`1,000` evaluation problems including **post-2024 zero-contamination `AIME 2025`** and **`MATH-Perturb Simple/Hard`**), and **`85,473` dual-judged completions (`126` `CoT-Pass@K` evaluations)**.

### Six Headline Discoveries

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

## Headline Results Summary

### `Qwen2.5-Math-1.5B` vs. `Qwen2.5-Math-7B` (`pass@1`, 7 Benchmarks)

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

## Repository Map (Where Everything Lives)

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

## Reproducing Figures & Paper

```bash
# 1. Regenerate all 5 publication vector PDF figures directly from results_hpc/ JSONs
python3 paper/make_figures.py

# 2. Compile the ICLR 2026 manuscript
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```
