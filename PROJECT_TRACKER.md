# COL864 Project Tracker

**Project:** Outcome-Only GRPO on Reasoning Models: Pass@k Ceiling, Loop-vs-Code Confounds, MLP Neuron Localization, and Cross-Family Controls  
**Models:**
- **Qwen arm (anchor to Phase A–D):** `Qwen/Qwen2.5-Math-1.5B` and `Qwen/Qwen2.5-Math-1.5B-Instruct`
- **Gemma arm (latest Gemma 4):** `google/gemma-4-E2B` and `google/gemma-4-E2B-it` (`Gemma4ForConditionalGeneration`, 2.3B effective / 5.1B with multimodal embeddings; vision & audio towers frozen during GRPO)
- **Llama arm (latest dense Llama fitting 40 GB VRAM):** `unsloth/Llama-3.2-3B` and `unsloth/Llama-3.2-3B-Instruct` *(Llama 4 Scout/Maverick are 109B/402B total MoE and cannot fit full-weight GRPO + neuron diffing on a single 40 GB A100)*
**Benchmarks:** `MATH-500` (150-problem level-stratified subset and full 500-problem contamination probe) and `MATH-Perturb` (`Simple` / `Hard`)

---

Knowledge transfer for the whole project: [`KT.md`](KT.md).

## Current Status (2026-11-24 09:35 IST — Phases A–G 100% Complete; Phase H `CoT-Pass@K` Stage 1 Complete, Stage 2 Queued)

All **five** Phase F–G PBS jobs (`1158833`, `1159216`, `1159652`, `1159653`, `1159223`) exited cleanly with **`RC 0`**, and **Phase H (`CoT-Pass@K`) Stage 1** finished all **52/52** saved-text evaluations (**62,918** dual-judged rollouts):
- **`1162214.pbshpc` (`STDIN` Stage 1) — STAGE 1 DONE (`52/52` evals, `62,918` rollouts):** Completed full cross-family 2-judge (`gemma-4-E2B-it` + `Llama-3.2-3B-Instruct`) `CoT-Pass@K` across Phase D `N=64` (`CoT-Pass@1..64`), Phase E/F `N=16` (`MATH-500`, `Perturb-Simple`, `Perturb-Hard` for all 8 Qwen-1.5B arms + Gemma/Llama), and `MATH-500 Full 500×2` (`1.5B` & `7B`), plus `qwen7b_base` Stage 2 generation.
- **`1162420.pbshpc` (`STDIN` Stage 2) — QUEUED (`standard`, `walltime=06:00:00`):** Subprocess-isolated Stage 2 full-text generation + 2-judge `CoT-Pass@K` for remaining `7B` arms (`MATH-500`, `Hard`, `AMC23`, `AIME24`, `AIME25`, `GSM8K`), `1.5B` OOD (`AMC23`, `AIME24`, `AIME25`, `GSM8K`), and Gemma/Llama `Perturb`.
- **`1158833.pbshpc` (`col864_phaseF`) — DONE (`RC 0`):** All Phase F training, evaluations, and grafts complete, including `llama_base_lora` (`boxed_only` and `gt`).
- **`1159216.pbshpc` (`col864_mechR`) — DONE (`RC 0`):** Completed `qwen-core` (`Mech-1..5` across `edge_gold`, `boxed_only`, `boxed_nocode`, `Mech-3` 336-head audit, `Mech-5A` steering, `Mech-5B` top-1024 attribution surgery) and `qwen-arm` (`boxed_codeneutral`, `code_only`).
- **`1159652.pbshpc` (`col864_pGfast`) — DONE (`RC 0` at 14:13 IST):** Completed `G1A` (`repetition_penalty` `1.05..1.20`), `G1B` (`no_repeat_ngram_size = 0, 20, 15`), `G1C` (untruncated Base + `chat_strict_box` prompt controls on Gemma-it & Llama-it), `G2B` (fixed double-wide MLP `gemma-4-E2B-it` `Mech-2`/`Mech-4`), `G2C` (all 12 Gemma-it & Llama-it OOD `MATH-Perturb Simple` & `Hard` evals), and `G3` (all 32 multi-benchmark cells: `math500_full`, `amc23`, `aime24`, `gsm8k` across 8 valid fp32 Qwen-1.5B arms).
- **`1159653.pbshpc` (`col864_pG7b`) — DONE (`RC 0` at 19:59 IST):** Completed `Qwen2.5-Math-7B` Base + all 4 fp32-LoRA arms (`boxed_codeneutral`, `noloop_eos`, `gt`, `boxed_nocode`, 100 steps, `len=1024`, `lora_B_fro_norm = 0.80–0.99`) on `math500` & `hard`, plus 7B `Mech-1`/`Mech-2`.
- **`1159223.pbshpc` (`col864_phaseG`) — DONE (`RC 0` at 23:31 IST):** Completed `G2A` (`phase_g_neuron_clamping.json`: massive-activation specificity audit + 8-condition direct 2-neuron/top-K clamping on untouched Base) and the combined **`7B × Larger Dataset Suite`** (`math500_full`, `amc23`, `aime24`, **`aime25`**, `gsm8k` across all 5 `Qwen2.5-Math-7B` arms; **91** `phase_g_eval_*.summary.json` files total).

Full synthesis of all verified findings and paper narrative: [`insights.md`](insights.md).

### 1. Completed Cross-Family & Prompt/Extraction Controls (`MATH-500` 150×16, `max_tokens=1536`)

Gemma-it and Llama rows are fp32-LoRA (`r=32, α=64, lr=2e-5`, 150 steps for `-it`, 120 steps for `llama_base`). `single_final` is the strict single-candidate final-answer extractor evaluated on full untruncated text (`phase_g_eval_*`).

| Model / Family | Arm / Condition | `pass@1` | `pass@16` | `single_final` | `lenient_v2` | Loop % | Code % | Boxed % | Premature Box % |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemma-4-E2B-it` | Base (`phase_f` / `untrunc`) | 0.1396 / 0.1429 | 0.3467 / 0.3600 | — / **0.4179** | 0.4150 / 0.4138 | 0.04% / 0.13% | 0.0% | 17.1% / 17.4% | 0.0% |
| `gemma-4-E2B-it` | **Prompt-only `chat_strict_box` (0 RL)** | **0.4242** | 0.6533 | **0.5700** | 0.5625 | 0.0% | 0.0% | **47.6%** | 0.17% |
| `gemma-4-E2B-it` | LoRA `boxed_only` (format reward) | **0.6271** | **0.7600** | — | **0.6442** | 0.21% | 0.0% | **72.7%** | 0.0% |
| `gemma-4-E2B-it` | LoRA `gt` (graded reward) | 0.5767 | 0.7467 | — | 0.6250 | 0.0% | 0.0% | 67.3% | 0.0% |
| `Llama-3.2-3B-Instruct` | Base (`phase_f` / `untrunc`) | 0.3113 / 0.3117 | 0.7800 / 0.7733 | — / **0.3738** | 0.3696 / 0.3708 | 0.79% / 0.54% | 1.1% / 1.2% | 74.3% / 74.6% | 0.0% |
| `Llama-3.2-3B-Instruct` | **Prompt-only `chat_strict_box` (0 RL)** | **0.3950** | 0.7533 | **0.4037** | 0.4071 | 0.58% | 0.6% | **88.5%** | 0.13% |
| `Llama-3.2-3B-Instruct` | LoRA `boxed_only` (format reward) | 0.4275 | 0.7800 | — | 0.4283 | 0.13% | 0.5% | 93.8% | 0.0% |
| `Llama-3.2-3B-Instruct` | LoRA `gt` (graded reward) | **0.4617** | **0.7933** | — | **0.4621** | 0.46% | 0.0% | 93.3% | 0.0% |
| `Llama-3.2-3B` (Base) | Base (`phase_e_eval_llama_base`) | 0.0221 | 0.2333 | — | — | 14.3% | 0.7% | 34.4% | — |
| `Llama-3.2-3B` (Base) | **LoRA `boxed_only` (Regime 4 null)** | **0.0375** | **0.3200** | — | **0.0462** | 11.0% | 0.04% | **87.2%** | **16.25%** |
| `Llama-3.2-3B` (Base) | **LoRA `gt` (Regime 4 null)** | **0.0329** | **0.2800** | — | **0.0471** | 14.0% | 0.0% | **61.3%** | **8.46%** |
| `Qwen2.5-Math-7B` (Base) | **Base (`phase_g_eval_qwen7b_base`)** | **0.5212** | **0.8867** | **0.5238** | 0.5233 | 2.13% | 68.7% | 86.1% | 0.25% |

*Note on Phase F Gemma-it & Llama-it full 150-problem summaries vs. first-20-problem streaming check:* In `phase_f_eval_gemma_it_lora_boxed_only_math500.summary.json` (all 150 problems), `pass_1 = 0.6271` (`lenient_v2 = 0.6442`), `gemma_it_lora_gt` has `pass_1 = 0.5767` (`lenient_v2 = 0.6250`), `llama_it_lora_boxed_only` has `pass_1 = 0.4275`, and `llama_it_lora_gt` has `pass_1 = 0.4617` (`+3.42` pts over `boxed_only`).

### 2. Completed Cross-Family OOD Generalization (`MATH-Perturb Simple` & `Hard`, 100×16, `G2C`)

| Model / Family | Arm | `Simple` `pass@1` (`single_final`) | `Simple` `pass@16` | `Simple` Boxed % | `Hard` `pass@1` (`single_final`) | `Hard` `pass@16` | `Hard` Boxed % |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemma-4-E2B-it` | Base | 0.0750 (`0.3519`) | 0.2900 | 7.8% | 0.0262 (`0.1794`) | 0.1800 | 2.8% |
| `gemma-4-E2B-it` | **LoRA `boxed_only`** | **0.4450 (`0.5012`)** | **0.7100** | **47.9%** | **0.2687 (`0.3081`)** | **0.5300** | **32.9%** |
| `gemma-4-E2B-it` | LoRA `gt` | 0.3756 (`0.4688`) | 0.6600 | 40.6% | 0.2281 (`0.2888`) | 0.4500 | 27.2% |
| `Llama-3.2-3B-Instruct` | Base | 0.2194 (`0.2512`) | 0.6700 | 77.8% | 0.0831 (`0.0906`) | 0.3800 | 76.5% |
| `Llama-3.2-3B-Instruct` | LoRA `boxed_only` | 0.3006 (`0.3013`) | 0.6800 | 94.6% | 0.1069 (`0.1094`) | 0.3900 | 90.8% |
| `Llama-3.2-3B-Instruct` | **LoRA `gt`** | **0.3219 (`0.3225`)** | **0.7100** | 93.0% | **0.1013 (`0.1044`)** | 0.3400 | 89.6% |
| `Qwen2.5-Math-7B` | Base | — | — | — | **0.2531 (`0.2537`)** | **0.5900** | 79.4% |

### 2B. Completed Multi-Benchmark Validation: `1.5B` (`G3`, 32 cells) & `7B` (`G4`, 35 cells incl. Post-2024 `AIME 2025`)

**A. `Qwen2.5-Math-1.5B` (all 8 valid fp32 arms across 970 problems):**

| Arm (`Qwen2.5-Math-1.5B`, fp32) | Full `MATH-500` (`500×8`) | `AMC23` (`40×16`) | `AIME24` (`30×16`) | `GSM8K-200` (`200×4`) |
| :--- | :---: | :---: | :---: | :---: |
| **`qwen_base`** | `0.4100` *(p@8 0.774, lp 19.8%)* | `0.2781` *(p@16 0.800, lp 19.2%)* | `0.0479` *(p@16 0.200, lp 14.0%)* | `0.4113` *(p@4 0.805, lp **32.1%**)* |
| `qwen200f_boxed_nocode` | `0.4153` *(p@8 0.808, lp 15.9%)* | `0.2562` *(p@16 0.850, lp 18.6%)* | `0.0437` *(p@16 0.233, lp 11.5%)* | `0.4662` *(p@4 0.835, lp 25.6%)* |
| `qwen200f_boxed_only` | `0.5403` *(+13.0, p@8 0.790)* | `0.3906` *(+11.3, p@16 0.725)* | **0.0646** *(+1.7, p@16 0.200)* | `0.6550` *(+24.4, p@4 0.905)* |
| **`qwen200f_boxed_codeneutral`** | `0.5487` *(+13.9, p@8 0.798)* | `0.3797` *(+10.2, p@16 0.800)* | `0.0521` *(+0.4, p@16 0.200)* | `0.6675` *(+25.6, p@4 0.880)* |
| `qwen200f_code_only` | `0.5523` *(+14.2, p@8 0.784)* | `0.4094` *(+13.1, p@16 0.725)* | `0.0458` *(-0.2, p@16 0.233)* | `0.6763` *(+26.5, p@4 0.885)* |
| **`qwen200f_noloop_eos`** | `0.5565` *(+14.7, p@8 0.794)* | `0.4062` *(+12.8, p@16 0.825)* | `0.0604` *(+1.3, p@16 0.267)* | `0.6813` *(+27.0, p@4 0.885)* |
| `qwen_edge_gold` | `0.5610` *(+15.1, p@8 0.800)* | `0.4016` *(+12.4, p@16 0.750)* | `0.0521` *(+0.4, p@16 0.233)* | `0.6713` *(+26.0, p@4 0.875)* |
| **`qwen200f_nl_boxed_only`** | **0.5743** *(**+16.4**, p@8 0.798)* | **0.4172** *(**+13.9**, p@16 0.800)* | `0.0604` *(+1.3, p@16 0.167)* | **0.6900** *(**+27.9**, p@4 0.880)* |

**B. `Qwen2.5-Math-7B` fp32-LoRA (`r=32`, 100 steps, `len=1024`) across ALL 7 benchmarks (`Larger Model × Larger Datasets`):**

| Arm (`Qwen2.5-Math-7B`) | `MATH-500` (`150×16`) | **Full `MATH-500`** (`500×8`) | `Perturb Hard` (`100×16`) | `AMC23` (`40×16`) | `AIME24` (`30×16`) | **`AIME 2025`** (`30×16`) | `GSM8K-200` (`200×4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen7b_base`** | `0.5212` *(lp 2.1%)* | `0.5248` *(p@8 0.818)* | `0.2531` *(p@16 0.590)* | `0.3969` *(p@16 0.800)* | `0.1229` *(p@16 0.300)* | `0.0375` *(p@16 0.200)* | `0.5550` *(p@4 0.920)* |
| `qwen7b_lora_boxed_nocode` | `0.4108` *(-11.0)* | `0.4160` *(-10.9)* | `0.1631` *(-9.0)* | `0.2062` *(-19.1)* | `0.0479` *(-7.5)* | `0.0229` *(-1.5)* | `0.4587` *(-9.6)* |
| **`qwen7b_lora_noloop_eos`** | `0.5183` *(-0.3)* | `0.5170` *(-0.8)* | `0.2412` *(-1.2)* | `0.3609` *(-3.6)* | `0.0958` *(-2.7)* | `0.0521` *(+1.5)* | `0.5713` *(+1.6)* |
| **`qwen7b_lora_boxed_codeneutral`** | `0.5554` *(+3.4)* | `0.5533` *(+2.9, p@8 0.818)* | `0.2606` *(+0.8)* | `0.4484` *(+5.2)* | **0.1375** *(+1.5)* | `0.0500` *(+1.3)* | `0.6288` *(+7.4, p@4 0.920)* |
| **`qwen7b_lora_gt` (true verifier!)** | **0.6167** *(**+9.6**)* | **0.6240** *(**+9.9**, p@8 0.822)* | **0.2925** *(**+3.9**, p@16 0.630)* | **0.5062** *(**+10.9**, p@16 0.850)* | `0.1271` *(+0.4, **p@16 0.367**)* | **0.0750** *(**2.0×**, **p@16 0.300**)* | **0.7688** *(**+21.4**, p@4 0.945)* |

### 3. Completed Decoding-Time Loop-Breaking Controls on `Qwen2.5-Math-1.5B` Base (`G1A` & `G1B`)

**A. vLLM `repetition_penalty` sweep (`MATH-500` 150×16 & `MATH-Perturb Hard` 100×16, `max_tokens=1536`):**

| Arm / Decoding Control | `MATH-500` `pass@1` | `MATH-500` `pass@16` | `MATH-500` Loop % | `MATH-500` `nl_noloop_acc` | `MATH-500` `code_acc` | `Hard` `pass@1` | `Hard` Loop % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-Math-1.5B` Base (`rp=1.00`) | 0.4163 | 0.8067 | 20.04% | **0.6467** (boxed) / 0.5227 | 0.5056 | 0.1756 | 17.31% |
| Base + `rep_penalty = 1.05` | **0.4654** | 0.8333 | 7.37% | 0.5350 | 0.4820 | **0.1925** | 7.19% |
| Base + `rep_penalty = 1.10` | 0.4625 | **0.8467** | 2.13% | 0.5111 | 0.4526 | 0.1787 | 1.81% |
| Base + `rep_penalty = 1.15` | 0.4217 | 0.8000 | **0.50%** | 0.4844 | 0.3977 | 0.1500 | **0.44%** |
| Base + `rep_penalty = 1.20` | 0.3467 | 0.7867 | 3.12% | 0.4367 | 0.3146 | 0.0919 | 4.31% |
| **GRPO `noloop_eos` (0 `\boxed{}` reward)** | **0.5613** | 0.8200 | **0.58%** | **0.6165** | **0.5453** | **0.2175** | **1.88%** |
| **GRPO `boxed_codeneutral` ($A_{\text{code}}\equiv 0$)** | **0.5525** | 0.8200 | **1.83%** | **0.6694** | **0.5258** | **0.2244** | **2.19%** |

**B. Hard N-gram blocking `no_repeat_ngram_size` on `high_loop_50_ids` (`50 × 4 = 200` rollouts, `max_new_tokens=1024`, `phase_g_norepeat20.json`):**
- `no_repeat_ngram_size = 0` (Base): `pass@1 = 0.3400` (`single_final = 0.3550`), `loop_rate = 0.3500` (`nl_loop_rate = 0.5036`), `nl_acc = 0.2590`, `code_acc = 0.5246`.
- `no_repeat_ngram_size = 20`: `pass@1 = 0.3150` (`single_final = 0.3300`), `loop_rate = 0.0200` (`nl_loop_rate = 0.0274`), `nl_acc = 0.2671`, `code_acc = 0.4444`.
- `no_repeat_ngram_size = 15`: `pass@1 = 0.2700` (`single_final = 0.2850`), `loop_rate = 0.0000`, `nl_acc = 0.2000`, `code_acc = 0.4154`.

### 4. Completed Grafts & Mechanistic Circuit Results (`phase_f_mechinterp_qwen_core.json` & `phase_f_mechinterp_gemma_it_lora_boxed_only.json`)

| Graft (`MATH-500` 150×16) | MLP only | Attention only | Full trained model |
| :--- | ---: | ---: | ---: |
| Qwen `boxed_codeneutral` (strict `pass@1`) | **0.5321** | 0.4900 | **0.5525** |
| Gemma-it `boxed_only` (strict / `lenient_v2`) | **0.5317** / **0.6092** | 0.3158 / 0.5100 | **0.6271** / **0.6442** |

- **Fixed `gemma-4-E2B-it` `Mech-2` & `Mech-4` (`phase_f_mechinterp_gemma_it_lora_boxed_only.json`):** With the per-layer variable-width MLP patch (`6144` on L0–14, `12288` on L15–34), `Mech-2` activation patching shows that **late Attention (`L21–34`) denoises `126.9%` (`1.2692`) of the format-unmasking logit margin** (all-Attention `94.7%`) while mid-layer MLPs (`L4–17`) denoise `56.3–58.3%` (all-MLP `63.3%`). In `Mech-4`, `94.0%` of the signed neuron attribution magnitude lies in the double-wide layers `L15–34`.
- **Completed `qwen-core` (`phase_f_mechinterp_qwen_core.json`):**
  - **72.3% exact causal loop-neuron overlap (`185 / 256`, $710\times$ chance)** between ground-truth `edge_gold` and format-only `boxed_only` (`95 / 256` with `boxed_nocode`; `142 / 256` on code-trigger neurons).
  - **0 / 256 (`0.0%`) overlap** between `edge_gold`'s dynamic causal loop/code neurons and Phase E's static `||\Delta W||` top-256 neurons (`edge_loop256_vs_static256 = 0`, `edge_code256_vs_static256 = 0`).
  - **Universal #1 and #2 loop-gatekeeper neurons across all 4 Qwen arms (`edge_gold`, `boxed_only`, `boxed_nocode`, `noloop_eos`):** **`L24.N3508`** (#1 in all 4 arms: `attr = +0.1465 / +0.2025 / +0.0321 / +0.2648`) and **`L27.N6519`** (#2 in all 4 arms: `attr = +0.0434 / +0.0664 / +0.0169 / +0.1002`).
  - **Code-fence gatekeeper neuron (`L27.N7449`):** #1 causal code-trigger neuron in `boxed_nocode` (`attr = +0.1862`, `dla_input_firing = +0.1904`), whose output unembedding direction directly promotes `` [' ```', '```', ' """'] `` and suppresses LaTeX `['$(', '\\(']`.
  - **`Mech-3` (336-head induction/copy audit):** Top-15 period-$P$ induction heads (`0.27391` in Base) shift by only `+0.00384` (`edge_gold`), `+0.00342` (`boxed_only`), and `-0.00043` (`boxed_nocode`); copy heads (`0.25796`) shift by `-0.00014` to `+0.00016`. GRPO does not disable attention induction heads; late MLPs override the residual stream at the loop boundary.
  - **`G2A` Massive-Activation Specificity & Direct 2-Neuron Clamping (`phase_g_neuron_clamping.json`):** `L24.N3508` is near zero at `prompt_bos` (`-1.16`), rises to `-12.69` pre-loop, and surges to **`-19.92` (`17.2×` BOS)** at `loop_onset`, where GRPO attenuates it `2.6–2.85×` more strongly than pre-loop (`-16.35` in `edge_gold`, `-13.66` in `noloop_eos`); `L27.N6519` similarly surges `+9.50 -> +17.06 -> +29.73` (`+26.35` / `+21.52`). Zeroing (`scale_top2_0p0`) or `2×`-shifting **only these 2 neurons out of 250,880 (`0.0008%`)** on untouched Base cuts `nl_loop_rate` (`50.4% -> 43.7%`), lifts `boxed_rate` (`54.0% -> 59.0%`), and lifts `pass@1` from `0.3400 -> 0.3750` (`+3.5` pts; `+4.5` pts over the norm-matched random-10 control `0.3300`).
  - **`Mech-5B` Attribution Top-1024 Knockout (`phase_f_eval_qwen_knockout_attr1024_math500.summary.json`):** `pass@1 = 0.5608` vs `Edge-gold` `0.5625` — confirming that local weight edits on late neurons are tiny and the firing shift $\Delta h$ is driven by the distributed `L4–20` upstream cascade.

> **Historical note — Phase E bf16 master-weight bug (found 2026-11-19 08:50 IST):** `phase_e_crossfamily_neurons.py` loaded `qwen`, `qwen200`, `llama`, and `gemma` with `dtype=bfloat16`, rounding `lr = 1e-6` updates to zero (`98–99.5%` decoder weights unchanged vs. `0.01%` in Phase D fp32). All bf16 Phase E training arms are invalid; all Phase A–D runs, Phase E eval-only/intervention results, `qwen200f` fp32 runs, and Phase F/G (`float32` full or `float32` LoRA with runtime assertion) are valid.

---

## Presentation-Ready Core Insights (2-Day Wrap-Up Synthesis)

**Working Title:** *Escaping Failure Attractors: Causal Deconfounding and Mechanistic Circuits of Spurious-Reward GRPO in Math Reasoning Models*

### Insight 1 — Outcome-Only GRPO Sharpens `pass@1` Without Expanding the `pass@k` Reasoning Frontier
- Across `Qwen2.5-Math-1.5B` (`150` level-stratified `MATH-500` problems, $N=64$), true-verifier GRPO (`Edge v2`: `0.568`, `Uniform-filtered`: `0.576`), format-only GRPO (`Boxed-only`: `0.555`, `Hygiene`: `0.555`), and even `Edge-random` (`0.463`) all converge to the **exact same `pass@64` ceiling (`0.873–0.887`) as `Base` (`0.880`) and `Instruct` (`0.880`)**.
- Resampling all 34 boundary problems ($c \le 2/64$) at **$N=1,024$** confirms no frontier expansion: `Base` solves **20/34**, `Edge v2` solves **18/34** (exact two-sided McNemar $p = 0.625$), `Instruct` solves **17/34**, and 13 problems remain at `0/1024` across all models.
- Prefix contamination probe (`40% / 60% / 80%` problem prefixes on full `MATH-500`) finds `0.0%` exact tail match and `0/7` on v1 gained problems; 9 near-template train–test siblings ($\text{8-gram Jaccard} \ge 0.2$) were removed prior to all v2/Phase D–F runs.

### Insight 2 — Resolving the Shao et al. (2025) "Python-Code" Confound: Loop-Closure vs. Escape-to-Code
All 8 valid fp32 `Qwen2.5-Math-1.5B` arms (`200` steps, `len=1024`, evaluated on `150 MATH-500 × N=16 = 2,400` completions each):

| Arm (`Qwen2.5-Math-1.5B`, fp32) | Reward $R$ | `pass@1` | `pass@16` | Loop % | Code % | Boxed % | `code_box` (share / acc) | `nl_noloop_box` (share / acc) | `nl_loop` (share / acc) | Within-prob $\Delta_{\text{code}}$ / $\Delta_{\text{NL}}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base` (`qwen-boxed` prompt) | — | 0.4163 | 0.8067 | 20.0% | 52.5% | 73.3% | 50.0% / 53.1% | 22.3% / **64.7%** | 19.9% / 3.3% | ref |
| `Base` (plain-text NL prompt) | — | 0.4158 | 0.8133 | 21.9% | 48.8% | 73.4% | 46.8% / 53.9% | 24.9% / **61.7%** | 21.8% / 4.6% | ref (`nl`) |
| `boxed_nocode` (Shao foil) | $\mathbb{I}[\text{boxed} \land \neg\text{code}]$ | 0.4167 | 0.8267 | 16.6% | 31.0% | 76.2% | 29.2% / 49.3% | 43.7% / 58.7% | 16.3% / 9.9% | `-0.000` / `+0.074` |
| `boxed_only` | $\mathbb{I}[\text{boxed}]$ | 0.5454 | 0.8133 | 1.1% | 77.9% | 93.6% | 75.0% / 54.8% | 18.3% / **72.3%** | 1.1% / 19.2% | `-0.006` / **`+0.246`** |
| **`boxed_codeneutral`** | $\mathbb{I}[\text{boxed}]$ on NL; **$A_{\text{code}}\!\equiv\!0$** | **0.5525** | **0.8200** | **1.8%** | **64.7%** | 92.2% | 62.0% / 54.6% | **29.8%** / **70.8%** | 1.8% / 14.3% | `+0.008` / **`+0.234`** |
| **`code_only`** (no `\boxed{}` reward) | $\mathbb{I}[\text{has\_code}]$ | **0.5508** | 0.7933 | **0.8%** | **89.5%** | 94.1% | 85.4% / 57.1% | 8.7% / **72.6%** | 0.7% / 5.9% | `-0.005` / **`+0.217`** |
| `Edge-gold` (true verifier) | $\mathbb{I}[\text{correct}]$ | 0.5625 | 0.8267 | 1.0% | 76.0% | 92.8% | 72.6% / 56.2% | 20.0% / **76.2%** | 0.8% / 25.0% | `+0.010` / **`+0.283`** |
| **`noloop_eos`** (NO `\boxed{}`!) | $\mathbb{I}[\text{term} \land \neg\text{loop}]$ | **0.5613** | **0.8200** | **0.6%** | 74.7% | **93.0%** | — / 54.5% | — / **61.7%** (`nl_nl`) | **1.97%** (`nl_lp`) | — |
| **`nl_prompt + boxed_only`** | $\mathbb{I}[\text{boxed}]$ (plain NL prompt) | **0.5779** | **0.8267** | **1.2%** | **68.9%** | **94.9%** | 66.5% / **60.0%** | **28.2%** / 63.2% | 1.0% / 4.2% | `+0.033` / **`+0.288`** |

**OOD Generalization on `MATH-Perturb Simple` & `Hard` (`100 × 16 = 1,600` rollouts/arm — Falsifying Pure Memorization):**

| Arm (`Qwen2.5-Math-1.5B`, fp32) | `MATH-500` `pass@1` | `Perturb Simple` `pass@1` / `pass@16` | `Perturb Hard` `pass@1` / `pass@16` | `Hard` Loop % | `Hard` `nl_acc` (`nl_loop%`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Base` | 0.4163 | 0.3713 / 0.82 | 0.1756 / 0.53 | 17.3% | 0.143 (43.2%) |
| `boxed_nocode` | 0.4167 | 0.3513 / 0.82 | 0.1762 / 0.59 | 14.4% | 0.164 (23.0%) |
| `Edge-gold` (true verifier) | 0.5625 | 0.4788 / **0.87** | 0.2256 / 0.57 | 2.1% | 0.216 (8.4%) |
| `boxed_only` | 0.5454 | 0.4794 / 0.85 | 0.2175 / 0.56 | 2.3% | 0.259 (8.9%) |
| **`boxed_codeneutral`** | 0.5525 | 0.4688 / 0.83 | **0.2244** / **0.59** | 2.2% | 0.242 (6.0%) |
| `code_only` | 0.5508 | 0.4756 / 0.83 | 0.2100 / **0.51 ↓** | 1.6% | 0.236 (8.6%) |
| **`noloop_eos`** (no `\boxed{}`) | **0.5613** | **0.4881** / 0.85 | 0.2175 / 0.56 | 1.9% | 0.259 (7.5%) |
| **`nl_prompt + boxed_only`** | **0.5779** | **0.4969** / 0.84 | **0.2338** / **0.60** | 2.1% | **0.277** (4.6%) |

**Exact Oaxaca-Blinder / Shapley Decomposition of $\Delta\text{pass@1}$ (Mode Shift vs. Within-NL Rescue vs. Within-Code Gain):**

| Arm | $\Delta\text{pass@1}$ | Shapley: **Within-NL Rescue** | Shapley: **Mode Shift to Code** | Shapley: **Within-Code Gain** | Forward: Within-NL / Mode / Code | $r(\Delta P_1, \text{base\_loop})$ | $r(\Delta P_1, \text{base\_code})$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`boxed_codeneutral`** | **`+0.1362`** | **`+0.1190` (87.4%)** | `+0.0065` (4.8%) | `+0.0107` (7.9%) | 74.5% / 16.8% / 8.7% | **`+0.507`** | **`-0.447`** |
| `Edge-gold` | `+0.1462` | **`+0.1167` (79.8%)** | `+0.0095` (6.5%) | `+0.0200` (13.7%) | 53.6% / 30.2% / 16.2% | `+0.387` | `-0.376` |
| `boxed_only` | `+0.1292` | **`+0.1016` (78.6%)** | `+0.0135` (10.4%) | `+0.0142` (11.0%) | 49.9% / 37.0% / 13.1% | `+0.444` | `-0.386` |
| `nl_boxed_only` | **`+0.1621`** | **`+0.1049` (64.7%)** | `+0.0201` (12.4%) | `+0.0371` (22.9%) | 48.9% / 24.3% / 26.8% | **`+0.587`** | `-0.358` |
| `code_only` | `+0.1346` | **`+0.0822` (61.1%)** | `+0.0244` (18.1%) | `+0.0280` (20.8%) | 22.2% / 51.6% / 26.2% | `+0.444` | `-0.459` |

**Why this resolves the debate (four sharp takeaways):**
1. **No Simpson's paradox — NL is *already* stronger than code on the same problems:** On `Base`, clean boxed NL (`64.7%`) outperforms boxed code (`53.1%`) by `+11.6` pts; NL looks weak (`31.8%`) solely because `41.9%` of Base NL rollouts spiral into repetition loops (`19.9%` of all rollouts at `3.3%` acc) vs. `0.2%` of code. After GRPO, paired within-problem `code - nl_noloop` is **negative in every successful arm**: `-5.2` pts (`Edge-gold`), `-4.5` pts (`boxed_only`), `-2.4` pts (`boxed_codeneutral`), `-6.8` pts (`code_only`), and `-5.3` pts (`nl_boxed_only`).
2. **Why Shao et al.'s `boxed_nocode` (`0.4167`) collapsed — and why `boxed_codeneutral` (`0.5525`) proves code is NOT necessary:** Penalizing code (`R = boxed & !code`) applies negative advantage (`A < 0`) to `50%` of Base's policy that already produces clean boxed solutions, causing destructive KL interference (`KL = 0.0040`, dropping `nl_nl_box` acc `64.7% -> 58.7%` and leaving `nl_loop = 16.3%`). Simply giving code rollouts **exact zero advantage (`A_i ≡ 0`)** immediately recovers **`+13.6` pts (`0.5525`, beating `boxed_only` `0.5454`)**, with **87.4% of the Shapley gain coming from within-NL rescue** and only **4.8%** from mode shift!
3. **Two pathways around the same Base loop attractor (synthesizing Shao et al. + our results):**
   - *Pathway A — Direct NL Loop Closure (`boxed_codeneutral`, `nl_boxed_only`, `Edge-gold`):* Suppresses NL loops (`19.9% -> 1.0–1.8%`), preserving trajectory diversity (`pass@16 = 0.820–0.827`) and harvesting Base's superior NL derivations. Remarkably, **`nl_prompt + boxed_only` hits `0.5779`** (`KL = 0.00193`, avg length `461` toks), outperforming true-verifier `Edge-gold` (`0.5625`) on **every difficulty level L1–L4** (`L1: 0.779`, `L2: 0.685`, `L3: 0.785`, `L4: 0.521`).
   - *Pathway B — Escape-to-Code Bypass (`code_only`):* Reaches `0.5508` with zero `\boxed{}` reward by routing `89.5%` of rollouts into Python (where Base already has `0.2%` loop rate and `95.2%` boxing rate) — **but** within-problem `d_code = -0.005`, NL still beats code by `+6.8` pts, and collapsing to `89.5%` code **hurts `pass@16` (`0.807 -> 0.793`)**.
   - **Stratified proof:** On `Base` **NL-heavy problems** ($\le 25\%$ code, `n=34`, `bLoop = 37.3%`), every working arm jumps **`+21.0` to `+25.7` pts** (`code_only: +25.6`, `nl_boxed_only: +25.7`, `boxed_codeneutral: +22.6`, `Edge-gold: +21.9`), whereas on **Code-heavy problems** ($\ge 75\%$ code, `n=40`, `bLoop = 4.2%`), `boxed_only` (`+2.7`), `boxed_codeneutral` (`+2.8`), and `code_only` (`+2.2`) are nearly flat! **The causal bottleneck is the Base NL repetition attractor — Python code is merely one sufficient bypass, while direct NL closure is higher-ceiling and preserves `pass@16`.**

### Insight 3 — Three-Regime Cross-Family Taxonomy (Why Format Rewards Rescue, Unmask, or Fail)
Unbiased sample-0 extraction audit across 150 `MATH-500` problems (`strict \boxed{}` vs. SymPy `lenient_v2`) separates four model regimes:
1. **Regime 1 — Genuine Loop-Closure Rescue (`Qwen2.5-Math-1.5B`):** High base loops (`20.0%`), tiny strict-vs-lenient gap (`0.353 -> 0.367`, `+1.3%`). Format rewards genuinely fix unfinished looping trajectories and raise *both* strict and lenient `pass@1` (`+13–16` pts).
2. **Regime 2 — `Gemma-4-E2B-it` (instruction-tuned LoRA, not a Qwen-base match):** Full N=16 eval is strict `0.140` / lenient `0.415` / boxed `17.1%` / code `0%` / loop `0.04%`. Format-reward LoRA reaches strict `0.627` / lenient `0.644` / boxed `72.7%`. Graded-reward LoRA reaches strict `0.577` / lenient `0.625`. The earlier `+36` pt gap was a sample-0 audit (`0.133` vs `0.493`); the full eval gap is `+27.5` pts before training and `+1.7` pts after the format reward. Lenient also rises (`0.415` → `0.644`), so the change is not only boxing answers that were already marked correct.
3. **Regime 3 — `Llama-3.2-3B-Instruct` (instruction-tuned LoRA):** Full N=16 eval is strict `0.311` / lenient `0.370` / pass@16 `0.780` / boxed `74.3%` / code `1.1%` / loop `0.79%`. Format reward: `0.428`, pass@16 unchanged at `0.780`. Graded reward: `0.462`, pass@16 `0.793`. Graded reward is higher than format reward on this checkpoint. The earlier `+6.7` pt gap was a sample-0 audit; the full-eval gap is `+5.9` pts.
4. **Regime 4 — Absent Latent Competence (`Llama-3.2-3B` base, `Gemma-4-E2B` base):** Non-looping boxed accuracy is `4.7%` / `8.3%` — format rewards cannot surface reasoning competence that does not exist.

### Insight 4 — Mechanistic Localization: Static Weight Norms Mislead; Causal Patching Finds a Distributed Mid-Late MLP + Late-Attention Exit-Promotion Circuit
- **Weight updates are tiny and MLP-driven:** $\|\Delta\theta\|_F / \|\theta_{\text{base}}\|_F \approx 6.2\text{–}8.4 \times 10^{-5}$ (MLPs shift $3\times$ more than Attention). Parameter grafting shows **`Graft-MLP` (`0.549`, loop `3.0%`) beats `Graft-Attention` (`0.493`, loop `10.0%`) by `+5.6` pts**.
- **Critical Negative Result — Static Weight-Diff Neuron Norms Do NOT Localize the Causal Circuit:**
  - `boxed_only` (`+12.9` pts) and `boxed_nocode` (`+0.0` pts) have identical MLP score mass (`256.3` vs. `256.9`) and share **177 / 256** of the same top `L0–2` neurons, whereas `boxed_only` and `Edge-gold` (`+14.6` pts) share only **9 / 256**.
  - Static top-1,024 knockout (`0.560`) $\approx$ random-1,024 (`0.558`), top-1,024 transplant barely moves Base (`0.436`), and resetting all `26,880` MLP neurons in Yan et al.'s `L18–20` band barely affects `Edge-gold` (`0.556`, `-0.7` pts). Early `L0–2` weight-diff spikes are an architectural gain artifact (also seen in `Llama-3.2-3B` at zero accuracy gain), not the causal switch.
- **First Complete 250,880-Neuron Causal Attribution & Activation Patching Results (`Edge-gold` Mech-1/2 + Full `noloop_eos` Mech-1/2/4, `phase_f_mechinterp_qwen200f_noloop_eos.json`):**
  - **Exit Promotion (86%–92%) dominates Repeat Suppression (8%–14%) (`Mech-1`):** At real Base loop-onset positions, `Edge-gold` shifts exit-vs-repeat margin by `+0.349` nats (`86.1%` exit promotion vs `13.9%` repeat suppression); `noloop_eos` shifts it by **`+0.600` nats** (**`91.7%` exit promotion** `+0.551`: `\boxed` `+0.440` + `EOS` `+0.414` even with NO `\boxed{}` in reward, vs only `8.3%` repeat suppression `-0.050`). Temporally, KL spikes **$5\times$ at `loop_boundary` (`0.0454`)** vs `pre_loop` (`0.0095`) and `12×` vs `loop_rep1` (`0.0037`) — the circuit fires dynamically the instant a repetition loop starts!
  - **Mid-Late MLPs + Late Attention carry the causal loop-break (`Mech-2` denoising):** All-MLP patching recovers **`88.5%`** (`Edge-gold`) / **`93.9%`** (`noloop_eos`), and all-Attention recovers **`93.3%`** / **`94.9%`**. In `Edge-gold`, MLP bands peak in `L12–17` (`68.8%`) and `L4–11` (`60.4%`); in `noloop_eos`, `L4–11` (`71.2%`) and `L12–17` (`51.2%`) feed late single-layer MLP hubs at **`L26` (`49.9%`), `L24` (`43.4%`), `L27` (`30.6%`)**, while Attention peaks sharply in **`L21–27` (`71.6%` `Edge-gold`, `79.4%` `noloop_eos`)**.
  - **Exact 250,880-Neuron Attribution (`Mech-4` on `noloop_eos`) — Re-gating Pre-Existing Massive-Activation Gatekeepers (`88.7%` Firing vs. `11.3%` Output Weights!):**
    - First-order gradient Attribution Patching summed across all 250,880 neurons equals **`+0.6027` nats** — matching the exact `+0.6004` margin shift to **`100.4%`**!
    - **Firing-rate re-gating dominates output weight rewriting by $8\times$:** Direct Logit Attribution (`+0.1333`) splits into **`+0.1182` (`88.7%`) input/firing change** ($\Delta h \cdot \mathbf{w}_{\text{down, base}}$) vs. only **`+0.0151` (`11.3%`) output weight change** ($h_{\text{base}} \cdot \Delta \mathbf{w}_{\text{down}}$), while the remaining `78%` of total causal attribution (`+0.47` nats) amplifies indirectly through downstream layers!
    - **Complete inversion of static weight-diff localization:** **`0 / 256`** top causal neurons lie in `L0–10` (vs. `233 / 256` in `L0–2` for static weight norms!), while **`179 / 256` (`69.9%`) lie in `L23–27`** (`189 / 256` in `L21–27`; `L26: 56`, `L27: 63`).
    - **Two Massive-Activation Loop-Gatekeeper Super-Neurons carry `60.8%` of total attribution:**
      - **`L24.N3508`** (`attr = +0.2648`, **44.1%** of total loop-break margin; `h_base = -20.34 -> -13.94`, `dh = +6.40`; indirect cascade `dla = -0.030` feeds `L25–27`).
      - **`L27.N6519`** (`attr = +0.1002`, **16.7%**; `dla = +0.1201` with **`99.8%` from firing change** `h_base = +30.36 -> +21.97`, `dh = -8.39`).
      - Next hubs: `L27.N2491` (`attr = +0.050`, `h0 = +14.17, dh = -5.05`), `L26.N570` (`+0.049`), `L27.N6945` (`+0.042`).
      - Crucially, GRPO barely edits these neurons' own `down_proj` weights (`w_out ≤ 0.00027`); instead, upstream `L4–20` MLP/Attn updates attenuate their extreme `|h| = 14–30` base loop activations!
  - *Auto-populating from `1159216`:* `Mech-3` (336-head induction audit), `Mech-4` on `Edge-gold` / `boxed_only` / `boxed_nocode` / `boxed_codeneutral` / `code_only` (testing whether `L24.N3508` & `L27.N6519` are the universal shared loop-break switch across all arms!), and `Mech-5` (zero-training steering `Base + v_close` / `Edge - v_close` + attribution-ranked surgery).

### Insight 5 — Methodological Reproducibility Finding: `bf16` Master-Weight Underflow in Low-LR GRPO
- At standard RLVR learning rates (`lr = 1e-6`), loading models in `bfloat16` without `float32` master weights causes Adam updates to round back to zero (`98–99.5%` of decoder parameters remain bit-identical to Base, `KL ~ 2e-4`), silently producing false nulls (`0.426` vs. `0.545` on identical recipes). All valid runs enforce `float32` master weights or `float32` LoRA with runtime dtype assertions.

---

## Presentation Blueprint (12-Slide Deck for Prof. Parag — Ready to Build Now)

| Slide | Title / Core Message | Evidence / Visual | Status |
| :---: | :--- | :--- | :---: |
| **1** | **Title & Central Question:** Does outcome-only GRPO unlock new reasoning, or escape failure attractors? | 1-sentence thesis + model/benchmark scope (`Qwen2.5-Math-1.5B`, `Llama-3.2-3B`, `Gemma-4-E2B`; `MATH-500` & `MATH-Perturb`) | **READY** |
| **2** | **No Pass@k Frontier Expansion (Yue et al. + $N=1,024$ Audit)** | `pass@k` curves ($k=1..64$): `+15–17` pts at `pass@1`, flat `0.880` at `pass@64`; `N=1,024` boundary (`20/34` vs `18/34`, $p=0.625$); `0%` contamination | **READY** |
| **3** | **The Spurious-Reward Puzzle & Literature Foil (Shao et al. 2025)** | Phase D ladder (`Base 0.406` $\to$ `Random 0.463` $\to$ `Boxed 0.555` = `Hygiene 0.555` $\approx$ `Edge-gold 0.568`); why Shao claimed Python code drives it | **READY** |
| **4** | **No Simpson's Paradox: Base NL Beats Code When It Doesn't Loop** | 5-cell failure-mode stacked bar (`Base`: `nl_noloop_box 64.7%` > `code_box 53.1%`; `19.9%` `nl_loop` at `3.3%`) + within-problem paired deltas | **READY** |
| **5** | **Causal Deconfounding (`boxed_codeneutral`, `code_only`, `nl_boxed_only`, `noloop_eos`)** | Full 8-arm table + Oaxaca-Blinder Shapley bar chart (`boxed_codeneutral` **87.4% Within-NL**, `0.5525` vs `boxed_nocode` `0.4167`; `nl_boxed_only` `0.5779` > `Edge-gold`) | **READY** |
| **6** | **Two Pathways Around One Attractor (Stratified Proof)** | Gain by Base code-rate tercile (`NL-heavy: +21 to +26 pts` vs `Code-heavy: +2 to +3 pts`) + `code_only` `pass@16` drop (`0.793`) vs `boxed_codeneutral` (`0.820`) | **READY** |
| **7** | **OOD Generalization (`MATH-Perturb Simple` & `Hard`)** | All 8 Qwen arms on `MATH-500` vs `Perturb Simple` vs `Perturb Hard` | **READY** (numbers in the table above) |
| **8** | **Other model families** | Gemma-it and Llama-Instruct LoRA numbers are in. They are instruction-tuned LoRA, not a matched comparison to Qwen base full fine-tune. Llama base LoRA is still training. Qwen-Instruct was not trained. | **NUMBERS IN; NOT A MATCHED TABLE** |
| **9** | **MechInterp I — Why Static Weight Diffs & Yan L18–20 Fail** | Weight drift ($7\times 10^{-5}$), MLP (`0.549`) vs Attn (`0.493`) graft, `177/256` overlap (`boxed` vs `nocode`) vs `9/256` (`boxed` vs `gold`), static knockout/Yan L18–20 nulls | **READY** |
| **10** | **MechInterp II — Causal Activation Patching (`Mech-1` & `Mech-2`)** | `Edge-gold` Exit Promotion (**86%**) vs Repeat Suppression (**14%**) + 28×2 Layer×Component denoising heatmap (`MLP L12–17: 68.8%`, `Attn L21–27: 71.6%`) + `Loop` vs `Code` circuit comparison | **CORE READY**; full heatmap/arms filling via `1159216` |
| **11** | **MechInterp III — Induction Heads, Trigger Neurons & Zero-Training Steering (`Mech-3/4/5`)** | 336-head induction audit, top attribution-ranked neurons (Firing vs Write DLA + max-activating contexts), and `Base + v_close` / `Base + v_close_orth_code` / `Edge - v_close` steering table | **AUTO-FILLING** (`1159216` after `1158833`) |
| **12** | **Takeaways, Engineering Caveat (`bf16` Underflow), & Open Questions** | Summary of 4 scientific contributions + `bf16` master-weight lesson for RLVR reproducibility | **READY** |

---

## Detailed Phase A–E Archive (Historical Reference)

1. **Phase A–D consolidated findings (`Qwen2.5-Math-1.5B`, $N=64$ on 150-problem `MATH-500`):**
   - **Pass@1 rises (+15–19 pts), pass@64 stays flat (`0.880`).** True-verifier GRPO (`Edge v2`: `0.568` / `0.880`), `Uniform-filtered` (`0.576` / `0.873`), `Boxed-only` (`0.555` / `0.887`), and `Hygiene` (`0.555` / `0.887`) all match `Base` (`0.406` / `0.880`) at $k=64$, confirmed at $N=1,024$ on the 34 boundary problems (`Base` 20/34 vs. `Edge v2` 18/34, exact McNemar $p=0.625$).
   - **Literature boundary (what NOT to claim as new):** Format-only / boxed-only / random-reward gains on `Qwen2.5-Math` and code-switching are covered by [Shao et al. (2025)](https://arxiv.org/abs/2506.10947); linear weight-update extrapolation ($\alpha$-scaling) is covered by RELEX ([arXiv:2605.21468](https://arxiv.org/abs/2605.21468)) and [arXiv:2601.04537](https://arxiv.org/abs/2601.04537); L18–20 MLP memorization anchors are studied by [Yan et al. (2026)](https://arxiv.org/abs/2601.11061). Our safe novelty is the **mechanistic contrast** between (a) Shao's Python-code hypothesis, (b) Yan's L18–20 memorization anchor, and (c) **natural-language repetition-loop suppression via distributed early-MLP updates**, tested causally and across `Qwen2.5-Math-1.5B`, `Llama-3.2-3B`, and `Gemma-4-E2B`.
   - **MLP vs. Attention parameter grafting (`Phase D`):** Grafting only the GRPO MLP delta onto `Base` recovers almost the full `pass@1` gain (`0.549`, loop rate `3.0%`), whereas grafting only Attention lags by `-5.6` points (`0.493`, loop rate `10.0%`).

3. **First Phase E results already completed on `aice014` (2026-11-18, 16:06–16:20 IST):**
   - **Full 2,400-sample `Qwen2.5-Math-1.5B` `Base` vs. `Edge-gold` audit (`150 problems × N=16`, `phase_e_eval_qwen_*_math500.jsonl`):**
     - **`Base`:** `pass@1 = 0.4163`, `pass@16 = 0.8067`, `lenient_pass@1 = 0.4188` (`+0.25%` over strict `\boxed{}`), `loop_rate = 0.2004`, `code_rate = 0.5250`, `boxed_rate = 0.7333`.
     - **`Edge-gold` (`grpo_edge_v2`):** `pass@1 = 0.5625` (`+14.6` pts), `pass@16 = 0.8267`, `lenient_pass@1 = 0.5658`, `loop_rate = 0.0104`, `code_rate = 0.7600`, `boxed_rate = 0.9283`.
     - **Deconfounding code vs. natural-language loops across all 2,400 completions (contradicting a pure code-switching explanation):**
       - On **`Base`**, code trajectories (`n = 1,260`) get `code_acc = 0.5056` (`loop = 0.24%`), while natural-language trajectories (`n = 1,140`) get `nl_acc = 0.3175` **only because `41.93%` loop**; conditioned on non-looping NL (`n = 662`), `nl_noloop_acc = 0.5227` (> `code_acc`).
       - On **`Edge-gold`**, `code_acc` rises modestly (`0.5056 -> 0.5367`), whereas **`nl_acc` more than doubles (`0.3175 -> 0.6441`, `nl_noloop_acc = 0.6583`)** as `nl_loop_rate` collapses by $12\times$ (`41.93% -> 3.47%`)—so after GRPO, natural-language trajectories beat Python-code trajectories by **`+10.7` percentage points** (`0.6441` vs. `0.5367`).
   - **First-order MLP neuron tomography (`phase_e_qwen_neurons_existing.json`, 28 layers × 8,960 neurons = 250,880 neurons):**
     - `Edge-gold` vs. `Edge-random` top-256 neurons share only **6 / 256** indices (`2.3%` overlap).
     - `Edge-gold` concentrates **233 / 256 (`91.0%`)** of its highest-impact MLP neurons in **Layers 0–2** (`L0: 21`, `L1: 191`, `L2: 21`), with only **1 / 256** in Yan et al.'s L18–20 band (verified under both first-order Taylor weight-change scores and scale-free relative per-neuron drift, where `L1` peaks at `9.52` vs. `L19` at `6.36`).
   - **Currently running / queued (`aice014`, 40 GB A100, ~20.5h remaining on 30h job `1154310.pbshpc`):**
     - `phase_e_followup.sh` (`qwen200` `boxed_only` + `boxed_nocode` at `steps=200`, `len=1024`, followed by `gemma_it` `boxed_only` / `boxed_guarded` / `gt` at `steps=100`, `len=768`), then `phase_e_gemma_finish.sh` (eval of already-trained `ckpts/gemma_boxed_only` + `gemma_boxed_guarded` / `gt`).

4. **Phase E causal interventions, Qwen 100-step diagnosis, and cross-family baselines (`2026-11-18`, `N=16` on 150 `MATH-500`):**
   - **Qwen causal MLP interventions (`phase_e_eval_qwen_*_math500.summary.json`):**
     - `qwen_knockout_yan_l18_20` (resetting all `26,880` MLP neurons in L18–20): `pass@1 = 0.5558` (`-0.7` pts vs. `Edge-gold` `0.5625`), ruling out Yan et al.'s L18–20 band as the driver here.
     - `qwen_knockout_top1024` (`0.5604`) vs. `qwen_knockout_rand1024` (`0.5583`), and `qwen_transplant_top1024` (`0.4363`, `+2.0` pts over `Base`): knocking out the top-1,024 early-MLP neurons has no effect beyond a random 1,024-neuron knockout, showing loop-closure behavior is **redundant / distributed across MLP blocks** (consistent with Phase D `Interface` `0.537` vs. `Core` `0.533`), while the Layer-1 score spike is an architectural gain property (also observed on `Llama-3.2-3B`).
   - **Why Phase E's first `qwen_boxed_only` (`0.4163`) and `qwen_boxed_nocode` (`0.4129`) stayed flat (diagnostic finding):** Comparing `train_stats_grpo_edge_boxed_v2.json` against `phase_e.log` revealed that Phase D `Boxed-only` (`0.555`) crossed its KL/closure transition between steps `105–200` (`len=1024`, `clipped_ratio 40% -> 2.5%`), whereas Phase E cut Qwen to `steps=100` (`0.45` epoch, LR decaying to `1e-8`) and `len=768` (`52.5%` clipped), moving weights $10\times$ less (`total_score_mass = 27.4` vs. `267.8`). `qwen200` (`steps=200`, `len=1024`) is running now to settle `boxed_nocode`.
   - **Cross-family controls (`Llama-3.2-3B` completed; `Gemma-4-E2B` base & `-it` evaluated):**
     - `Llama-3.2-3B` base (`0.0221`, `pass@16 = 0.2333`, `nl_noloop_acc = 0.0256`) stays flat across `boxed_only` (`0.0221`), `boxed_guarded` (`0.0275`), and `gt` (`0.0225`, `80–100%` zero-std groups, `score_mass = 16.6`), while `Llama-3.2-3B-Instruct` hits `0.3075` (`pass@16 = 0.7667`) with only `1.58%` Python code. Format rewards require pre-existing non-looping NL competence to unlock.
     - `Gemma-4-E2B` base (`0.0308`, `pass@16 = 0.2667`, `loop = 19.8%`) also lacks base competence, whereas `Gemma-4-E2B-it` rarely loops (`0.04%`) or uses code (`0%`), boxes only `17.1%` of responses, and hits `81.7%` accuracy when boxed—leaving a `+7.8` pt strict-vs-lenient gap (`0.1396` vs. `0.2179`) targeted by the queued `gemma_it` GRPO arms.

---

## Submitted Course Abstract

> For this project, we establish an empirical and mechanistic testbed on lightweight reasoning models (`Qwen2.5-Math-1.5B`) to investigate whether reinforcement learning with verifiable rewards unlocks new reasoning capacity or re-weights base-model priors ([Yue et al., NeurIPS 2025](https://arxiv.org/abs/2504.13837)). Over the initial phase, we reproduce high-$k$ ($\text{pass}@k$) baseline behavior, implement an edge-of-competence curriculum RL intervention, and isolate candidate frontier problems that standard base sampling misses at $N=64$. We also run a single-layer Sparse Crosscoder ([Lindsey et al., 2024](https://transformer-circuits.pub/2024/crosscoders/index.html)) to inspect feature sharing between models.

---

## Experimental Results

### 1. First-Round Runs on the 150-Problem `MATH-500` Subset ($N=64$, Oct 20–21)

Unbiased $\text{pass}@k$ estimator:
$$\text{pass}@k = 1 - \frac{\binom{N - c}{k}}{\binom{N}{k}}$$
All evaluations use temperature $0.7$, top-$p$ $0.95$, a 3,072-token generation limit, and the `qwen-boxed` prompt on the same 150 level-stratified `MATH-500` problems.

| $k$ | Base (`Qwen2.5-Math-1.5B`) | Instruct (`Qwen2.5-Math-1.5B-Instruct`) | Edge v1 (200 steps, $1 \le c \le 3/8$) | Uniform v1 (200 steps, seed 1) | Pass@k=4 Edge |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 0.406 | 0.718 | 0.569 | 0.575 | stopped at 10/150 |
| **2** | 0.566 | 0.761 | 0.673 | 0.677 | — |
| **4** | 0.689 | 0.794 | 0.742 | 0.744 | — |
| **8** | 0.762 | 0.823 | 0.791 | 0.790 | — |
| **16** | 0.809 | 0.846 | 0.832 | 0.827 | — |
| **64** | 0.880 (18 unsolved) | 0.880 (18 unsolved) | 0.900 (15 unsolved) | 0.873 (19 unsolved) | checkpoint lost |

---

### 2. Audit of the $N=64$ Runs: Chain Validity, Looping Generations, and Template Siblings (Oct 21)

1. **Manual Read of the 8 One-Hit Chains at $N=64$ (`project/results/gained_chains/`):** None is a grader false positive; 5 have sound derivations and 3 reach the right box via a flawed intermediate step.
2. **Reflection Marker Counts After Removing Degenerate Loops:** All 1,772 case-sensitive `"Wait"` tokens in `Base` came from 3 completions stuck in 20-gram repetition loops. Removing completions where any 20-token span repeats $>5$ times drops `2,176 / 9,600` (`22.7%`) `Base` completions vs. `36` `Instruct`, `216` `Edge v1`, and `183` `Uniform v1`; case-sensitive `"Wait"` is `0` across all four models afterward.
3. **Train–Test Template Siblings:** Filtering 8-gram Jaccard $\ge 0.2$ against `MATH-500` removed 9 near-template items and produced sibling-free `edge_train_v2.jsonl` (221 problems) and `uniform_train_v2.jsonl` (220 problems).

---

### 3. Boundary Resampling at $N=1,024$ (34 Problems, Oct 25)

On all 34 boundary problems ($c \le 2/64$ in at least one arm, `results/boundary_ids.json`) sampled at $N=1,024$:
- **Base:** solves **20 / 34**; **Edge v2:** solves **18 / 34** (exact two-sided McNemar $p = 0.625$); **Instruct:** solves **17 / 34**; 13 problems remain at `0/1024` for all three models.

---

### 4. Controlled Sibling-Free Retrains, Weight Drift, and Contamination Probe (Nov 3)

200-step GRPO runs on sibling-free sets (`scripts/phase_bc_nov3.py`):
- **`Edge v2`** (`0.567` pass@1 / `0.880` pass@64), **`Uniform v2`** (`0.560` / `0.867`), **`Uniform-filtered` $1\le c\le 7/8$** (`0.573` / `0.873`), and **`Edge-random` `Bernoulli(0.5)`** (`0.464` / `0.873`) vs. **`Base`** (`0.406` / `0.880`).
- **Relative Frobenius Weight Drift (`results/weight_drift.json`):** $\|\Delta\theta\|_F / \|\theta_{\text{base}}\|_F = 6.2\times 10^{-5}$ to $8.4\times 10^{-5}$, with MLP blocks shifting $\sim 3\times$ more than Attention (`1.13e-4` vs. `3.49e-5` on `Edge v2`).
- **Partial-Prompt Contamination Probe (`results/contamination_summary.json`):** Greedy completion from 40% / 60% / 80% problem prefixes yields `0.0%` exact tail match and `4.6%` / `8.6%` / `13.8%` boxed answer accuracy (`0/7` on the v1 gained problems).

---

### 5. Phase D: Spurious Rewards, Hygiene Null, Weight Extrapolation, and Submodule Grafting (Nov 11)

Evaluated at $N=64$ across the 150-problem `MATH-500` subset (`project/results/phase_d_eval_summaries.json`, `scripts/phase_d_workshop.py`):

| Arm (`Qwen2.5-Math-1.5B`) | pass@1 | pass@16 | pass@64 | Loop Rate | Non-Loop Acc | Boxed Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base` (Oct audit / Nov 18 $N=16$) | 0.406 / 0.416 | 0.809 / 0.807 | 0.880 / — | 22.7% / 20.0% | — / 0.511 | — / 73.3% |
| `Edge-random` (`Bernoulli(0.5)`) | 0.463 | 0.824 | 0.880 | 14.7% | 0.533 | 81.3% |
| `Boxed-only` (non-empty `\boxed{}`) | 0.555 | 0.828 | 0.887 | 2.0% | 0.564 | 95.3% |
| `Hygiene` (`\boxed{}` $\land \neg\text{loop}$) | 0.555 | 0.834 | 0.887 | 2.2% | 0.565 | 95.0% |
| `Edge v2` (gold verifier) | 0.568 | 0.834 | 0.880 | 2.0% | 0.577 | 95.4% |
| `Uniform-filtered` ($1 \le c \le 7/8$, gold) | 0.576 | 0.827 | 0.873 | 1.7% | 0.584 | 95.9% |
| `Edge` $\alpha$-extrapolation ($\alpha = 0.5 / 1.5 / 2.0 / 3.0$) | 0.536 / 0.580 / 0.587 / **0.592** | 0.820–0.824 | 0.860–0.880 | 4.8% $\to$ 1.4% | 0.558 $\to$ 0.600 | 91.7% $\to$ 96.8% |
| `Graft — MLP only` ($\theta_{\text{base}} + \Delta\theta_{\text{MLP}}$) | **0.549** | 0.822 | 0.880 | **3.0%** | 0.563 | 93.9% |
| `Graft — Attention only` ($\theta_{\text{base}} + \Delta\theta_{\text{Attn}}$) | 0.493 | 0.825 | 0.887 | 10.0% | 0.540 | 86.2% |
| `Graft — Interface (embed/lm_head + L0–4)` / `Core (L5–27)` | 0.537 / 0.533 | 0.825 / 0.826 | 0.867 / 0.880 | 4.4% / 5.1% | 0.557 / 0.556 | 91.8% / 92.0% |

**Key takeaways from Phase D:**
- `Hygiene` $-$ `Boxed-only` is an exact null (`0.5549` vs. `0.5551`), because rewarding `\boxed{}` closure already suppresses 20-gram repetition loops from `~20–23%` down to `2.0%`.
- `Graft-MLP` beats `Graft-Attention` by **`+5.6` points at pass@1** and cuts loop rate from `10.0%` to `3.0%`, localizing loop-closure behavior to MLP weights rather than attention routing.

---

### 6. Phase E Methodology & Code Audit (`scripts/phase_e_crossfamily_neurons.py`, Nov 18)

To turn Phase D into a defensible research contribution that avoids overlapping published `Qwen` spurious-reward claims, Phase E executes a three-part causal and cross-family study on Padum (`aice014`):

1. **Hypothesis under test (Code Switching vs. NL Loop Closure vs. L18–20 Memorization):**
   - *Shao et al. (2025)* argue `Qwen2.5-Math` format-reward gains come from switching into Python code. Our 2,400-sample `Base` audit shows non-looping natural language (`0.5227`) already outperforms code (`0.5056`); `Base` NL looks weak (`0.3175`) because `41.9%` of NL rollouts fail to close and spiral into repetition loops.
   - **Direct test (`qwen_boxed_nocode`):** Train GRPO with $R = \mathbb{I}[\text{has\_boxed} \land \neg\text{has\_code}]$. If `pass@1` still rises substantially while `code_rate` drops toward `0%` and `nl_loop_rate` collapses, Python code is *not* required for the spurious `Qwen` gain—loop termination is sufficient.

2. **Causal MLP Neuron Tomography & Interventions:**
   - Every MLP neuron $(l, j)$ across all decoder layers (`model.layers` for Qwen/Llama; `model.language_model.layers` for multimodal `Gemma4ForConditionalGeneration`) is scored by its first-order gated-MLP weight movement:
     $$S_{l,j} = \|\Delta \mathbf{W}_{\text{down}}^{(l)}[:, j]\|_2 \left(\|\mathbf{W}_{\text{gate}}^{(l)}[j, :]\|_2 + \|\mathbf{W}_{\text{up}}^{(l)}[j, :]\|_2\right) + \|\mathbf{W}_{\text{down}}^{(l)}[:, j]\|_2 \left(\|\Delta \mathbf{W}_{\text{gate}}^{(l)}[j, :]\|_2 + \|\Delta \mathbf{W}_{\text{up}}^{(l)}[j, :]\|_2\right)$$
   - **Causal interventions ($K = 1,024$ out of $250,880$ neurons, `0.41%` of MLP width):**
     - `qwen_transplant_top1024`: copy only top-1,024 RL neurons (`gate_proj`, `up_proj`, `down_proj` rows/cols) into `Base`.
     - `qwen_knockout_top1024` vs. `qwen_knockout_rand1024` (sampled without replacement): revert top-1,024 vs. random-1,024 neurons in `Edge v2` back to `Base`.
     - `qwen_knockout_yan_l18_20`: revert *all* MLP weights in Layers 18–20 (`26,880` neurons, $26\times$ larger edit) to test whether [Yan et al. (2026)](https://arxiv.org/abs/2601.11061)'s memorization band or our early `L0–2` band carries the gain.

3. **Cross-Family Generalization & Prevention (`Llama-3.2-3B` and `Gemma-4-E2B`):**
   - **Code & methodology audit fixes applied (Nov 18, synced before `llama`/`gemma` stages execute):**
     1. *Family-specific non-trivial prompt curation (`curate_family_prompts`):* Rather than reusing Qwen's `edge_train_v2` blindly (where a weaker/stronger family could hit `0/8` zero-variance groups), each non-Qwen family scores `math_train_pool.jsonl` at $N=8$ and curates up to 221 sibling-free prompts with $1 \le c \le 7/8$.
     2. *Prompting & chat templates:* Non-Qwen base models use plain `Problem: ... Solution:` prompts (avoiding `<|im_start|>` literal token artifacts), while `Instruct` reference baselines (`Llama-3.2-3B-Instruct`, `gemma-4-E2B-it`) use `tokenizer.apply_chat_template(..., add_generation_prompt=True)`.
     3. *`Gemma4RMSNorm` logit-lens verification:* Inspected `Gemma4RMSNorm.forward` directly on `gemma-4-E2B`; unlike `Gemma2`/`Gemma3` (`1 + weight`), `Gemma4` multiplies directly by `self.weight` (`mean = 14.17`). Fixed `logit_lens` so `1 + norm` is only applied to `gemma`/`gemma2`/`gemma3` and exact `norm` is used for `gemma4`.
     4. *VRAM-safe training on 40 GB A100:* `TRL 1.18.1` warned that `vLLM 0.34.0` exceeds its tested `0.23–0.33.x` range, and colocated sleep-mode (`cumem_allocator.cpp:249`) triggered a 40 GB OOM during `qwen` step 0. All three families therefore train with `use_vllm=False`, `adamw_bnb_8bit`, gradient checkpointing (`batch/accum = 4/2` for Qwen, `2/4` for Llama, `1/8` for Gemma with frozen `vision_tower` & `audio_tower`), while all evaluations use standalone `vLLM` processes (`gpu_memory_utilization=0.85`, `max_model_len=4096`, `limit_mm_per_prompt={"image":0,"audio":0}` for Gemma 4).
   - **Prevention arm (`boxed_guarded`):** Tests whether non-Qwen format-reward collapse (premature `\boxed{}` gaming without derivation) is prevented without gold labels via $R = \mathbb{I}[\text{has\_boxed} \land \neg\text{loop} \land \text{words} \ge 40 \land \text{pos}(\text{\\boxed}) \ge 0.45\,|y|]$.

---

## Literature Reference Table

| Paper | Main Result | Relation to This Project |
| :--- | :--- | :--- |
| **Yue et al.** (NeurIPS 2025, [arXiv:2504.13837](https://arxiv.org/abs/2504.13837)) | Base models match or surpass RLVR at large $k$. | Baseline `pass@k` ceiling protocol. |
| **DeepSeek-AI** (2025, [arXiv:2501.12948](https://arxiv.org/abs/2501.12948)) | Outcome-only GRPO for reasoning models. | Training algorithm across all arms. |
| **Yu et al. — DAPO** (NeurIPS 2025, [arXiv:2503.14476](https://arxiv.org/abs/2503.14476)) | Drops `0%` and `100%` group prompts (zero advantage). | Matches `Uniform-filtered` ($1 \le c \le 7/8$) and our per-family curation. |
| **Shao et al.** (2025, [arXiv:2506.10947](https://arxiv.org/abs/2506.10947)) | Spurious/format/random rewards boost `Qwen2.5-Math` via Python code reasoning; flat/harmful on `Llama3`/`OLMo2`. | Primary foil for `qwen_boxed_nocode`, our 2,400-sample NL-loop confound audit, and `Gemma-4-E2B` + `Llama-3.2-3B` tests. |
| **Yan et al.** (2026, [arXiv:2601.11061](https://arxiv.org/abs/2601.11061)) | Identifies MLP neurons in Layers 18–20 as anchors for spurious-reward / memorization shortcuts. | Directly tested against our `L0–2` neuron concentration via `qwen_knockout_yan_l18_20` vs. `qwen_knockout_top1024`. |
| **RELEX** (2026, [arXiv:2605.21468](https://arxiv.org/abs/2605.21468)) & ** Weight Extrap.** ([arXiv:2601.04537](https://arxiv.org/abs/2601.04537)) | Linear / low-rank extrapolation of RLVR weight updates improves `pass@1` on `Qwen2.5-Math-1.5B`. | Prior art for our Phase D $\alpha$-scaling (`0.5`–`3.0`); treated as control, not claimed as novel. |
| **Same Answer, New Box** (2026, [arXiv:2610.20639](https://arxiv.org/abs/2610.20639)) | Answer-extractor / formatting alignment drives most apparent OOD RLVR gains on MCQ. | Motivated our dual strict `\boxed{}` vs. `lenient_pass@1` scoring (`+0.25%` delta on `Qwen` Base). |
| **GRPO-LEAD** (2025, [arXiv:2504.09696](https://arxiv.org/abs/2504.09696)) | Explicit length/repetition penalties in GRPO. | Context for our `Hygiene` vs. `Boxed-only` statistical null. |
| **Wu et al.** (2025, [arXiv:2507.10532](https://arxiv.org/abs/2507.10532)) & **Huang et al.** (ICML 2025, [arXiv:2502.06453](https://arxiv.org/abs/2502.06453)) | Prefix contamination probes and `MATH-Perturb` (`Simple` / `Hard`). | Contamination and OOD robustness checks. |
| **Lindsey et al.** (2024, [Transformer Circuits](https://transformer-circuits.pub/2024/crosscoders/index.html)) & **Minder et al.** ([arXiv:2504.02922](https://arxiv.org/abs/2504.02922)) | Joint Sparse Crosscoders and relative-norm caveats. | Used in Layer-14 Crosscoder v2 (`Base` vs. `Instruct`). |
| **Sinii et al.** (2025, [arXiv:2509.06608](https://arxiv.org/abs/2509.06608)) | RL-trained residual steering vectors operate through MLPs/unembedding while leaving attention mostly intact. | Direct comparison point for our zero-training `v_close` / `v_close_orth_code` steering and `Mech-2`/`Mech-3` head audit. |
| **Circular Reasoning** (2026, [arXiv:2601.05693](https://arxiv.org/abs/2601.05693)) & **One Neuron Loops** (2026, [arXiv:2606.13705](https://arxiv.org/abs/2606.13705)) | Self-reinforcing reasoning loops and sparse Gemma-4 enumeration loop editing (not RLVR spurious rewards). | Contextualizes our RLVR loop-closure circuit (`Mech-1`–`Mech-5`) and explains why distributed MLP edits beat static 1-neuron edits on math GRPO. |
| **BF16 Weight Sticking in RL** (2026, [arXiv:2611.13545](https://arxiv.org/abs/2611.13545)) | BF16 mantissa rounding stalls low-LR RL post-training updates. | Independently validates our Nov 19 bit-level `bf16` underflow discovery (`98–99.5%` unchanged weights at `lr=1e-6`). |

---

## Repository & HPC File Map

- **Local Workspace (`/Users/abhiramdharme/COL/COL864/`):**
  - `project/KT.md`: knowledge transfer. Read this before the insight sections below.
  - `project/col864_eval/`: `MATH-500` loader, `qwen-boxed` prompts, `vLLM` runner, SymPy grader (`extract_boxed`, `_normalize`, `grade_completion`).
  - `project/scripts/phase_d_workshop.py`: Phase D reward ladder (`boxed_only`, `hygiene`), $\alpha$-extrapolation, and MLP/Attention/Layer-band grafts.
  - `project/scripts/phase_e_crossfamily_neurons.py`, `phase_e_launch.sh`, `phase_e_resume.sh`, `phase_e_followup.sh`, and `phase_e_gemma_finish.sh`: Phase E neuron tomography, logit-lens, causal transplants/knockouts, `boxed_nocode`, `boxed_guarded`, `qwen200`, `gemma_it`, and `Llama-3.2-3B` / `Gemma-4-E2B` pipelines.
  - `project/results/`: Phase A–D JSONL evaluations and summaries (`phase_d_eval_summaries.json`, `weight_drift.json`, `contamination_summary.json`, `crosscoder_summary.json`).
- **Padum HPC Scratch (`/scratch/cse/dual/cs5221139/`):**
  - `envs/col864/`: Python 3.12 + CUDA 13 + `vLLM 0.34.0` + `TRL 1.18.1` environment.
  - `hf_cache/`: Offline snapshots for `Qwen2.5-Math-1.5B` (`-Instruct`), `unsloth/Llama-3.2-3B` (`-Instruct`), and `google/gemma-4-E2B` (`-it`).
  - `col864_project/`: Unpacked `grpo_edge_v2`, `grpo_uniform_filtered_v2`, `grpo_edge_random_v2`, live `ckpts/`, and `results/phase_e*`.

---

## Chronological Log

### 2026-11-23 09:35 IST — Gemma-it and Llama-Instruct LoRA finished; grafts saved; Gemma mech crashed

- `gemma-4-E2B-it` LoRA: base strict `0.140` / lenient `0.415`; format reward `0.627` / `0.644`; graded reward `0.577` / `0.625`. Code stayed `0%`.
- `Llama-3.2-3B-Instruct` LoRA: base `0.311` (pass@16 `0.780`); format reward `0.428` (pass@16 `0.780`); graded reward `0.462` (pass@16 `0.793`).
- Grafts: Qwen code-neutral MLP `0.532` vs attention `0.490` (full model `0.553`). Gemma-it format-reward MLP `0.532` vs attention `0.316` (full model `0.627`).
- Gemma-it neuron pass failed (`6144` vs `12288` in `mech4_neuron_attribution`). No Gemma mech JSON.
- Still running: `llama_base_lora` format reward, step 78/120, inside `1158833`. Held behind it: `1159216`, `1159223`.
- These Gemma and Llama rows are instruction-tuned LoRA. The Qwen reward table is the base model, full fine-tune. `Qwen2.5-Math-1.5B-Instruct` was not trained. Knowledge transfer is in `project/KT.md`.

### 2026-11-22 (Evening) — Phase F Causal Deconfounding, Oaxaca-Blinder Decomposition, and MechInterp Recovery
- Completed and audited 4 new valid fp32 Qwen arms (`boxed_codeneutral`: `0.5525`, `code_only`: `0.5508`, `base_nl`: `0.4158`, `nl_boxed_only`: `0.5779` beating true-verifier `Edge-gold` `0.5625` at `KL=0.00193`) across all 150 `MATH-500` × $N=16$ problems.
- Oaxaca-Blinder / Shapley decomposition confirmed **Within-NL loop rescue accounts for 87.4%** of `boxed_codeneutral` (`+11.90` of `+13.62` pts), **79.8%** of `Edge-gold`, and **78.6%** of `boxed_only`, while `code_only` acts as an escape-to-code bypass that hurts `pass@16` (`0.807 -> 0.793`) and still underperforms clean NL within the same problem (`-6.8` pts).
- Extracted first live causal patching signals on `Edge-gold` (`Mech-1`: **86.1%** exit-token promotion vs. **13.9%** repeat suppression; `Mech-2` denoising: all-MLP `88.5%` peaking in `L12–17` at `68.8%`, Attention peaking in `L21–27` at `71.6%` — overturning static `L0–2` weight-diff localization).
- Fixed two bugs in `phase_f_mechinterp.py` (RMSNorm pre-hook return replacement + exact ` ``` ` fence Code-Trigger probe), synced to Padum for live `noloop_eos` + `gemma-it` passes, and queued chained recovery job `1159216.pbshpc` (`depend=afterany:1158833.pbshpc`) to rerun `qwen-core` + `boxed_codeneutral` / `code_only` Mech-1–5.
- Wrote the consolidated **Presentation-Ready Core Insights** and **12-Slide Deck Blueprint** into `PROJECT_TRACKER.md`.

### 2026-11-22 (Morning) — Within-Problem Deconfounding Audit & Phase F Launch (`1158833.pbshpc`)
- Completed within-problem paired analysis and failure-mode decomposition across `Base`, `qwen200f_boxed_only` (`0.5454`), `qwen200f_boxed_nocode` (`0.4167`), and `Edge-gold` (`0.5625`): verified no Simpson's paradox (`d_code = -0.006` vs. `d_nl = +0.246` on identical problems; `nl_noloop_boxed = 0.647` > `code_boxed = 0.531` on `Base`; `r(dP1, base_loop) = +0.444` vs. `r(dP1, base_code) = -0.386`).
- Audited unbiased sample-0 extraction gaps across families: `Gemma-4-E2B-it` has `+36.0` pts masked in unboxed correct answers (`0.133` strict vs. `0.493` `len2`, `0%` code, `0%` loops), contrasting with Qwen's `+1.3%` extraction gap (true loop rescue) and `Llama-3.2-3B-Instruct`'s `+6.7%` gap (`1%` loops, `72%` boxed, `pass@16 = 0.767`).
- Installed `peft-0.22.0` into `/scratch/cse/dual/cs5221139/envs/col864`, built and verified `scripts/phase_f_research.py`, `phase_f_runner.sh`, and `phase_f.pbs` (with `float32` trainable-parameter assertion), and submitted 30h A100 job `1158833.pbshpc` (`1:ncpus=4:mem=40GB:ngpus=1:centos=icelake`).

### 2026-11-19 — bf16 Master-Weight Bug Invalidates Phase E Training; fp32 Qwen Reruns
- `qwen200_boxed_only` (200 steps, `len=1024`) finished at `pass@1 = 0.4258` vs. Phase D `Boxed-only` `0.555`; `qwen200_boxed_nocode` `0.4133` (train reward `0.125`, `code_rate = 0.513`). KL stayed `~2e-4` (Phase D `~3e-3–8e-3`) and clipping never fell.
- Gemma-it and Gemma base `boxed_guarded` / `gt` never started (`GRPOTrainer` rejects `nn.DataParallel` with two visible GPUs and a preloaded model); `gemma_boxed_only` eval completed (`0.0383`, boxed `0.458`). Restarted with `CUDA_VISIBLE_DEVICES=0`, then stopped at step 29 after the audit below.
- Recipe audit vs. Phase D: prompt template, training set (`edge_train_v2`), LR, β, temperature, and generations all match. Bit-level weight comparison found Phase E's bf16 master weights left 98–99.5% of decoder weights unchanged (Phase D fp32: 0.01%). Added `master_dtype` and the `qwen200f` family; launched `phase_e_fp32.sh`.

### 2026-11-18 — Padum A100 Migration, `Gemma-4-E2B` + `Llama-3.2-3B` Setup, Code Audit, and Phase E Live Results
- Provisioned `/scratch/cse/dual/cs5221139/envs/col864`, unpacked step-200 Qwen checkpoints, cached `google/gemma-4-E2B` (`-it`) and `unsloth/Llama-3.2-3B` (`-Instruct`), and verified `Gemma4ForConditionalGeneration` forward + `vLLM` boxed generation on `aice014` (`A100-PCIE-40GB`, 30h interactive job `1154310.pbshpc` in `login05` `tmux` `gpu`).
- Completed `neurons-existing` (`phase_e_qwen_neurons_existing.json`: `6/256` top-neuron overlap between gold and random GRPO; `91%` of `Edge-gold` top-256 MLP neurons in `L0–2`) and `qwen_base` / `qwen_edge_gold` 2,400-sample `MATH-500` audit (`Base` `pass@1 = 0.4163`, `code_acc = 0.5056` vs. `nl_noloop_acc = 0.5227`, `nl_loop_rate = 41.93%`; `Edge-gold` `pass@1 = 0.5625`, `nl_acc = 0.6441`, `nl_loop_rate = 3.47%`).
- Audited `phase_e_crossfamily_neurons.py` and synced fixes for `Gemma4RMSNorm` scaling, `embed_tokens_per_layer` freezing + `paged_adamw_8bit` (Gemma 1-step peak `16.19 GiB`; Llama 1-step peak `20.26 GiB`), per-family $1 \le c \le 7/8$ prompt curation, chat-templated `Instruct` baselines, `nl_noloop_acc` summary logging, and without-replacement random neuron knockouts.
- Completed all Qwen causal interventions (`transplant_top1024 = 0.4363`, `knockout_top1024 = 0.5604`, `knockout_rand1024 = 0.5583`, `knockout_yan_l18_20 = 0.5558`) and the full `Llama-3.2-3B` pipeline (`base = 0.0221`, `instruct = 0.3075`, `boxed_only = 0.0221`, `boxed_guarded = 0.0275`, `gt = 0.0225`; `97–100%` of top-256 scores in L0–2 despite zero accuracy gain).
- Completed `Gemma-4-E2B` base (`0.0308`) and `-it` (`0.1396` strict / `0.2179` lenient, `boxed = 17.1%`) evals, plus 60-step `gemma_boxed_only` training (`reward 0.30 -> 0.60`); caught missing `processor_config.json` on saved Gemma-4 checkpoints when `vLLM` evaluated `ckpts/gemma_boxed_only`.
- Diagnosed under-training in Phase E's 100-step Qwen runs (`score_mass = 27.4` vs. `267.8`, `52.5%` clipped at `len=768`); patched `processor_config.json` copying and queued `phase_e_followup.sh` (`qwen200` `steps=200, len=1024` + `gemma_it` `steps=100, len=768`) followed by `phase_e_gemma_finish.sh` on `aice014`.

### 2026-11-11 — Phase D Spurious-Reward Ladder, $\alpha$-Scaling, and MLP/Attention Grafts
- Completed $N=64$ evaluations across 14 Phase D arms (`phase_d_eval_summaries.json`): `Boxed-only` (`0.555`), `Hygiene` (`0.555`), $\alpha \in \{0.5, 1.5, 2.0, 3.0\}$ (`pass@1` up to `0.592`, `pass@64` flat at `0.873–0.880`), and submodule grafts (`MLP` `0.549` vs. `Attention` `0.493`). Session terminated on CPU-RAM OOM during full-vocab KL logit caching (identified and replaced by weight/neuron interventions in Phase E).

### 2026-11-04 — Status After the Nov 3 A100 Session Ended
- Finished all four 200-step sibling-free training runs (`Edge v2`, `Uniform v2`, `Uniform-filtered`, `Edge-random`), relative weight-drift table, 500-problem prefix contamination probe, and 150-problem $N=64$ evaluations.

### 2026-10-25 — $N=1,024$ Boundary Resampling (`Base` 20/34 vs. `Edge v2` 18/34, $p = 0.625$)
- Confirmed no expansion of the solvable set on the 34 boundary problems at 1,024 draws per problem.

### 2026-10-20 to 2026-10-21 — Baseline $N=64$ Runs, Leakage/Loop Audit, and Layer-14 Crosscoder v2
- Evaluated `Base`, `Instruct`, `Edge v1`, and `Uniform v1`; removed 9 8-gram template siblings; identified 20-gram repetition loops; and trained joint-norm Layer-14 Sparse Crosscoder v2 (`99.1%` shared decoder norms).
