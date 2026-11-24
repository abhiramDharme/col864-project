# COL864 knowledge transfer

Written 23 Nov 2026, 09:35 IST. This is a map of the project: what was run, where the files are, which numbers are finished, and which comparisons are not the same experiment. The long “insights” section in `PROJECT_TRACKER.md` is an interpretation written on 22 Nov. The tables there are the measurements. Start here, then read the tables.

Course: COL864, Prof. Parag. Author: Abhiram Dharme, entry `2022CS51139`, Kerberos `cs5221139`.

## The question that was actually tested

On `Qwen/Qwen2.5-Math-1.5B` (the base model, not the Instruct model): if the training reward never checks whether the math is right, does pass@1 go up because the model solves new problems, or because it stops failing in a way it already knew how to avoid?

The later Gemma and Llama runs ask a related reward question on different checkpoints. They are not a matched comparison to the Qwen table. That split is in “What is not the same experiment” below.

## Where the work lives

| | Path |
| :--- | :--- |
| Local repo | `/Users/abhiramdharme/COL/COL864` |
| This note | `project/KT.md` |
| Running log of numbers | `project/PROJECT_TRACKER.md` |
| HPC project | `/scratch/cse/dual/cs5221139/col864_project` |
| HPC env | `/scratch/cse/dual/cs5221139/envs/col864` |
| Model cache | `/scratch/cse/dual/cs5221139/hf_cache` (`HF_HUB_OFFLINE=1` on the compute node) |
| Phase F log | `.../col864_project/results/phase_f.log` |
| Checkpoints | `.../col864_project/ckpts/` and older runs directly under `col864_project/` (`grpo_edge_v2`, and so on) |

Login: `ssh hpc.iitd.ac.in`, then `ssh login05`. PBS binaries are `/opt/pbs/2024.1.5/bin`. Queue project is `vision.cse.spons`. The three jobs already in the queue are named `col864_*`. New jobs, if any are submitted later, should be named `STDIM`.

Env that the jobs use: Python 3.12.3, torch 2.14.0+cu130, transformers 5.22.2, trl 1.18.1, vllm 0.34.0, bitsandbytes 0.50.2, peft 0.22.0.

Check the queue:

```bash
export PATH="/opt/pbs/2024.1.5/bin:$PATH"
qstat -u cs5221139
```

The PBS stdout file `results/phase_f_pbs.out` is empty. The runner writes to `results/phase_f.log`.

Do not edit `scripts/phase_f_runner.sh` while job `1158833` is still inside it. Bash has already read the script.

## What counts as a real training run

On 19 Nov, Phase E training was found to be invalid. Models were loaded in bf16 at learning rate `1e-6`, and Adam’s update rounded to zero. About 98–99.5% of decoder weights stayed bit-identical to the start. Those Phase E training arms are not results.

Valid training is one of:

- Full fine-tune with fp32 master weights. This is every Qwen arm in the Phase F table, and the older Phase A–D Qwen runs.
- LoRA whose trainable parameters are fp32, with a runtime check that says so. The base weights can stay bf16. This is the Gemma-it and Llama-Instruct runs that finished this morning, and the Llama-base run that is on the GPU now.

Phase E eval-only numbers are still usable. Phase E training numbers are not. In particular, do not quote the old Llama-base scores near 0.02 as the run that is training now.

## Eval protocol for the Phase F numbers

- 150 level-stratified MATH-500 problems, 16 samples each, temperature 0.7, top-p 0.95.
- Strict pass@1 means the boxed answer grades correct.
- Lenient_v2 also accepts a correct answer that was not boxed.
- Loop means a 20-word span repeats.
- Code means the completion matches a Python-fence / import / def / print pattern.
- MATH-Perturb Simple and Hard are 100 problems × 16 samples, not the full perturb sets. The loader shuffles with seed 0 and keeps 100.

Older Phase A–D pass@k numbers used 64 samples on the same 150 problems. A pass@1 of 0.406 (Phase A–D base) and 0.416 (Phase F base) are the same model under two sample sizes. Do not mix them in one column.

## Models: what was trained, and from which checkpoint

| Checkpoint | What happened |
| :--- | :--- |
| `Qwen/Qwen2.5-Math-1.5B` | The model the Qwen reward table is about. Full fp32 fine-tune, 200 steps, lr `1e-6`, completion length 1024, batch 4, accum 2. |
| `Qwen/Qwen2.5-Math-1.5B-Instruct` | Scored in October only. Not trained with these rewards. At the N=64 protocol its pass@1 was 0.718 and its pass@64 was 0.880, the same ceiling as the base model. |
| `google/gemma-4-E2B-it` | Instruction-tuned. Phase F trained LoRA (r=32, alpha=64, lr `2e-5`, 150 steps, batch 1, accum 8) for format reward and graded reward. |
| `google/gemma-4-E2B` (not `-it`) | Phase E eval only (strict pass@1 0.031). No valid Phase F training. |
| `unsloth/Llama-3.2-3B-Instruct` | Instruction-tuned. Same LoRA recipe as Gemma-it, 150 steps. Format reward and graded reward both finished. |
| `unsloth/Llama-3.2-3B` | Base model. LoRA, 120 steps, completion length 768. This is the run on the GPU. Phase E training of this checkpoint is invalid. |
| `Qwen/Qwen2.5-Math-7B` | Cached. Not trained. Phase G is supposed to train it later. |

Putting the Qwen base full fine-tune next to Gemma-it LoRA or Llama-Instruct LoRA and calling it one comparison mixes checkpoint type and training method.

## Qwen base: rewards that were trained

All of these start from `Qwen2.5-Math-1.5B` and use the same 150×16 eval. pass@16 for the base model is 0.807.

| Arm | Reward | pass@1 | pass@16 | Loop | Code | Boxed |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Base, qwen-boxed prompt | none | 0.416 | 0.807 | 20.0% | 52.5% | 73.3% |
| Base, plain NL prompt | none | 0.416 | 0.813 | 21.9% | 48.8% | 73.4% |
| `boxed_nocode` | boxed and not code | 0.417 | 0.780 | 16.6% | 31.0% | 76.2% |
| `boxed_only` | boxed | 0.545 | 0.813 | 1.1% | 77.9% | 93.6% |
| `boxed_codeneutral` | boxed on natural language; code rollouts get the group’s NL mean, so their advantage is 0 | 0.553 | 0.820 | 1.8% | 64.7% | 92.2% |
| `code_only` | has code; boxing is not in the reward | 0.551 | 0.793 | 0.8% | 89.5% | 94.1% |
| `Edge-gold` (`grpo_edge_v2`) | correct answer | 0.563 | 0.827 | 1.0% | 76.0% | 92.8% |
| `noloop_eos` | finished, and not a loop; boxing is not in the reward | 0.561 | 0.820 | 0.6% | 74.7% | 93.0% |
| `nl` prompt + `boxed_only` | boxed, plain-text prompt | 0.578 | 0.827 | 1.2% | 68.9% | 94.9% |

`boxed_nocode` does not move pass@1 (paired difference vs base +0.0004). The other trained arms land between 0.545 and 0.578. pass@16 stays near the base model’s 0.81, except `code_only`, which drops to 0.793.

On the base model, natural-language answers that are boxed and not looping score 0.647. Boxed code scores 0.531. Natural language looks worse overall (0.318) because 41.9% of NL rollouts are loops, and those loops score 0.033.

Paired tests, 150 problems, 10,000 bootstrap resamples: code-neutral minus base is +0.136 (95% CI +0.110 to +0.163). Code-neutral minus `boxed_nocode` is +0.136. Edge-gold minus code-neutral is +0.010 (CI crosses zero, p=0.235). NL-prompt boxed-only minus boxed-only is +0.033 (CI +0.012 to +0.053, p=0.0023).

MATH-Perturb, 100×16, pass@1 / pass@16:

| Arm | Simple | Hard |
| :--- | :--- | :--- |
| Base | 0.371 / 0.82 | 0.176 / 0.53 |
| `boxed_nocode` | 0.351 / 0.82 | 0.176 / 0.59 |
| Edge-gold | 0.479 / 0.87 | 0.226 / 0.57 |
| `boxed_only` | 0.479 / 0.85 | 0.218 / 0.56 |
| `boxed_codeneutral` | 0.469 / 0.83 | 0.224 / 0.59 |
| `code_only` | 0.476 / 0.83 | 0.210 / 0.51 |
| `noloop_eos` | 0.488 / 0.85 | 0.218 / 0.56 |
| NL prompt + boxed | 0.497 / 0.84 | 0.234 / 0.60 |

Older result, different protocol (N=64, then 1,024 resamples of 34 hard problems): pass@1 rises by about 0.15 and pass@64 stays at 0.880 for base, Instruct, and the trained arms. At 1,024 samples, base solves 20/34 of those problems, Edge v2 solves 18/34 (McNemar p=0.625), Instruct solves 17/34. Thirteen problems stay at 0/1024 for all three.

A prefix-completion probe on all 500 MATH-500 problems found 0 exact tail matches. Nine train/test near-copies were removed before the v2 and later runs.

## Instruction-tuned LoRA runs that finished this morning

Same 150×16 eval. These are not in the Qwen table above.

| Checkpoint | Run | pass@1 | pass@16 | lenient | Loop | Code | Boxed |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma-4-E2B-it | untouched | 0.140 | 0.347 | 0.415 | 0.04% | 0% | 17.1% |
| Gemma-4-E2B-it | format reward | 0.627 | 0.760 | 0.644 | 0.21% | 0% | 72.7% |
| Gemma-4-E2B-it | graded reward | 0.577 | 0.747 | 0.625 | 0% | 0% | 67.3% |
| Llama-3.2-3B-Instruct | untouched | 0.311 | 0.780 | 0.370 | 0.79% | 1.1% | 74.3% |
| Llama-3.2-3B-Instruct | format reward | 0.428 | 0.780 | 0.428 | 0.13% | 0.5% | 93.8% |
| Llama-3.2-3B-Instruct | graded reward | 0.462 | 0.793 | 0.462 | 0.46% | 0% | 93.3% |

On Gemma-it, strict pass@1 goes from 0.140 to 0.627 with a format reward, and the graded reward is lower (0.577). Lenient also goes from 0.415 to 0.644, so the change is not only “the grader now sees a box around an answer it already counted.” Code stays at 0%.

On Llama-Instruct, the graded reward (0.462) is higher than the format reward (0.428). pass@16 stays at 0.780 for the format reward and moves to 0.793 for the graded reward.

An earlier sample-0 note in the tracker said Gemma’s strict-vs-lenient gap was +36 points (0.133 vs 0.493) and Llama-Instruct’s was +6.7 points. The full 16-sample evals replace those: Gemma’s gap is +27.5 points before training, and Llama-Instruct’s is +5.9 points.

## Grafts

Copy only the MLP weight change, or only the attention weight change, back onto the starting checkpoint. Same 150×16 eval.

| Source | MLP only | Attention only | Full trained model |
| :--- | ---: | ---: | ---: |
| Qwen code-neutral, pass@1 | 0.532 | 0.490 | 0.553 |
| Gemma-it format reward, strict / lenient | 0.532 / 0.609 | 0.316 / 0.510 | 0.627 / 0.644 |

An older Phase D graft, on the Edge-gold Qwen run rather than code-neutral, was MLP 0.549 and attention 0.493.

## Neuron work: what file exists

One mech file was saved: `results/phase_f_mechinterp_qwen200f_noloop_eos.json`. It is the `noloop_eos` Qwen model against the base model.

What that file contains:

- At positions where the base model is entering a repetition, the trained model’s exit-vs-repeat margin moves by +0.600 nats. Of that, +0.551 is higher probability on leaving (box token +0.440, EOS +0.414) and −0.050 is lower probability on the repeated token.
- Patching all MLP activations from the trained model into the base model recovers 0.939 of that margin. Patching all attention activations recovers 0.949. The largest single MLP layers in that patch are layer 26 (0.499), layer 24 (0.434), and layer 27 (0.306). Attention is largest in layers 21–27 (0.794 of the margin).
- Summed gradient attribution over all 250,880 MLP neurons is +0.603, which matches the +0.600 margin. The part that touches the final logits directly is +0.133. Of that, 0.118 is a change in how hard the neuron fires, and 0.015 is a change in the neuron’s output weight. The rest of the +0.603 does not reach the logits from that neuron directly; it goes through later layers.
- Of the top 256 neurons by attribution, none are in layers 0–10. 189 are in layers 23–27. The two largest are layer 24 neuron 3508 (attribution +0.265) and layer 27 neuron 6519 (attribution +0.100). Their down-projection write changes are at most about 0.00027.
- The token strings stored next to those neurons (the logit lens) are not interpretable words. Do not present them as meanings.
- The same file’s code-side patch has a margin gap of +0.010. The band percentages on that patch are noise.

Edge-gold patching numbers are written in the tracker from the log (margin +0.349, 86% of it exit rather than repeat suppression). They were printed before a crash and were not saved as JSON.

Three earlier mech runs died before any JSON was written. The cause was a hook on the final norm that returned the saved activation, so the norm received the wrong shape. That hook is fixed. `noloop_eos` ran after the fix.

What was not done:

- No test that adds or removes those neuron activations and remeasures pass@1. The tracker’s Mech-5 is that test. It has not run.
- No neuron file for Edge-gold, boxed-only, boxed-nocode, code-neutral, or code-only. Job `1159216` is the rerun for Edge-gold, boxed-only, boxed-nocode, code-neutral, and code-only.
- Gemma-it mech died at 08:14. `mech4_neuron_attribution` added a tensor of size 6144 to one of size 12288. No Gemma neuron file.

Static weight-diff rankings from Phase E do not match this attribution. `boxed_only` and `boxed_nocode` share 177 of their top 256 early-layer neurons and have almost the same score mass, but only `boxed_only` changes pass@1. Zeroing the top 1,024 static neurons scores 0.560, against 0.558 for 1,024 random neurons. Resetting Yan et al.’s layers 18–20 scores 0.556.

## What is on the cluster right now

As of 09:35 IST, 23 Nov:

| Job | Name in the queue | State | What it is |
| :--- | :--- | :--- | :--- |
| `1158833.pbshpc` | `col864_phaseF` | Running on `aice011` since Sun 22 Nov 11:59. Wall ends Mon 23 Nov 17:59. | Phase F. Last step in the script: Llama-3.2-3B base LoRA. Format reward was at step 78/120. Then its eval, then graded reward, then that eval. |
| `1159216.pbshpc` | `col864_mechR` | Held until `1158833` exits. 8h wall. | Qwen mech rerun: `qwen-core`, then code-neutral, then code-only. Log will be `results/phase_f_mech_recover.log`. |
| `1159223.pbshpc` | `col864_phaseG` | Held until `1159216` exits. 24h wall. | Has not started. |

Phase G, if it gets the GPU, runs four blocks in `scripts/phase_g_manuscript.py`:

1. Decoding-only repetition penalties 1.05, 1.10, 1.15, 1.20 on the Qwen base model. No training.
2. The eight Qwen arms on all 500 MATH-500 problems (8 samples), AMC23 (40×16), AIME24 (30×16), and 200 GSM8K problems (4 samples).
3. Retrain code-neutral, save every 25 steps, eval each checkpoint, run Mech-1/2/3.
4. Qwen2.5-Math-7B LoRA: base eval, then format, code-neutral, no-code, and graded rewards, on MATH-500 and Perturb Hard, plus Mech-1/2. This block is the one most likely to hit the 24h wall.

`afterany` means the next job starts when the previous one exits, including when it fails or hits the wall.

## Scripts

| File | Role |
| :--- | :--- |
| `project/scripts/phase_f_research.py` | Train, eval, graft. Reward definitions and the `FAMILIES` dict (which checkpoint, LoRA or not, step count) are here. |
| `project/scripts/phase_f_runner.sh` | Order of the running job. Parts 1–2 are Qwen. Part 3 is Gemma-it and Llama-Instruct. Part 4 is Gemma mech, two grafts, then Llama base. |
| `project/scripts/phase_f_mechinterp.py` | Neuron and patching measurements. Subcommands `qwen-core`, `qwen-arm`, `gemma-it`. |
| `project/scripts/phase_f.pbs` | The running 30h job. |
| `project/scripts/phase_f_mech_recover.pbs` | Job `1159216`. |
| `project/scripts/phase_g.pbs`, `phase_g_manuscript.py` | Job `1159223`. |
| `project/scripts/phase_d_workshop.py` | Older reward ladder, alpha scaling, grafts. |
| `project/scripts/phase_e_crossfamily_neurons.py` | The script that produced the invalid bf16 training runs. Eval-only and the fp32 Qwen reruns from this period are the ones that remain. |
| `project/col864_eval/` | MATH-500 loading, prompts, grader, pass@k. |

Result filenames on the HPC project follow `results/phase_f_eval_{tag}_{dataset}.summary.json` and `results/phase_f_train_stats_*.json`.

## What is not done

- Llama-3.2-3B base, format reward and graded reward, under the valid LoRA recipe. In progress inside `1158833`.
- Neuron files for the Qwen arms other than `noloop_eos`, and the activation add/remove test. Queued as `1159216`.
- Gemma neuron file. Crashed. Not in the queued rerun.
- Phase G: decoding penalty, full MATH-500, AMC, AIME, GSM8K, training trajectory, 7B. Queued as `1159223`, not started.
- Any training of `Qwen2.5-Math-1.5B-Instruct`.
- Any Phase F training of `gemma-4-E2B` without `-it`.

## Reading the tracker

`PROJECT_TRACKER.md` has three layers:

1. The status block at the top. Updated 23 Nov 09:35. This is the current record.
2. “Presentation-Ready Core Insights” and the 12-slide table. Written 22 Nov as an interpretation of the Qwen table, then updated this morning with the Gemma and Llama numbers. The cross-family section still uses the heading “three regimes.” The checkpoints in that section are not matched. Use the tables, and the split in this note, when you decide what to say.
3. The chronological log and the Phase A–E archive. Those are the lab notebook.
