# COL864 Project: Findings

## The question

Shao et al. (2025) found that RL with rewards that never check correctness can still improve Qwen2.5-Math a lot. Rewarding just a boxed answer helps, and even **random rewards**, which pay the model for nothing in particular, raise Qwen2.5-Math-7B's MATH-500 accuracy by 21 points, close to the 29 points from rewarding correct answers. The random-reward effect is much weaker on the smaller Qwen2.5-Math-1.5B. They explain these gains with **code reasoning**: under RL the model writes Python-style reasoning more often, and that helps.

We follow these questions in order:

1. **What do these rewards actually teach** the model: code, or something else? (Section 1)
2. **Which parts of the network** carry the change? (Section 2)
3. **Do known results on other model families** hold in our setup? (Section 3)
4. **How much of the gain holds up** when the prompt template changes, and the untrained model is evaluated fairly? Random reward is the most striking case. (Section 4)
5. **Why does 1.5B's gain not carry over** to other templates, while 7B's does? (Section 5)

---

## Setup

**Models.** Qwen2.5-Math-1.5B and Qwen2.5-Math-7B, both base models (not chat-tuned).

**Rewards.** In RL with GRPO, the model writes 8 answers per training problem, each answer gets a reward, and training makes above-average answers more likely and below-average ones less likely.

| Reward | Pays 1 when |
|---|---|
| Ground truth | the final answer is correct |
| Random | a coin flip comes up heads, regardless of the answer |
| Format (`boxed_only`) | the answer is written inside `\boxed{}` |
| Shao et al.'s code control (`boxed_nocode`) | the answer is boxed **and** contains no code |
| Code-neutral (`boxed_codeneutral`, ours) | see section 1 |

**Training runs.** Three sets, used in different sections:

- **Shao et al.'s released 7B checkpoints**, one per reward, trained with their recipe (sections 4 and 5).
- **Shao et al.'s recipe re-run at 1.5B** (OpenRLHF, rollout 64 × 16, lr 5e-7, no KL, 150 steps), so both sizes are trained the same way (sections 4 and 5).
- **Our own runs** (TRL, 1 training seed each), trained and evaluated under the `qwen-boxed` template: full fine-tune at 1.5B (200 steps, lr 1e-6), LoRA at 7B (rank 32, lr 2e-5, 100 steps) (sections 1 and 2). Section 3's runs on other model families use each model's own prompt format.

**Templates.** The same problem can be wrapped in different prompt formats:

| Template | What the model sees |
|---|---|
| `none` | The raw problem text only. No chat formatting, no instructions. |
| `qwen-boxed` | Qwen chat format: system turn "You are a helpful assistant", then the problem plus "Please reason step by step, and put your final answer within \boxed{}". Used in all of our own runs. |
| `qwen25-math-cot` ("Shao's template") | Shao et al.'s training and evaluation template: Qwen chat format with the step-by-step / boxed instruction in the system turn. |
| `sober` | Hochlehnert et al.'s template, which keeps Qwen's default system prompt. |
| `fs4` | Four worked examples (4-shot chain of thought) before the problem. |

**Accuracy** is pass@1: the fraction of sampled answers that are correct. Answers count only if the correct answer is inside `\boxed{}`, unless stated otherwise.

**Fair evaluation:** each model, trained or untrained, is scored under its own best template. The best template is chosen on one half of the problems and scored on the other half, over 1,000 random splits.

---

## 1. What the rewards teach: stopping loops, not code

**In short:** under the chat template, the untrained 1.5B model often gets stuck repeating itself. Rewards that teach it to stop doing that match ground truth, and the model does not need to switch to code. So Shao et al.'s code explanation, developed at 7B, does not carry over to 1.5B.

This section uses our own runs, trained and evaluated under `qwen-boxed`, a chat template under which the untrained 1.5B model scores lower than with no template (section 4). We have not measured how often it loops with no template.

### Prior work

- **Shao et al. (2025).** Code reasoning rises from 65% to over 90% of Qwen2.5-Math-7B's answers during RL, and they hypothesize this is how spurious rewards help. With their code control (`boxed_nocode`), format rewards stop improving 7B, and their appendix says 1.5B "follows the same overall trends." Read together, the paper suggests the same code mechanism at both sizes. They also train a no-repetition reward and report gains at 7B and 1.5B.
- **Wang et al. (2025), 1-shot RLVR.** Up to about 40% (1.5B) and 20% (7B) of Qwen2.5-Math answers on MATH-500 contain repetition, and much of the RL improvement comes from fixing the format of the untrained model's outputs.

### Our finding: a code-neutral reward

Shao et al.'s code control does two things at once: it stops rewarding code **and** it punishes code. To separate them, we built a **code-neutral reward**. Within each group of 8 answers:

- answers without code get 1 if they end in a boxed answer, else 0 (a looping answer never finishes, so it gets 0)
- answers with code get the average reward of the answers without code in that group

So code answers always score exactly average: training never pushes code up or down. If the gains depend on code, this reward should fail.

We split every answer into three groups:

- **Code:** contains code.
- **Text:** no code, and finishes without looping.
- **Loop:** no code, and repeats the same chunk of text until the length limit. Loops are almost never correct.

Share is the fraction of all answers in each group; accuracy is the fraction of that group's answers that are correct. Looping code answers (under 0.4%) are counted under Code.

**Qwen2.5-Math-1.5B**, full MATH-500 (500 problems × 8 samples):

| Reward | pass@1 | Code share | Code acc. | Text share | Text acc. | Loop share |
|---|---|---|---|---|---|---|
| Untrained | 0.410 | 53.5% | 0.489 | 27.0% | 0.532 | 19.6% |
| Shao et al.'s code control (`boxed_nocode`) | 0.415 | 32.0% | 0.430 | 52.2% | 0.501 | 15.8% |
| Code-neutral (`boxed_codeneutral`) | 0.549 | 64.3% | 0.514 | 33.9% | 0.633 | 1.8% |
| Ground truth | 0.561 | 75.8% | 0.547 | 22.8% | 0.632 | 1.4% |

- **The code-neutral reward matches ground truth without ever rewarding code.**
- **Where its gain comes from:** loops almost disappear (19.6% → 1.8% of answers) and become finished answers, and finished text answers get more accurate (0.532 → 0.633). Code accuracy barely changes (0.489 → 0.514), so writing more code is not what helps.
- **Why Shao et al.'s code control gives no gain:** loops barely fall (19.6% → 15.8%), and answers are pushed from code into text without text improving (0.532 → 0.501). The gain disappears because the control punishes code, not because code is needed.

**Qwen2.5-Math-7B**, same rewards and groups (LoRA):

| Reward | pass@1 | Code share | Code acc. | Text share | Text acc. | Loop share |
|---|---|---|---|---|---|---|
| Untrained | 0.525 | 70.8% | 0.571 | 26.7% | 0.442 | 2.5% |
| Shao et al.'s code control (`boxed_nocode`) | 0.416 | 25.3% | 0.483 | 65.3% | 0.432 | 9.4% |
| Code-neutral (`boxed_codeneutral`) | 0.553 | 76.4% | 0.560 | 22.4% | 0.557 | 1.2% |
| Ground truth | 0.624 | 83.8% | 0.608 | 15.9% | 0.722 | 0.3% |

- **7B rarely loops** (2.5% vs 19.6% at 1.5B), so the code-neutral reward has little to fix and gains only +2.8. Most training groups gave all 8 answers the same reward, so there was almost no training signal.
- **Punishing code costs 11 points.** It pushes answers out of code, 7B's more accurate group (0.571 vs 0.442), into text, and loops rise from 2.5% to 9.4%.

**Random rewards.** At 1.5B, random rewards give almost no gain in this setup (+0.004 on average over 16 seeds under `qwen-boxed`, section 4), so there is nothing for code to explain. At 7B, Shao et al. attribute the gain to GRPO's clipping amplifying behaviors the model already favors, code reasoning among them. We do not test that account.

**Conclusion:** at 1.5B, the gains come from loops turning into finished answers, not from code. At 7B there are few loops to fix, and code is the more accurate group, so taking it away hurts. Shao et al.'s code explanation is about 7B and does not carry over to 1.5B.

Caveats: one training seed per arm; full fine-tune at 1.5B and LoRA at 7B.

---

## 2. Which parts of the network carry the change

**In short:** most of the gain sits in the MLP layers rather than attention, and switching off two unusually large MLP neurons reduces looping even without training.

### Prior work

- **Yan et al. (2026), Spurious Rewards Paradox.** In Qwen2.5-Math-7B, resetting the MLP weights of layers 18–20 to the untrained model drops MATH-500 accuracy from 98% to 86%; scaling the top-10 task-relevant neurons changes accuracy by about ±4%.
- **Mukherjee et al. (2025).** RL changes only a small subnetwork (5–30% of parameters), spread across nearly all layers; fine-tuning that subnetwork alone recovers full accuracy.
- **Cai et al. (2025).** Keeping only the top 1% (rank-1 part) of the RL weight update recovers RL's reasoning gains.
- **Who Reasons in the Large Language Models? (2025).** Argues that the gain from reasoning fine-tuning sits mainly in the attention output projection (`o_proj`).
- **Zhang et al. (2026); Rajani et al. (2025), Scalpel vs. Hammer.** Compare models before and after RL with attribution patching, and test training only some matrices.

### Our results

**Putting back only part of the training change.** We took a trained model's weight changes, kept only the MLP part or only the attention part, and applied it to the untrained model. MATH-500, 150 problems × 16 samples:

| Model and reward | Untrained | MLP changes only | Attention changes only | Full trained model |
|---|---|---|---|---|
| Qwen2.5-Math-1.5B, code-neutral | 0.416 | 0.532 | 0.490 | 0.553 |
| Gemma-4-E2B-it, format reward | 0.140 | 0.532 | 0.316 | 0.627 |

- The MLP changes alone recover most of the gain: about 85% for Qwen and 80% for Gemma. The attention changes alone recover about 54% and 36%. The two parts overlap, so these do not add up to 100%.
- This agrees with Yan et al., who also find the effect in MLPs, and differs from *Who Reasons in the Large Language Models?*, which places reasoning gains in attention.

**Two neurons that reduce looping.** We ranked every MLP neuron in the 1.5B model by how much training's change to it helped the model stop instead of repeating. The same two neurons, layer 24 #3508 and layer 27 #6519, rank first and second for every reward we trained. We then switched off only these two neurons in the untrained model, with no training. 50 loop-prone MATH-500 problems × 4 samples:

| Untrained model | pass@1 | Loop rate |
|---|---|---|
| As is | 0.340 | 35.0% |
| Two neurons switched off | **0.375** | **29.5%** |

- Switching off 2 of the model's 250,000 MLP neurons raises accuracy by 3.5 points and cuts loops by 5.5 points, without any training. A control that shifts 10 random late-layer neurons by their training change gives 0.330 and 34.5% loops (this control shifts neurons rather than switching them off).
- Caveat: both neurons have very large activations in the untrained model (−20.3 and +30.4), far above typical neurons. Such "massive activation" neurons are a known feature of large language models (Sun et al., 2024); they tend to score high in rankings like ours, and switching off a neuron this large is a big change. The effect may reflect their size rather than a specific role in looping.

---

## 3. Other model families: Gemma, Llama and OLMo

**In short:** these runs check whether known results hold in our setup; they are not new findings. Gemma's gains are mostly about writing the answer in a box, Llama-Instruct behaves as expected, and Llama base is too weak to gain anything.

### Prior work

- **Shao et al. (2025).** Spurious rewards that work on Qwen often give little or no gain on Llama3 and OLMo2. Llama3.1-8B-Instruct gains only from informative rewards.
- **Wu et al. (2025), Mirage or Method.** Counterintuitive RL results such as spurious rewards appear only when the model already has strong model-task alignment, measured by pass@k.
- **Lyu (2026), Same Answer, New Box.** About 82% of the RL gains they examine come from where the answer is written: graders that read only `\boxed{}` miss correct answers stated in plain text.
- **Format-only rewards.** Several papers report that rewarding format alone matches ground-truth GRPO early in training.

### Our results

LoRA (rank 32, lr 2e-5), one seed per reward, format reward and ground truth:

- **Gemma-4-E2B-it** (instruction-tuned): 150 steps, chat template.
- **Llama-3.2-3B-Instruct**: 150 steps, chat template.
- **Llama-3.2-3B base**: 120 steps, plain "Problem / Solution" prompt, 768-token completions.

Two baselines without any training:

- **Prompt asking for a box:** one added sentence requiring the final answer in `\boxed{}`.
- **Any-final-answer grading:** the same answers, graded on the last stated answer even when it is not boxed. This measures accuracy independent of formatting; the usual **boxed-only grading** counts an answer only if it is inside `\boxed{}`.

pass@1 (MATH-500: 150 problems × 16 samples; MATH-Perturb: 100 problems × 16 samples, boxed-only grading):

| Model | Setting | MATH-500 (boxed-only grading) | MATH-500 (any-final-answer grading) | Perturb-Simple | Perturb-Hard |
|---|---|---|---|---|---|
| Gemma-4-E2B-it | Untrained | 0.143 | 0.418 | 0.075 | 0.026 |
| | Prompt asking for a box | 0.424 | 0.570 | — | — |
| | Format reward | 0.627 | 0.644 | 0.445 | 0.269 |
| | Ground truth | 0.577 | 0.625 | 0.376 | 0.228 |
| Llama-3.2-3B-Instruct | Untrained | 0.311 | 0.374 | 0.219 | 0.083 |
| | Prompt asking for a box | 0.395 | 0.404 | — | — |
| | Format reward | 0.428 | 0.428 | 0.301 | 0.107 |
| | Ground truth | 0.462 | 0.462 | 0.322 | 0.101 |
| Llama-3.2-3B base | Untrained | 0.022 | 0.030 | — | — |
| | Format reward | 0.038 | 0.046 | — | — |
| | Ground truth | 0.033 | 0.047 | — | — |

- **Gemma-it** solves many problems but boxes only 17% of its answers, so its boxed-only accuracy (0.143) is far below its real accuracy (0.418). Just asking for a box recovers about two-thirds of format RL's real gain (0.418 → 0.570, against 0.644 after format RL). Format reward beats ground truth by 5 points under boxed-only grading, but by under 2 points under any-final-answer grading.
- **Llama-3.2-3B-Instruct** already boxes about 75% of its answers. Ground truth beats format reward (0.462 vs 0.428), and pass@16 stays near 0.78 for every arm.
- **Llama-3.2-3B base** stays near zero under both rewards. Format reward raises the boxed rate from 47% to 87% without improving accuracy.
- **OLMo-2-0425-1B** was evaluated but not trained. Its untrained pass@1 was 0.015–0.044 across four prompt formats, and only 111 training problems fell in the 1–3 out of 8 solve-rate band, below the 150 set in advance as the minimum for a training run (`results/olmo_gate.json`).

The trained models differ from each other and from Qwen in family, instruction tuning, prompt, training steps and training problems, so they are not a matched comparison.

So far, every gain was measured under a single prompt template. The next two sections ask how much of these gains holds up when the prompt changes.

---

## 4. How much of the gain holds up across templates?

**In short:** the untrained models do much better with no template than under the chat templates, so gains measured under a chat template partly reflect a handicapped starting point. Under fair evaluation, random reward's famous +0.20 at 7B shrinks to +0.055, and at 1.5B it disappears.

### Prior work

- **Liu et al. (2025), Understanding R1-Zero-Like Training (Dr. GRPO).** The template strongly affects Qwen2.5-Math's accuracy before and after RL; the untrained model already does well with no template.
- **Hochlehnert et al. (2025), A Sober Look at Progress in LM Reasoning.** Reported reasoning gains are sensitive to evaluation choices, including the template.
- **Chandak, Goel and Prabhu (2025).** Many RL papers report weak baselines for the untrained model; with tuned baselines much of the improvement shrinks. They corrected the untrained models' numbers but did not re-evaluate RL checkpoints.
- **Wu et al. (2025), Reasoning or Memorization?** Random reward still improves Qwen2.5-Math without a template; they attribute much of this to data contamination.

### Our results

**The untrained models do best with no template:**

| Untrained model | Chat template | No template |
|---|---|---|
| Qwen2.5-Math-7B (500 problems) | 0.408 (Shao's template) | 0.565 |
| Qwen2.5-Math-1.5B (150 problems) | 0.416 (`qwen-boxed`) | 0.525 |

So when a trained model is compared with the untrained model under a chat template, part of the "gain" is just the trained model recovering ground the untrained model lost to that template.

**Gains after training, both sizes trained with Shao et al.'s recipe.** Gain = trained model minus untrained model, both scored the same way:

| Gain vs untrained | 1.5B | 7B |
|---|---|---|
| Random, under Shao's template | +0.018, +0.091 (2 seeds) | +0.202 |
| Random, fair evaluation | +0.001, +0.001 | +0.055 |
| Ground truth, fair evaluation | +0.100 (1 seed) | +0.153 |

- **7B:** the +0.20 shrinks to +0.055 under fair evaluation (and to +0.031 under `qwen-boxed`). Most of it is the template handicap, but a real gain of about 5 points remains.
- **1.5B:** random reward gives about +0.05 under Shao's template and about zero under fair evaluation. Our own coin-flip runs give +0.004 on average over 16 seeds under `qwen-boxed`.
- **Why 1.5B drops to zero:** the untrained 1.5B model scores best with no template (0.525), and random-reward training leaves that score unchanged (0.526). All of 1.5B's gain appears under chat templates, where it started lower.
- **So the size gap is real, but smaller:** +0.20 vs about +0.05 under Shao's template, and +0.055 vs about 0 under fair evaluation.

**How much of each 7B gain carries over to other templates.** Here the template is held fixed: the trained checkpoint and the untrained model are both scored under the same template, and the gain is the difference. We compare that gain with the gain under the training template (Shao's):

> **transfer ratio = gain under a test template ÷ gain under Shao's template**

A ratio of 1 means the gain shows up just as much under that template; a ratio near 0 means it appears only under the template the model was trained on.

Gains, trained checkpoint minus untrained model, both under the same template:

| 7B checkpoint | Shao's template | `qwen-boxed` | `none` | `sober` | `fs4` |
|---|---|---|---|---|---|
| Random reward | +0.201 | +0.031 | +0.022 | +0.117 | +0.040 |
| Format reward | +0.250 | +0.139 | +0.047 | +0.158 | +0.049 |
| Ground truth | +0.311 | +0.215 | +0.087 | +0.208 | +0.069 |

Transfer ratios:

| 7B checkpoint | `qwen-boxed` | `none` | `sober` | `fs4` | Mean |
|---|---|---|---|---|---|
| Random reward | 0.15 | 0.11 | 0.58 | 0.20 | 0.26 |
| Format reward | 0.55 | 0.19 | 0.63 | 0.20 | 0.39 |
| Ground truth | 0.69 | 0.28 | 0.67 | 0.22 | 0.47 |

- **Random reward's gain is the most tied to the training template.** On average only about a quarter of it carries over, against about half for ground truth. The ordering follows how much information the reward carries: random < format < ground truth.
- **The biggest difference is under `qwen-boxed`,** another chat template with the instruction in a different place: ground truth keeps 69% of its gain there, random only 15%.
- **All three rewards keep most of their gain under `sober`** (58–67%), and little under `none` and `fs4` (11–28%), the two templates without chat formatting. Even ground truth's gain is mostly tied to chat-style prompts.

This raises the last question: why does training leave 1.5B's no-template score untouched?

Caveats: 1.5B is scored on 150 problems and 7B on 500; 2 random seeds and 1 ground-truth seed at 1.5B; one checkpoint per reward at 7B.

---

## 5. Why 1.5B's gain does not carry over: the KL test

**In short:** at 1.5B, the training update changes the model almost only when the training template is present. Without a template the model is practically unchanged, so its best (no-template) score cannot improve. At 7B, the update reaches every template.

### Prior work

- **Persona Hierarchy Model (2026).** A behavior learned under one system prompt spreads to other contexts only when they are represented close to the model's default. No study of model size.
- **Inoculation prompting (2025).** Training with a specific system prompt confines the learned behavior to that prompt.
- **Prompt-invariant RLVR (2026).** GRPO trained on one template loses accuracy under unseen templates; no weight or KL analysis.

### What we measure

Accuracy alone cannot tell "training did not change the model here" apart from "training changed it, but not for the better." So we measure the change directly. We feed the same answers (written by the untrained model) through the trained and the untrained model and compute the **KL divergence** between their next-token predictions: 0 if training changed nothing, larger the more it changed. We do this once under the training template and once with no template:

> **context ratio = KL under the training template ÷ KL with no template**

A ratio near 1 means the update acts everywhere; a large ratio means it acts mainly under the training template. As a control, we apply a random weight change of the same total size. KLs are computed with bf16-rounded weights and fp32 arithmetic, because pure bf16 cannot resolve KLs below about 1.4 × 10⁻⁴.

### Our results

| Context ratio (both sizes trained with Shao et al.'s recipe) | Random reward | Ground truth | Format reward |
|---|---|---|---|
| 1.5B | 12.3, 17.6 | 21.8 | — |
| 7B | 1.3 | 2.4 | 3.2 |

- **At 1.5B, the update acts almost only under the training template.** With no template the KL is about 7 × 10⁻⁵, so predictions barely change. At 7B the KL with no template (about 2.3 × 10⁻²) is of the same order as under the training template (ratios 1.3–3.2).
- **The 1.5B update is learned, not noise.** Under the training template it changes predictions 7–14× more than a random update of the same size.
- **It is the same for random and ground-truth rewards.** The reward sets how large the update is, not where it acts.
- **It follows model size.** Both sizes use the same recipe, so the difference comes from the model. It is also not just a smaller update: the 1.5B ground-truth update is comparable in total size to the 7B checkpoints', and it is still template-bound.
- **This explains section 4.** The 1.5B update barely acts without a template, which is exactly where the untrained 1.5B model scores best, so its fair-evaluation gain is about zero. The 7B update also reaches no-template prompts, so it can raise 7B's best score (+0.055).
- **Ruled out (pre-registered):** the untrained 1.5B model does not hold the two templates further apart internally than 7B does. The cosine distance between its hidden states under the two templates is 0.0079 at 1.5B vs 0.0167 at 7B, the opposite of the prediction. Why 1.5B's update stays inside the template remains open.

Caveats: 150 problems; 2 random seeds and 1 ground-truth seed at 1.5B; one checkpoint per reward at 7B. The 1.5B ground-truth ratio is 21.8 with bf16-rounded weights but 7.2 in full fp32; both are far above the 7B ratios.

---

## Summary

1. **At 1.5B, the gains come from ending loops, not from code.** Under the chat template, a reward that never rewards code matches ground truth, because the gain comes from answers that stop looping. Shao et al.'s code explanation does not carry over from 7B to 1.5B.
2. **The change sits mostly in the MLPs**, and switching off two unusually large MLP neurons reduces looping even without training.
3. **Other model families behave as prior work predicts.**
4. **Much of the gain depends on the template, and random reward most of all.** Both untrained Qwen-Math models do best with no template. Scored fairly, random reward's +0.20 at 7B becomes +0.055, and at 1.5B it becomes about zero. Even with the template held fixed, only about a quarter of random reward's 7B gain carries over to other templates, against about half for ground truth.
5. **The update itself differs with model size.** At 1.5B, every update, random or ground truth, changes the model almost only under the training template, so it cannot improve the model's best (no-template) score. At 7B the update reaches every template. Both sizes use the same recipe, so this follows the model.
