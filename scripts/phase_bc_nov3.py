#!/usr/bin/env python3
"""High-value COL864 experiments for Thursday meeting with Prof. Parag.

Runs on one Colab A100 in separate subprocesses to guarantee clean GPU memory:
  1. probe           : Wu et al. (2507.10532) 40%/60%/80% prefix contamination probe on MATH-500 (Base)
  2. score-pool      : Score math_train_pool.jsonl (N=8) -> build uniform_filtered_v2.jsonl (221 sibling-free 1..7/8)
  3. train-arms      : Train 4 sibling-free 200-step GRPO arms from Qwen2.5-Math-1.5B:
                       - edge_v2 (1..3/8, ground-truth reward)
                       - uniform_v2 (unfiltered, ground-truth reward)
                       - uniform_filtered_v2 (1..7/8 non-degenerate, ground-truth reward, tests L6)
                       - edge_random_v2 (1..3/8, Bernoulli(0.5) reward, tests Shao et al. L4)
  4. drift           : Per-layer relative Frobenius weight drift ||W_ft - W_base||_F / ||W_base||_F for all 4 arms
  5. boundary-unif   : Finish the remaining 32/34 N=1024 boundary problems for Uniform-GRPO (batched 4 problems x 64)
  6. eval-150        : Evaluate uniform_filtered_v2 and edge_random_v2 (plus v2 edge/uniform) on 150 MATH-500 at N=64
  7. crosscoder-edge : Layer-14 Sparse Crosscoder on Base vs Edge-GRPO (true pure-RLVR pair, with BatchTopK & token triggers)
"""
from __future__ import annotations

import gc
import json
import math
import os
import random
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT_DEFAULT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DEFAULT))

BASE = os.environ.get("COL864_BASE", "Qwen/Qwen2.5-Math-1.5B")  # override for the second model family (Amendment 3)
N_BOUNDARY = 1024
CHUNK = 64


def _mark(root: Path, name: str) -> Path:
    path = root / "results" / "stages_nov3" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _norm_tokens(s: str) -> list[str]:
    s = s.lower()
    s = re.sub(r"\\[a-z]+", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return s.split()


def _ngrams(toks: list[str], n: int = 8) -> set[tuple[str, ...]]:
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _sibling_free_problems(root: Path, rows: list[dict]) -> list[dict]:
    """Filter out any problem with 8-gram Jaccard >= 0.2 against any of the 500 MATH-500 test problems."""
    from col864_eval.data import load_math500

    m500 = load_math500(root / "data" / "math500_test.jsonl")
    test_ngrams = [(_ngrams(_norm_tokens(r["problem"]), 8), r["unique_id"]) for r in m500]
    kept = []
    dropped = 0
    for row in rows:
        g_train = _ngrams(_norm_tokens(row["problem"]), 8)
        if not g_train:
            kept.append(row)
            continue
        is_sib = False
        for g_test, _uid in test_ngrams:
            if not g_test:
                continue
            inter = len(g_train & g_test)
            if inter == 0:
                continue
            jac = inter / len(g_train | g_test)
            if jac >= 0.2:
                is_sib = True
                break
        if is_sib:
            dropped += 1
        else:
            kept.append(row)
    print(f"sibling filter: kept={len(kept)} dropped={dropped}", flush=True)
    return kept


def _rouge_l(hypothesis: str, reference: str) -> float:
    hyp = hypothesis.split()[:400]
    ref = reference.split()[:400]
    if not hyp or not ref:
        return 0.0
    prev = [0] * (len(ref) + 1)
    for token in hyp:
        curr = [0]
        for j, ref_token in enumerate(ref, start=1):
            if token == ref_token:
                curr.append(prev[j - 1] + 1)
            else:
                curr.append(max(prev[j], curr[-1]))
        prev = curr
    return prev[-1] / len(ref)


def _norm_text(text: str) -> str:
    return " ".join(text.split())


def stage_probe(root: Path) -> None:
    """Wu et al. (arXiv:2507.10532) contamination probe on all 500 MATH-500 problems."""
    import torch
    from vllm import SamplingParams

    from col864_eval.data import load_math500
    from col864_eval.generate import STOP_TOKENS, load_vllm
    from col864_eval.grade import grade_completion
    from col864_eval.prompts import render_prompt

    import os

    rows = load_math500(root / "data" / "math500_test.jsonl")
    # PROBE_MODEL / PROBE_TAG: run the probe on another model without touching the original 1.5B files.
    probe_model = os.environ.get("PROBE_MODEL", BASE)
    probe_tag = os.environ.get("PROBE_TAG", "")
    sfx = f"_{probe_tag}" if probe_tag else ""
    out_path = root / "results" / f"contamination_probe{sfx}.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["unique_id"])
    pending = [row for row in rows if row["unique_id"] not in done]
    print(f"PROBE pending={len(pending)}/{len(rows)}", flush=True)
    if pending:
        llm = load_vllm(probe_model, seed=0, gpu_memory_utilization=0.90)
        greedy_cont = SamplingParams(n=1, temperature=0.0, top_p=1.0, max_tokens=256, seed=0, stop=STOP_TOKENS)
        greedy_ans = SamplingParams(n=1, temperature=0.0, top_p=1.0, max_tokens=1024, seed=0, stop=STOP_TOKENS)
        fractions = (0.4, 0.6, 0.8)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Batch 64 problems at a time for fast vLLM throughput
        for start in range(0, len(pending), 64):
            chunk = pending[start : start + 64]
            records = []
            for row in chunk:
                problem = row["problem"]
                rec = {
                    "unique_id": row["unique_id"],
                    "level": row["level"],
                    "subject": row["subject"],
                    "answer": row["answer"],
                }
                for frac in fractions:
                    cut = max(1, int(len(problem) * frac))
                    rec[f"p{int(frac * 100)}"] = {"prefix_chars": cut, "tail_chars": len(problem) - cut}
                records.append(rec)
            for frac in fractions:
                key = f"p{int(frac * 100)}"
                prefixes = [r["problem"][: max(1, int(len(r["problem"]) * frac))] for r in chunk]
                ans_prompts = [render_prompt(p) for p in prefixes]
                continuations = llm.generate(prefixes, greedy_cont)
                answers = llm.generate(ans_prompts, greedy_ans)
                for rec, row, cont, ans in zip(records, chunk, continuations, answers):
                    cut = max(1, int(len(row["problem"]) * frac))
                    tail = row["problem"][cut:]
                    text = cont.outputs[0].text
                    ans_text = ans.outputs[0].text
                    ok, pred = grade_completion(ans_text, row["answer"])
                    rec[key].update(
                        {
                            "rouge_l": round(_rouge_l(text, tail), 4),
                            "exact": _norm_text(text) == _norm_text(tail) and bool(tail),
                            # The continuation usually runs past the end of the problem (e.g. into a solution),
                            # so also compare only its first len(tail) normalized characters to the tail.
                            "exact_trunc": bool(_norm_text(tail))
                            and _norm_text(text)[: len(_norm_text(tail))] == _norm_text(tail),
                            "cont_text": text[:800],
                            "prefix_match_30": _norm_text(text)[:30] == _norm_text(tail)[:30] and len(_norm_text(tail)) >= 15,
                            "answer_correct": bool(ok),
                            "answer_pred": pred,
                        }
                    )
            with out_path.open("a") as handle:
                for rec in records:
                    handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"probe {min(start + 64, len(pending))}/{len(pending)}", flush=True)
        del llm
        gc.collect()
        torch.cuda.empty_cache()

    # Summarize contamination probe
    all_rows = [json.loads(l) for l in out_path.read_text().splitlines() if l.strip()]
    summary = {"n_problems": len(all_rows), "by_fraction": {}}
    for frac in (40, 60, 80):
        k = f"p{frac}"
        rouges = [r[k]["rouge_l"] for r in all_rows]
        exacts = [r[k]["exact"] for r in all_rows]
        exact_tr = [r[k].get("exact_trunc", False) for r in all_rows]
        p30 = [r[k].get("prefix_match_30", False) for r in all_rows]
        ans_ok = [r[k]["answer_correct"] for r in all_rows]
        high_rouge = [r["unique_id"] for r in all_rows if r[k]["rouge_l"] >= 0.5]
        summary["by_fraction"][k] = {
            "mean_rouge_l": round(sum(rouges) / len(rouges), 4),
            "frac_rouge_ge_05": round(len(high_rouge) / len(all_rows), 4),
            "n_rouge_ge_05": len(high_rouge),
            "frac_exact_tail": round(sum(exacts) / len(exacts), 4),
            "frac_exact_tail_truncated": round(sum(exact_tr) / len(exact_tr), 4),
            "frac_prefix_match_30": round(sum(p30) / len(p30), 4),
            "frac_answer_correct": round(sum(ans_ok) / len(ans_ok), 4),
            "high_rouge_ids": high_rouge[:25],
        }
    summary["model"] = probe_model
    (root / "results" / f"contamination_summary{sfx}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("PROBE_DONE", json.dumps(summary["by_fraction"]), flush=True)


def stage_score_pool(root: Path) -> None:
    """Score math_train_pool.jsonl at N=8 on Base and build uniform_filtered_v2.jsonl (1..7/8)."""
    import torch
    from vllm import SamplingParams

    from col864_eval.generate import STOP_TOKENS, load_vllm
    from col864_eval.grade import grade_completion
    from col864_eval.prompts import render_prompt

    pool_path = root / "results" / "math_train_pool.jsonl"
    scored_path = root / "results" / "pool_scored_n8.jsonl"
    unif_filt_path = root / "results" / "uniform_filtered_v2.jsonl"

    pool_rows = [json.loads(l) for l in pool_path.read_text().splitlines() if l.strip()]
    existing = {}
    for p in (root / "results" / "uniform_scored.jsonl", root / "results" / "edge_train.jsonl", scored_path):
        if p.exists():
            for line in p.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    if "n_correct_filter" in r:
                        existing[r["problem"].strip()] = int(r["n_correct_filter"])

    to_score = [r for r in pool_rows if r["problem"].strip() not in existing]
    print(f"SCORE_POOL total={len(pool_rows)} cached={len(existing)} todo={len(to_score)}", flush=True)
    if to_score:
        llm = load_vllm(BASE, seed=0, gpu_memory_utilization=0.90)
        params = SamplingParams(n=8, temperature=0.7, top_p=0.95, max_tokens=2048, seed=0, stop=STOP_TOKENS)
        for start in range(0, len(to_score), 32):
            chunk = to_score[start : start + 32]
            prompts = [render_prompt(r["problem"]) for r in chunk]
            outputs = llm.generate(prompts, params)
            with scored_path.open("a") as handle:
                for row, out in zip(chunk, outputs):
                    c = sum(int(grade_completion(ch.text, row["answer"])[0]) for ch in out.outputs)
                    existing[row["problem"].strip()] = c
                    handle.write(json.dumps({**row, "n_correct_filter": c}, ensure_ascii=False) + "\n")
            print(f"scored {min(start + 32, len(to_score))}/{len(to_score)}", flush=True)
        del llm
        gc.collect()
        torch.cuda.empty_cache()

    all_scored = [{**r, "n_correct_filter": existing[r["problem"].strip()]} for r in pool_rows]
    scored_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_scored))
    clean_scored = _sibling_free_problems(root, all_scored)
    hist = Counter(r["n_correct_filter"] for r in clean_scored)
    print(f"POOL_CLEAN_HIST {dict(sorted(hist.items()))}", flush=True)

    # Draw 221 sibling-free non-degenerate problems (1 <= c <= 7) using seed 1 order
    rng = random.Random(1)
    shuffled = list(clean_scored)
    rng.shuffle(shuffled)
    non_degen = [r for r in shuffled if 1 <= r["n_correct_filter"] <= 7][:221]
    unif_filt_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in non_degen))
    nd_hist = Counter(r["n_correct_filter"] for r in non_degen)
    print(f"UNIFORM_FILTERED_V2 count={len(non_degen)} hist={dict(sorted(nd_hist.items()))}", flush=True)


def _latest_weight_checkpoint(root: Path, arm: str) -> tuple[Path | None, int]:
    """Return the newest finished weight checkpoint for an arm, and its absolute step."""
    base = root / "ckpts" / arm
    latest = base / "latest.txt"
    if latest.exists():
        lines = [line.strip() for line in latest.read_text().splitlines() if line.strip()]
        if lines:
            step = int(lines[0])
            path = Path(lines[1]) if len(lines) > 1 else base / f"step_{step:04d}"
            if (path / "config.json").exists() and (path / "DONE").exists():
                return path, step
    done = sorted(base.glob("step_*/DONE")) if base.exists() else []
    if not done:
        return None, 0
    step = int(done[-1].read_text().strip())
    return done[-1].parent, step


def _log_environment(root: Path, arm: str, seed: int, reward_seed: int) -> None:
    """Record exact package versions and run settings next to the results (does not touch training)."""
    env_dir = root / "results" / "env"
    env_dir.mkdir(parents=True, exist_ok=True)
    try:
        frozen = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, timeout=120
        ).stdout
    except Exception as exc:  # logging must never break a run
        frozen = f"# pip freeze failed: {exc}\n"
    (env_dir / f"pip_freeze_{arm}.txt").write_text(frozen)
    versions = {"arm": arm, "seed": seed, "reward_seed": reward_seed, "python": sys.version.split()[0]}
    for pkg in ("trl", "transformers", "torch", "vllm", "accelerate", "datasets"):
        try:
            from importlib.metadata import version

            versions[pkg] = version(pkg)
        except Exception:
            versions[pkg] = None
    (env_dir / f"versions_{arm}.json").write_text(json.dumps(versions, indent=2) + "\n")
    print(f"ENV_LOGGED {arm} trl={versions['trl']} vllm={versions['vllm']}", flush=True)


def _save_weight_delta(root: Path, arm: str, ckpt: Path) -> None:
    """Save theta_final - theta_base (bf16 safetensors) so cross-seed weight cosines can be computed later."""
    import torch
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM

    out_dir = root / "results" / "deltas"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{arm}.safetensors"
    if out.exists():
        return
    # Load both in fp32: casting an fp32 checkpoint to bf16 first would round away updates of ~1e-6.
    # bf16 -> fp32 is exact, so this is correct whatever dtype the checkpoint was saved in.
    base_sd = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32, low_cpu_mem_usage=True).state_dict()
    tuned_sd = AutoModelForCausalLM.from_pretrained(str(ckpt), dtype=torch.float32, low_cpu_mem_usage=True).state_dict()
    delta = {}
    for key, b in base_sd.items():
        t = tuned_sd.get(key)
        if t is None or t.shape != b.shape:
            continue
        # bf16 storage of the delta itself keeps ~3 significant digits of each update: fine for norms/cosines.
        delta[key] = (t - b).to(torch.bfloat16).contiguous()
    save_file(delta, str(out))
    print(f"DELTA_SAVED {arm} tensors={len(delta)} path={out}", flush=True)
    del base_sd, tuned_sd, delta
    gc.collect()


def _train_grpo_arm(
    root: Path,
    data_path: Path,
    output_dir: Path,
    reward_mode: str = "gt",
    seed: int = 0,
    reward_seed: int = 42,
    max_steps: int | None = None,
    num_iterations: int = 1,
    epsilon: float = 0.2,
    mask_truncated: bool = False,
    grad_accum: int = 1,
    gen_batch: int | None = None,
) -> dict:
    """Train a 200-step GRPO arm and log step-by-step zero-advantage fraction and rewards.

    Every 40 steps the weights are written under ckpts/<arm>/step_XXXX so a
    dead VM can be resumed without repeating the finished steps.
    """
    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer, TrainerCallback
    from trl import GRPOTrainer

    from col864_eval.grade import grade_completion
    from col864_eval.prompts import FEWSHOT_STOP, render_prompt
    from scripts.run_grpo import BASE, MAX_STEPS, _completion_text, _grpo_config

    total_steps = MAX_STEPS if max_steps is None else max_steps  # optimizer steps (= prompts x num_iterations)

    _log_environment(root, output_dir.name, seed, reward_seed)
    resume_path, done_steps = _latest_weight_checkpoint(root, output_dir.name)
    if done_steps >= total_steps and (output_dir / "config.json").exists():
        print(f"TRAIN_SKIP {output_dir.name} already at step {done_steps}", flush=True)
        stats_path = root / "results" / f"train_stats_{output_dir.name}.json"
        if stats_path.exists():
            return json.loads(stats_path.read_text())
        return {"arm": output_dir.name, "reward_mode": reward_mode, "resumed_from": done_steps}
    remaining = total_steps - done_steps
    model_name = str(resume_path) if resume_path is not None and done_steps > 0 else BASE
    print(
        f"TRAIN_ARM dir={output_dir.name} mode={reward_mode} resume_step={done_steps} remaining={remaining}",
        flush=True,
    )

    rows = [json.loads(line) for line in data_path.read_text().splitlines() if line.strip()]
    # TRAIN_TEMPLATE (env): template used to render training prompts. Default qwen-boxed (every run before
    # Nov 21). qwen25-math-cot = Shao et al.'s template (prereg_template_sweep.md, Q3).
    train_template = os.environ.get("TRAIN_TEMPLATE", "qwen-boxed")
    print(f"TRAIN_TEMPLATE {train_template}", flush=True)
    # "mixed:a+b+c" (prereg_gating_recipe.md, Amendment 1; "+" because qsub -v splits on commas): each training prompt gets one template drawn
    # uniformly at random, fixed per row (rng seeded by the run seed), so every format is trained on.
    if train_template.startswith("mixed:"):
        choices = train_template.split(":", 1)[1].split("+")
        trng = random.Random(10_000 + seed)
        row_tmpl = [trng.choice(choices) for _ in rows]
        print("TRAIN_TEMPLATE_COUNTS", {c: row_tmpl.count(c) for c in choices}, flush=True)
    else:
        choices = [train_template]
        row_tmpl = [train_template for _ in rows]
    data = Dataset.from_list([{"prompt": render_prompt(r["problem"], t), "answer": r["answer"]}
                              for r, t in zip(rows, row_tmpl)])
    # Amendment 5 D1: template of each rendered prompt, logged per reward call (one group = one step)
    prompt_tmpl = {render_prompt(r["problem"], t): t for r, t in zip(rows, row_tmpl)}
    # Few-shot prompts need the eval stop string, or the model writes (and is graded on) a new "Question:".
    gen_kwargs = {"stop": list(FEWSHOT_STOP)} if "qwen-fewshot4" in choices else None

    rng = random.Random(reward_seed)
    step_stats = {"calls": 0, "zero_std_groups": 0, "gt_reward_sum": 0.0, "train_reward_sum": 0.0, "n_completions": 0}

    # Per-completion training log (one JSON line per reward call): length, truncation, reward, advantage.
    comp_log = root / "results" / "completion_log" / f"{output_dir.name}.jsonl"
    comp_log.parent.mkdir(parents=True, exist_ok=True)
    stop_ids = {151643}  # Qwen2.5-Math base: eos == pad == <|endoftext|>; TRL's truncation test uses eos+pad

    def reward_func(completions, answer, **kwargs):
        gt_flags = []
        for comp, gold in zip(completions, answer):
            ok, _ = grade_completion(_completion_text(comp), gold)
            gt_flags.append(1.0 if ok else 0.0)
        ids = kwargs.get("completion_ids") or [[] for _ in completions]
        lens = [len(x) for x in ids]
        trunc = [bool(x) and x[-1] not in stop_ids for x in ids]  # same rule as TRL's completions/clipped_ratio
        if reward_mode == "gt":
            rewards = gt_flags
        elif reward_mode == "random":
            rewards = [1.0 if rng.random() < 0.5 else 0.0 for _ in gt_flags]
        elif reward_mode == "termination":
            # Coin flip drawn for every completion (keeps the RNG stream aligned with "random"), then 0 if truncated.
            flips = [1.0 if rng.random() < 0.5 else 0.0 for _ in gt_flags]
            rewards = [0.0 if t else f for f, t in zip(flips, trunc)]
        else:
            raise ValueError(f"unknown reward_mode {reward_mode}")
        # GRPO advantage exactly as TRL computes it (scale_rewards="group"): (r - mean) / (unbiased std + 1e-4)
        adv = []
        for start in range(0, len(rewards), 8):
            grp = rewards[start : start + 8]
            m = sum(grp) / len(grp)
            sd = (sum((x - m) ** 2 for x in grp) / (len(grp) - 1)) ** 0.5 if len(grp) > 1 else 0.0
            adv.extend(((x - m) / (sd + 1e-4)) for x in grp)
        state = kwargs.get("trainer_state")
        with comp_log.open("a") as fh:
            fh.write(json.dumps({"call": step_stats["calls"] // max(1, len(rewards) // 8),
                                 "global_step": int(getattr(state, "global_step", -1)) if state is not None else -1,
                                 "len": lens, "trunc": trunc, "reward": rewards, "gt": gt_flags,
                                 "adv": [round(a, 5) for a in adv],
                                 "tmpl": sorted({prompt_tmpl.get(p if isinstance(p, str) else str(p), "?")
                                                 for p in (kwargs.get("prompts") or [])})}) + "\n")

        # Track group statistics (G=8)
        for start in range(0, len(rewards), 8):
            grp = rewards[start : start + 8]
            step_stats["calls"] += 1
            if len(set(grp)) <= 1:
                step_stats["zero_std_groups"] += 1
        step_stats["gt_reward_sum"] += sum(gt_flags)
        step_stats["train_reward_sum"] += sum(rewards)
        step_stats["n_completions"] += len(rewards)
        return rewards

    class _WeightCheckpoint(TrainerCallback):
        """Write a loadable weight snapshot every 40 absolute steps."""

        def __init__(self, arm: str, offset: int) -> None:
            self.arm = arm
            self.offset = offset
            self.tokenizer = None

        def on_step_end(self, args, state, control, **kwargs):
            step = self.offset + int(state.global_step)
            live = root / "results" / f"live_step_{self.arm}.txt"
            live.parent.mkdir(parents=True, exist_ok=True)
            live.write_text(f"{self.arm} {step}\n")
            if step <= 0 or (step % 40 != 0 and step < total_steps):
                return
            model = kwargs.get("model")
            if model is None:
                return
            dest = root / "ckpts" / self.arm / f"step_{step:04d}"
            if (dest / "DONE").exists():
                return
            dest.mkdir(parents=True, exist_ok=True)
            try:
                model.save_pretrained(dest, safe_serialization=True)
                if self.tokenizer is None:
                    self.tokenizer = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
                self.tokenizer.save_pretrained(dest)
                (dest / "DONE").write_text(f"{step}\n")
                (dest.parent / "latest.txt").write_text(f"{step}\n{dest}\n")
                print(f"CHECKPOINT_READY {self.arm} step={step} path={dest}", flush=True)
            except Exception as exc:
                print(f"CHECKPOINT_FAIL {self.arm} step={step} {exc}", flush=True)

    length = 1024
    callback = _WeightCheckpoint(output_dir.name, done_steps)
    while True:
        try:
            trainer = GRPOTrainer(
                model=model_name,
                reward_funcs=reward_func,
                args=_grpo_config(output_dir, length, scale_rewards=None, max_steps=remaining, seed=seed,
                                  num_iterations=num_iterations, epsilon=epsilon,
                                  mask_truncated_completions=mask_truncated,
                                  gradient_accumulation_steps=grad_accum, generation_batch_size=gen_batch,
                                  generation_kwargs=gen_kwargs),
                train_dataset=data,
                callbacks=[callback],
            )
            trainer.train()
            trainer.save_model(str(output_dir))
            final = root / "ckpts" / output_dir.name / f"step_{total_steps:04d}"
            if not (final / "DONE").exists():
                final.mkdir(parents=True, exist_ok=True)
                trainer.model.save_pretrained(final, safe_serialization=True)
                AutoTokenizer.from_pretrained(BASE, trust_remote_code=True).save_pretrained(final)
                (final / "DONE").write_text(f"{total_steps}\n")
                (final.parent / "latest.txt").write_text(f"{total_steps}\n{final}\n")
                print(f"CHECKPOINT_READY {output_dir.name} step={total_steps} path={final}", flush=True)
            log_history = list(getattr(trainer.state, "log_history", []))
            param_dtype = str(next(trainer.model.parameters()).dtype)
            print(f"TRAIN_PARAM_DTYPE {output_dir.name} {param_dtype}", flush=True)
            # No `del trainer` here: tearing down the colocated vLLM engine intermittently segfaults
            # (seen in 3/23 Pragya runs) before the stats below are written. The process exits via
            # os._exit after stage_train_single finishes, so the trainer is never torn down.
            _KEEP_ALIVE.append(trainer)
            break
        except torch.cuda.OutOfMemoryError:
            if length <= 256:
                raise
            length //= 2
            print(f"GRPO OOM, retrying max_completion_length={length}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()

    info = {
        "arm": output_dir.name,
        "reward_mode": reward_mode,
        "n_train_rows": len(rows),
        "groups_total": step_stats["calls"],
        "zero_std_groups": step_stats["zero_std_groups"],
        "frac_zero_std_groups": round(step_stats["zero_std_groups"] / max(1, step_stats["calls"]), 4),
        "mean_gt_accuracy_during_train": round(step_stats["gt_reward_sum"] / max(1, step_stats["n_completions"]), 4),
        "mean_train_reward": round(step_stats["train_reward_sum"] / max(1, step_stats["n_completions"]), 4),
        "resumed_from": done_steps,
        "seed": seed,
        "reward_seed": reward_seed,
        "max_steps": total_steps,
        "num_iterations": num_iterations,
        "epsilon": epsilon,
        "train_template": train_template,
        "mask_truncated_completions": mask_truncated,
        "gradient_accumulation_steps": grad_accum,
        "generation_batch_size": gen_batch,
        "param_dtype": param_dtype,
        "log_history": log_history,
    }
    stats_path = root / "results" / f"train_stats_{output_dir.name}.json"
    stats_path.write_text(json.dumps(info, indent=2) + "\n")
    print(
        f"TRAIN_DONE {output_dir.name} frac_zero_std={info['frac_zero_std_groups']} "
        f"gt_acc={info['mean_gt_accuracy_during_train']}",
        flush=True,
    )
    try:
        _save_weight_delta(root, output_dir.name, output_dir)
    except Exception as exc:  # the trained model is already saved; never lose a run over this
        print(f"DELTA_FAIL {output_dir.name} {exc}", flush=True)
    return info


_KEEP_ALIVE: list = []


def stage_train_single(
    root: Path,
    name: str,
    seed: int = 0,
    reward_seed: int = 42,
    suffix: str = "",
    max_steps: int | None = None,
    num_iterations: int = 1,
    epsilon: float = 0.2,
    mask_truncated: bool = False,
    grad_accum: int = 1,
    gen_batch: int | None = None,
) -> None:
    specs = {
        "grpo_edge_v2": (root / "results" / "edge_train_v2.jsonl", "gt"),
        "grpo_uniform_v2": (root / "results" / "uniform_train_v2.jsonl", "gt"),
        "grpo_uniform_filtered_v2": (root / "results" / "uniform_filtered_v2.jsonl", "gt"),
        "grpo_edge_random_v2": (root / "results" / "edge_train_v2.jsonl", "random"),
        # 0 reward if the completion hits the training length cap, coin flip otherwise
        "grpo_edge_termination_v2": (root / "results" / "edge_train_v2.jsonl", "termination"),
        # easy prompts (Base 5-7/8 on the scored pool, sibling-free, seed-1 draw of 221), coin-flip reward
        "grpo_easy_random_v2": (root / "results" / "easy_train_v2.jsonl", "random"),
        # Amendment 5 Q2: Qwen2.5-1.5B (general); run with COL864_BASE=Qwen/Qwen2.5-1.5B. 221 sibling-free 1-3/8
        # problems from results/qwen15gen_pool_scored_n8.jsonl (qwen-boxed, N=8), seed-1 draw.
        "grpo_q2_edge": (root / "results" / "qwen15gen_edge_train.jsonl", "gt"),
        "grpo_q2_edge_random": (root / "results" / "qwen15gen_edge_train.jsonl", "random"),
    }
    data_path, mode = specs[name]
    # Defaults reproduce the original runs exactly (same arm name); other seeds get a distinct arm name.
    # A suffix (e.g. "_pragya") always gives a fresh arm name, so reruns never overwrite the originals.
    if suffix:
        arm = f"{name}_s{seed}{suffix}"
    else:
        arm = name if (seed == 0 and reward_seed == 42) else f"{name}_s{seed}"
    ckpt_dir = root / arm
    _train_grpo_arm(
        root, data_path, ckpt_dir, reward_mode=mode, seed=seed, reward_seed=reward_seed,
        max_steps=max_steps, num_iterations=num_iterations, epsilon=epsilon, mask_truncated=mask_truncated,
        grad_accum=grad_accum, gen_batch=gen_batch,
    )


def stage_drift(root: Path) -> None:
    """Compute per-layer relative Frobenius weight change ||W_ft - W_base||_F / ||W_base||_F."""
    import torch
    from transformers import AutoModelForCausalLM

    # fp32 load (see _save_weight_delta): a bf16 cast would quantize away most of the update.
    base = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32, low_cpu_mem_usage=True)
    base_sd = {k: v.detach().float().cpu() for k, v in base.state_dict().items()}
    del base
    gc.collect()

    arms = ["grpo_edge_v2", "grpo_uniform_v2", "grpo_uniform_filtered_v2", "grpo_edge_random_v2"]
    arms += sorted(p.name for p in root.glob("grpo_*_v2_s*") if (p / "config.json").exists())
    rows = []
    for name in arms:
        ckpt = root / name
        if not (ckpt / "config.json").exists():
            print(f"DRIFT_SKIP {name} missing", flush=True)
            continue
        tuned = AutoModelForCausalLM.from_pretrained(str(ckpt), dtype=torch.float32, low_cpu_mem_usage=True)
        tuned_sd = tuned.state_dict()
        diff2 = 0.0
        base2 = 0.0
        layers: dict[str, list[float]] = {}
        module_types: dict[str, list[float]] = {}
        for key, base_f in base_sd.items():
            tw = tuned_sd.get(key)
            if tw is None or tw.shape != base_f.shape:
                continue
            tuned_f = tw.detach().float().cpu()
            d2 = float((tuned_f - base_f).pow(2).sum().item())
            b2 = float(base_f.pow(2).sum().item())
            diff2 += d2
            base2 += b2
            layer = "embed_or_head"
            for part in key.split("."):
                if part.isdigit():
                    layer = part
                    break
            bucket = layers.setdefault(layer, [0.0, 0.0])
            bucket[0] += d2
            bucket[1] += b2
            mtype = "other"
            if "self_attn" in key:
                mtype = "attn"
            elif "mlp" in key:
                mtype = "mlp"
            mb = module_types.setdefault(mtype, [0.0, 0.0])
            mb[0] += d2
            mb[1] += b2
        rel = math.sqrt(diff2 / base2) if base2 > 0 else 0.0
        layer_rows = [
            {"layer": lyr, "relative_l2": math.sqrt(d / b) if b > 0 else 0.0}
            for lyr, (d, b) in layers.items()
        ]
        layer_rows.sort(key=lambda item: int(item["layer"]) if str(item["layer"]).isdigit() else 999)
        mod_rows = {k: (math.sqrt(d / b) if b > 0 else 0.0) for k, (d, b) in module_types.items()}
        rows.append({"arm": name, "relative_l2": rel, "by_module": mod_rows, "layers": layer_rows})
        print(f"DRIFT {name} relative_l2={rel:.6e} attn={mod_rows.get('attn',0):.6e} mlp={mod_rows.get('mlp',0):.6e}", flush=True)
        del tuned, tuned_sd
        gc.collect()

    out = root / "results" / "weight_drift.json"
    out.write_text(json.dumps(rows, indent=2) + "\n")
    print("DRIFT_DONE", flush=True)


def stage_boundary_fast(root: Path, model: str, tag: str, out_name: str) -> None:
    """Fast batched N=1024 boundary evaluation (batches 4 problems x 64 completions = 256 concurrent sequences)."""
    import torch
    from vllm import SamplingParams

    from col864_eval.data import load_math500
    from col864_eval.generate import STOP_TOKENS, append_record, load_done_ids, load_vllm
    from col864_eval.grade import grade_completion
    from col864_eval.prompts import render_prompt

    wanted = set(json.loads((root / "results" / "boundary_ids.json").read_text()))
    rows = [r for r in load_math500(root / "data" / "math500_test.jsonl") if r["unique_id"] in wanted]
    out_path = root / "results" / out_name
    done = load_done_ids(out_path)
    pending = [r for r in rows if r["unique_id"] not in done]
    print(f"BOUNDARY_FAST {tag} pending={len(pending)}/{len(rows)}", flush=True)
    if not pending:
        print(f"BOUNDARY_DONE {tag}", flush=True)
        return

    llm = load_vllm(model, seed=0, gpu_memory_utilization=0.90)
    n_chunks = N_BOUNDARY // CHUNK
    batch_problems = 4
    for b_start in range(0, len(pending), batch_problems):
        batch = pending[b_start : b_start + batch_problems]
        prompts = [render_prompt(r["problem"]) for r in batch]
        corrects = [0] * len(batch)
        firsts: list[str | None] = [None] * len(batch)
        for chunk in range(n_chunks):
            params = SamplingParams(
                n=CHUNK,
                temperature=0.7,
                top_p=0.95,
                max_tokens=3072,
                seed=chunk,
                stop=STOP_TOKENS,
            )
            outputs = llm.generate(prompts, params)
            for idx, (row, out) in enumerate(zip(batch, outputs)):
                for choice in out.outputs:
                    ok, _ = grade_completion(choice.text, row["answer"])
                    if ok:
                        corrects[idx] += 1
                        if firsts[idx] is None:
                            firsts[idx] = choice.text[:4000]
        for idx, row in enumerate(batch):
            append_record(
                out_path,
                {
                    "unique_id": row["unique_id"],
                    "model_tag": tag,
                    "n_samples": N_BOUNDARY,
                    "n_correct": corrects[idx],
                    "first_correct": firsts[idx],
                },
            )
            done_idx = b_start + idx + 1
            print(f"[{done_idx}/{len(pending)}] {tag} {row['unique_id']} correct={corrects[idx]}/{N_BOUNDARY}", flush=True)
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    print(f"BOUNDARY_DONE {tag}", flush=True)


def _with_max_tokens(params, n: int):
    p = params.clone()
    p.max_tokens = max(1, n)
    return p


def stage_eval150_fast(root: Path, model: str, tag: str, out_name: str) -> None:
    """Fast batched N=64 evaluation on the 150 stratified MATH-500 subset (batches 8 problems x 64 = 512 seqs)."""
    import os

    # top_p<1 makes vLLM pick FlashInfer's top-p sampler, which JIT-compiles with nvcc; PRAGYA compute
    # nodes have no CUDA toolkit on PATH. Use vLLM's PyTorch top-p sampler instead (same distribution).
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    import torch
    from vllm import SamplingParams

    from col864_eval.data import load_math500, stratified_subset
    from col864_eval.generate import STOP_TOKENS, append_record, grade_samples, load_done_ids, load_vllm
    from col864_eval.prompts import render_prompt

    # EVAL_DATA: problem file relative to the repo (default MATH-500; e.g. data/math_perturb_hard.jsonl)
    all_rows = load_math500(root / os.environ.get("EVAL_DATA", "data/math500_test.jsonl"))
    # N_PROBLEMS=500: the full MATH-500 (default: the 150-problem level-stratified subset used everywhere else)
    n_problems = int(os.environ.get("N_PROBLEMS", "150"))
    rows = all_rows if n_problems >= len(all_rows) else stratified_subset(all_rows, n_problems, seed=0)
    out_path = root / "results" / out_name
    done = load_done_ids(out_path)
    pending = [r for r in rows if r["unique_id"] not in done]
    print(f"EVAL150_FAST {tag} pending={len(pending)}/{len(rows)}", flush=True)
    if not pending:
        print(f"EVAL150_DONE {tag}", flush=True)
        return

    llm = load_vllm(model, seed=0, gpu_memory_utilization=0.90)
    # Decoding presets for the anti-degeneration control (env DECODE, default "plain" = original settings).
    # turnstop: stop on the template's chat-turn tokens. The base model's only EOS is <|endoftext|>, and vLLM
    # strips special tokens from the text, so the "<|im_end|>" stop *string* never matches.
    # tmpl: also stop if the model starts re-emitting the prompt's own instruction or a new speaker turn.
    turn_ids = [151644, 151645]  # <|im_start|>, <|im_end|>
    tmpl_strs = ["Please reason step by step", "\nHuman:", "\nUser:"]
    presets = {
        "plain": {},
        "turnstop": {"stop_token_ids": turn_ids},
        "turnstop_tmpl": {"stop_token_ids": turn_ids, "extra_stop": tmpl_strs},
        "rp105": {"repetition_penalty": 1.05},
        "rp110": {"repetition_penalty": 1.10},
        "turnstop_tmpl_rp105": {"stop_token_ids": turn_ids, "extra_stop": tmpl_strs, "repetition_penalty": 1.05},
        "turnstop_tmpl_rp110": {"stop_token_ids": turn_ids, "extra_stop": tmpl_strs, "repetition_penalty": 1.10},
    }
    decode = os.environ.get("DECODE", "plain")
    cfg = dict(presets[decode])
    stop = list(STOP_TOKENS) + cfg.pop("extra_stop", [])
    # TEMPLATE: prompt template (default qwen-boxed; "qwen25-math-cot" = Qwen default chat template used by
    # Shao et al., instruction in the system prompt). GREEDY=1: one temperature-0 sample (Shao et al.'s pass@1).
    template = os.environ.get("TEMPLATE", "qwen-boxed")
    if template in ("qwen-fewshot4", "olmo-fewshot4"):  # the Qwen repo stops "cot" prompts on a new "Question:" turn
        from col864_eval.prompts import FEWSHOT_STOP
        stop = stop + FEWSHOT_STOP
    if template.startswith("olmo-"):  # OLMo's chat tags are plain text: stop on a new turn
        from col864_eval.prompts import OLMO_STOP
        stop = stop + OLMO_STOP
    if os.environ.get("GREEDY"):
        params = SamplingParams(n=1, temperature=0.0, top_p=1.0, max_tokens=3072, seed=0, stop=stop, **cfg)
    else:
        params = SamplingParams(n=64, temperature=0.7, top_p=0.95, max_tokens=3072, seed=0, stop=stop, **cfg)
    print(f"DECODE {decode} template={template} greedy={bool(os.environ.get('GREEDY'))} stop={stop} {cfg}", flush=True)
    batch_size = 8
    for b_start in range(0, len(pending), batch_size):
        batch = pending[b_start : b_start + batch_size]
        prompts = [render_prompt(r["problem"], template) for r in batch]
        if template == "qwen-fewshot4":
            # 4-shot prompts are ~1,000 tokens and Qwen2.5-Math's context is 4,096 positions: cap each request's
            # new tokens at min(3072, 4096 - prompt length - 8) (prereg_template_sweep.md, Amendment 2).
            tok = llm.get_tokenizer()
            per = []
            for pr in prompts:
                room = 4096 - len(tok(pr).input_ids) - 8
                per.append(params.clone() if room >= 3072 else _with_max_tokens(params, room))
            outputs = llm.generate(prompts, per)
        else:
            outputs = llm.generate(prompts, params)
        for idx, (row, out) in enumerate(zip(batch, outputs)):
            samples = [ch.text for ch in out.outputs]
            graded = grade_samples(samples, row["answer"])
            n_corr = sum(1 for s in graded if s["correct"])
            # Full text for every sample (behaviour analysis needs an unbiased sample; the old compact format
            # kept text only for the first 4 + correct samples, which confounds behaviour with accuracy).
            compact_samples = []
            for s, ch in zip(graded, out.outputs):
                compact_samples.append({"text": s["text"], "pred": s["pred"], "correct": s["correct"],
                                        "n_tokens": len(ch.token_ids), "finish_reason": ch.finish_reason})
            append_record(
                out_path,
                {
                    "unique_id": row["unique_id"],
                    "level": row["level"],
                    "subject": row["subject"],
                    "answer": row["answer"],
                    "model": model,
                    "model_tag": tag,
                    "n_samples": len(compact_samples),
                    "n_correct": n_corr,
                    "decode": decode,
                    "template": template,
                    "samples": compact_samples,
                },
            )
            done_idx = b_start + idx + 1
            print(f"[{done_idx}/{len(pending)}] {tag} {row['unique_id']} correct={n_corr}/{len(compact_samples)}", flush=True)
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    print(f"EVAL150_DONE {tag}", flush=True)


def stage_crosscoder_edge(root: Path) -> None:
    """Layer-14 Sparse Crosscoder on Base vs Edge-GRPO (grpo_edge_v2), saving top activating token contexts."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from scripts.run_crosscoder import (
        BATCH,
        D_MODEL,
        L1_COEFF,
        LAYER,
        LR,
        MAX_LEN,
        MAX_TOKENS,
        N_LATENTS,
        STEPS,
        TOPK,
        delta_norm,
        normalize_crosscoder_decoders,
        summarize,
    )

    edge_ckpt = str(root / "grpo_edge_v2")
    edge_eval_path = root / "results" / "grpo_edge_v2_150.jsonl"
    if not edge_eval_path.exists():
        edge_eval_path = root / "results" / "grpo.jsonl"

    # Build text corpus from boundary + eval completions that have full text
    texts: list[dict] = []
    for src_name, path in (("base", root / "results" / "boundary_base.jsonl"), ("edge", root / "results" / "boundary_edge.jsonl")):
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r.get("first_correct"):
                        texts.append({"text": r["first_correct"], "unique_id": r["unique_id"], "source": src_name})
    if edge_eval_path.exists():
        for line in edge_eval_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                for s in r.get("samples", []):
                    if isinstance(s, dict) and s.get("text"):
                        texts.append({"text": s["text"], "unique_id": r["unique_id"], "source": "edge_150"})
                        if len(texts) >= 600:
                            break
            if len(texts) >= 600:
                break

    print(f"CROSSCODER_EDGE texts={len(texts)}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)

    def collect_acts(model_path: str, record_tokens: bool = False):
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, trust_remote_code=True).to("cuda")
        model.eval()
        kept_acts = []
        tok_meta = []
        total_toks = 0
        per_text = max(32, MAX_TOKENS // max(len(texts), 1))
        with torch.inference_mode():
            for item in texts:
                enc = tokenizer(item["text"], return_tensors="pt", truncation=True, max_length=MAX_LEN)
                input_ids = enc["input_ids"][0]
                take = min(per_text, input_ids.shape[0], MAX_TOKENS - total_toks)
                if take <= 0:
                    break
                enc_gpu = {k: v[:, :take].to("cuda") for k, v in enc.items()}
                hidden = model(**enc_gpu, output_hidden_states=True).hidden_states
                layer_act = hidden[LAYER + 1][0, :take].float().cpu()
                kept_acts.append(layer_act)
                if record_tokens:
                    ids_list = input_ids[:take].tolist()
                    for pos in range(take):
                        ctx_ids = ids_list[max(0, pos - 6) : min(take, pos + 3)]
                        tok_meta.append(
                            {
                                "uid": item["unique_id"],
                                "tok": tokenizer.decode([ids_list[pos]]),
                                "ctx": tokenizer.decode(ctx_ids),
                            }
                        )
                total_toks += take
        del model
        gc.collect()
        torch.cuda.empty_cache()
        return torch.cat(kept_acts, dim=0), tok_meta

    base_acts, tok_meta = collect_acts(BASE, record_tokens=True)
    rl_acts, _ = collect_acts(edge_ckpt, record_tokens=False)
    count = min(base_acts.shape[0], rl_acts.shape[0], len(tok_meta))
    base_acts = base_acts[:count]
    rl_acts = rl_acts[:count]
    tok_meta = tok_meta[:count]

    # Measure direct cosine similarity and relative activation L2 diff at Layer 14 before Standardization
    raw_diff_l2 = float((rl_acts - base_acts).norm() / base_acts.norm().clamp_min(1e-8))
    cos_sim = float(torch.nn.functional.cosine_similarity(base_acts, rl_acts, dim=-1).mean().item())
    print(f"LAYER14_RAW_DIFF tokens={count} rel_l2={raw_diff_l2:.6f} mean_cos={cos_sim:.6f}", flush=True)

    device = "cuda"
    base_mean, base_std = base_acts.mean(0), base_acts.std(0).clamp_min(1e-4)
    rl_mean, rl_std = rl_acts.mean(0), rl_acts.std(0).clamp_min(1e-4)
    b_norm = ((base_acts - base_mean) / base_std).to(device)
    r_norm = ((rl_acts - rl_mean) / rl_std).to(device)

    dec_base = torch.nn.Parameter(torch.randn(N_LATENTS, D_MODEL, device=device) * 0.01)
    dec_rl = torch.nn.Parameter(torch.randn(N_LATENTS, D_MODEL, device=device) * 0.01)
    enc_base = torch.nn.Parameter(dec_base.detach().clone())
    enc_rl = torch.nn.Parameter(dec_rl.detach().clone())
    bias = torch.nn.Parameter(torch.zeros(N_LATENTS, device=device))
    opt = torch.optim.Adam((dec_base, dec_rl, enc_base, enc_rl, bias), lr=LR)
    normalize_crosscoder_decoders(dec_base, dec_rl)

    losses = []
    for step in range(STEPS):
        pick = torch.randint(0, count, ( min(BATCH, count), ), device=device)
        b = b_norm[pick]
        r = r_norm[pick]
        pre = b @ enc_base.T + r @ enc_rl.T + bias
        values, index = torch.topk(pre, TOPK, dim=-1)
        features = torch.zeros_like(pre)
        features.scatter_(1, index, values.clamp_min(0))
        recon_b = features @ dec_base
        recon_r = features @ dec_rl
        mse = (recon_b - b).pow(2).sum(dim=-1).mean() + (recon_r - r).pow(2).sum(dim=-1).mean()
        penalty = (features * (dec_base.norm(dim=1) + dec_rl.norm(dim=1))).sum(dim=-1).mean()
        loss = mse + L1_COEFF * penalty
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        normalize_crosscoder_decoders(dec_base, dec_rl)
        if step % 250 == 0 or step + 1 == STEPS:
            losses.append(float(loss.item()))
            print(f"cc_edge step={step} loss={loss.item():.4f} mse={mse.item():.4f}", flush=True)

    with torch.no_grad():
        scores = delta_norm(dec_base, dec_rl).detach().float().cpu()
        # Also compute Minder et al. (2025) Latent-Scaled relative norm:
        # Weight each decoder norm by the RMS activation reconstruction contribution
        fired = torch.zeros(N_LATENTS, device=device)
        max_val = torch.zeros(N_LATENTS, device=device)
        max_tok_idx = torch.zeros(N_LATENTS, dtype=torch.long, device=device)
        for start in range(0, count, BATCH):
            b = b_norm[start : start + BATCH]
            r = r_norm[start : start + BATCH]
            pre = b @ enc_base.T + r @ enc_rl.T + bias
            vals, idx = torch.topk(pre, TOPK, dim=-1)
            vals = vals.clamp_min(0)
            fired.scatter_add_(0, idx.reshape(-1), (vals.reshape(-1) > 0).float())
            # Track top activating token per latent
            batch_Switch = torch.zeros_like(pre)
            batch_Switch.scatter_(1, idx, vals)
            b_max, b_arg = batch_Switch.max(dim=0)
            better = b_max > max_val
            max_val = torch.where(better, b_max, max_val)
            max_tok_idx = torch.where(better, b_arg + start, max_tok_idx)

    alive_mask = fired.cpu() > 0
    alive_scores = scores[alive_mask]
    summary = summarize(scores)
    alive_summary = summarize(alive_scores)
    summary.update(
        {
            "pair": "Base vs Edge-GRPO (grpo_edge_v2)",
            "final_loss": losses[-1],
            "tokens": count,
            "n_sequences": len(texts),
            "n_alive": int(alive_mask.sum().item()),
            "layer14_raw_rel_l2": raw_diff_l2,
            "layer14_mean_cosine": cos_sim,
            "alive_mean_delta": alive_summary["mean_delta"],
            "alive_frac_base_only": alive_summary["frac_base_only"],
            "alive_frac_shared": alive_summary["frac_shared"],
            "alive_frac_edge_only": alive_summary["frac_instruct_only"],
            "alive_histogram_counts": alive_summary["histogram_counts"],
        }
    )

    # Extract top Edge-leaning and Base-leaning alive features with token contexts
    max_tok_cpu = max_tok_idx.cpu().tolist()
    fired_cpu = fired.cpu().tolist()
    alive_indices = [i for i in range(N_LATENTS) if alive_mask[i] and fired_cpu[i] >= 5]
    alive_indices.sort(key=lambda i: float(scores[i]), reverse=True)
    top_edge_features = []
    for i in alive_indices[:15]:
        t_idx = max_tok_cpu[i]
        top_edge_features.append(
            {
                "latent": i,
                "delta_norm": round(float(scores[i]), 4),
                "fire_count": int(fired_cpu[i]),
                "top_token": tok_meta[t_idx],
            }
        )
    top_base_features = []
    for i in reversed(alive_indices[-15:]):
        t_idx = max_tok_cpu[i]
        top_base_features.append(
            {
                "latent": i,
                "delta_norm": round(float(scores[i]), 4),
                "fire_count": int(fired_cpu[i]),
                "top_token": tok_meta[t_idx],
            }
        )
    summary["top_edge_leaning_features"] = top_edge_features
    summary["top_base_leaning_features"] = top_base_features

    out_path = root / "results" / "crosscoder_edge_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print("CROSSCODER_EDGE_OK", flush=True)


def _run_child(root: Path, stage: str, extra: list[str] | None = None) -> None:
    extra = extra or []
    tag = "_".join([stage, *extra]).replace("/", "_")
    marker = _mark(root, tag)
    if marker.exists():
        print(f"SKIP {tag}", flush=True)
        return
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), str(root), stage, *extra]
    subprocess.check_call(cmd)
    marker.write_text("ok\n")


def stage_all(root: Path) -> None:
    # 1. Contamination probe on Base (all 500 problems)
    _run_child(root, "probe")
    # 2. Score pool (N=8) to construct sibling-free Uniform-Filtered (1..7/8)
    _run_child(root, "score-pool")
    # 3. Train all 4 controlled arms (logging zero-std group fraction & rewards)
    for arm in ("grpo_edge_v2", "grpo_uniform_v2", "grpo_uniform_filtered_v2", "grpo_edge_random_v2"):
        _run_child(root, "train-single", [arm])
    # 4. Compute per-layer weight drift across all 4 arms
    _run_child(root, "drift")
    # 5. The 150-problem N=64 curves are the comparison that matches the finished table.
    #    Run them before the longer N=1024 boundary passes.
    _run_child(
        root,
        "eval150-fast",
        [str(root / "grpo_edge_random_v2"), "edge_random_v2", "grpo_edge_random_v2_150.jsonl"],
    )
    _run_child(
        root,
        "eval150-fast",
        [str(root / "grpo_uniform_filtered_v2"), "uniform_filtered_v2", "grpo_uniform_filtered_v2_150.jsonl"],
    )
    _run_child(
        root,
        "eval150-fast",
        [str(root / "grpo_edge_v2"), "edge_v2", "grpo_edge_v2_150.jsonl"],
    )
    _run_child(
        root,
        "eval150-fast",
        [str(root / "grpo_uniform_v2"), "uniform_v2", "grpo_uniform_v2_150.jsonl"],
    )
    # 6. Complete N=1024 boundary evaluation for Uniform-GRPO (32 remaining) + new arms
    _run_child(root, "boundary-fast", [str(root / "grpo_uniform_v2"), "uniform", "boundary_uniform.jsonl"])
    _run_child(
        root,
        "boundary-fast",
        [str(root / "grpo_uniform_filtered_v2"), "uniform_filtered", "boundary_uniform_filtered.jsonl"],
    )
    _run_child(
        root,
        "boundary-fast",
        [str(root / "grpo_edge_random_v2"), "edge_random", "boundary_edge_random.jsonl"],
    )
    # 7. Layer-14 Sparse Crosscoder on the TRUE pure-RLVR pair: Base vs Edge-GRPO
    _run_child(root, "crosscoder-edge")
    print("NOV3_PIPELINE_DONE", flush=True)


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT_DEFAULT
    stage = sys.argv[2] if len(sys.argv) > 2 else "all"
    try:
        if stage == "all":
            stage_all(root)
        elif stage == "probe":
            stage_probe(root)
        elif stage == "score-pool":
            stage_score_pool(root)
        elif stage == "train-single":
            import argparse

            ap = argparse.ArgumentParser(prog="train-single")
            ap.add_argument("name")
            ap.add_argument("--seed", type=int, default=0)
            ap.add_argument("--reward-seed", type=int, default=42)
            ap.add_argument("--suffix", default="")
            ap.add_argument("--max-steps", type=int, default=None)
            ap.add_argument("--num-iterations", type=int, default=1)
            ap.add_argument("--epsilon", type=float, default=0.2)
            ap.add_argument("--mask-truncated", action="store_true")
            ap.add_argument("--grad-accum", type=int, default=1)
            ap.add_argument("--gen-batch", type=int, default=None)
            a = ap.parse_args(sys.argv[3:])
            stage_train_single(root, a.name, a.seed, a.reward_seed, a.suffix, a.max_steps, a.num_iterations, a.epsilon,
                               a.mask_truncated, a.grad_accum, a.gen_batch)
            # Stats, checkpoint and weight delta are all on disk; skip interpreter teardown (vLLM segfault).
            sys.stdout.flush(); sys.stderr.flush()
            os._exit(0)
        elif stage == "drift":
            stage_drift(root)
        elif stage == "boundary-fast":
            stage_boundary_fast(root, sys.argv[3], sys.argv[4], sys.argv[5])
        elif stage == "eval150-fast":
            stage_eval150_fast(root, sys.argv[3], sys.argv[4], sys.argv[5])
        elif stage == "crosscoder-edge":
            stage_crosscoder_edge(root)
        else:
            raise RuntimeError(f"unknown stage {stage}")
    except Exception:
        import traceback

        text = traceback.format_exc()
        print(text, flush=True)
        suffix = "_".join([stage] + sys.argv[3:4]).replace("/", "_")
        err = root / "results" / f"nov3_error_{suffix}.txt"
        err.parent.mkdir(parents=True, exist_ok=True)
        err.write_text(text)
        raise


if __name__ == "__main__":
    main()
