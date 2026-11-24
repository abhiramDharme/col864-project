#!/usr/bin/env python3
"""COL864 Phase D Workshop Pipeline.

Modular, resumable stages for Colab A100 High-RAM:
  - session-a: Answer-blind reward ladder (boxed_only, boxed+no_loop) + full 9,600-sample N=64 evals
  - session-b: Zero-training causal mechanistic suite (1D alpha-sweep, surgical block grafts, KL & L14 steering)
  - session-c: Contamination-free OOD stress test on MATH-Perturb (Simple & Hard, N=64)
  - session-d: 3-seed replication + remaining N=1024 boundary passes
  - all      : Runs session-a -> session-b -> session-c -> session-d sequentially with stage markers
"""
from __future__ import annotations

import gc
import inspect
import json
import math
import random
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT_DEFAULT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DEFAULT))

BASE = "Qwen/Qwen2.5-Math-1.5B"
INSTRUCT = "Qwen/Qwen2.5-Math-1.5B-Instruct"
N_BOUNDARY = 1024
CHUNK = 64


def is_loop(text: str, span: int = 20, repeats: int = 5) -> bool:
    toks = text.split()
    if len(toks) < span:
        return False
    counts: Counter[tuple[str, ...]] = Counter()
    for i in range(len(toks) - span + 1):
        key = tuple(toks[i : i + span])
        counts[key] += 1
        if counts[key] > repeats:
            return True
    return False


def _mark(root: Path, name: str) -> Path:
    path = root / "results" / "stages_phase_d" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def _grpo_config_seeded(
    output_dir: Path,
    length: int,
    seed: int = 0,
    max_steps: int = 200,
):
    from trl import GRPOConfig

    wanted = {
        "output_dir": str(output_dir),
        "max_steps": max_steps,
        "learning_rate": 1e-6,
        "beta": 0.01,
        "num_generations": 8,
        "temperature": 0.8,
        "max_completion_length": length,
        "per_device_train_batch_size": 8,
        "gradient_accumulation_steps": 1,
        "use_vllm": True,
        "vllm_mode": "colocate",
        "vllm_gpu_memory_utilization": 0.4,
        "vllm_enable_sleep_mode": True,
        "remove_unused_columns": False,
        "bf16": True,
        "logging_steps": 5,
        "save_steps": max_steps,
        "report_to": "none",
        "seed": seed,
    }
    allowed = set(inspect.signature(GRPOConfig.__init__).parameters)
    kept = {k: v for k, v in wanted.items() if k in allowed}
    return GRPOConfig(**kept)


def _latest_weight_checkpoint(root: Path, arm: str) -> tuple[Path | None, int]:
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


def _resolve_model_dir(root: Path, name: str) -> str:
    direct = root / name
    if (direct / "config.json").exists():
        return str(direct)
    ckpt, step = _latest_weight_checkpoint(root, name)
    if ckpt is not None and step >= 200:
        return str(ckpt)
    res_ckpt = root / "results" / "resume" / name / "step_0200"
    if (res_ckpt / "config.json").exists():
        return str(res_ckpt)
    return str(direct)


def _train_grpo_arm(
    root: Path,
    data_path: Path,
    output_dir: Path,
    reward_mode: str,
    seed: int = 0,
) -> dict:
    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer, TrainerCallback
    from trl import GRPOTrainer

    from col864_eval.grade import extract_boxed, grade_completion
    from col864_eval.prompts import render_prompt
    from scripts.run_grpo import MAX_STEPS, _completion_text

    arm_name = output_dir.name
    resume_path, done_steps = _latest_weight_checkpoint(root, arm_name)
    if done_steps >= MAX_STEPS and (output_dir / "config.json").exists():
        print(f"TRAIN_SKIP {arm_name} already at step {done_steps}", flush=True)
        stats_path = root / "results" / f"train_stats_{arm_name}.json"
        if stats_path.exists():
            return json.loads(stats_path.read_text())
        return {"arm": arm_name, "reward_mode": reward_mode, "resumed_from": done_steps}

    remaining = MAX_STEPS - done_steps
    model_name = str(resume_path) if resume_path is not None and done_steps > 0 else BASE
    print(
        f"TRAIN_ARM dir={arm_name} mode={reward_mode} seed={seed} resume_step={done_steps} remaining={remaining}",
        flush=True,
    )

    rows = [json.loads(line) for line in data_path.read_text().splitlines() if line.strip()]
    data = Dataset.from_list([{"prompt": render_prompt(r["problem"]), "answer": r["answer"]} for r in rows])

    rng = random.Random(42 + seed)
    step_stats = {
        "calls": 0,
        "zero_std_groups": 0,
        "gt_reward_sum": 0.0,
        "train_reward_sum": 0.0,
        "loop_sum": 0,
        "boxed_sum": 0,
        "n_completions": 0,
    }

    def reward_func(completions, answer, **kwargs):
        gt_flags = []
        loop_flags = []
        boxed_flags = []
        for comp, gold in zip(completions, answer):
            txt = _completion_text(comp)
            ok, _ = grade_completion(txt, gold)
            lp = is_loop(txt)
            bx = extract_boxed(txt) is not None
            gt_flags.append(1.0 if ok else 0.0)
            loop_flags.append(1 if lp else 0)
            boxed_flags.append(1 if bx else 0)

        if reward_mode == "gt":
            rewards = gt_flags
        elif reward_mode == "random":
            rewards = [1.0 if rng.random() < 0.5 else 0.0 for _ in gt_flags]
        elif reward_mode == "boxed_only":
            rewards = [1.0 if bx else 0.0 for bx in boxed_flags]
        elif reward_mode == "hygiene":
            rewards = [1.0 if (bx and not lp) else 0.0 for bx, lp in zip(boxed_flags, loop_flags)]
        else:
            raise ValueError(f"unknown reward_mode {reward_mode}")

        for start in range(0, len(rewards), 8):
            grp = rewards[start : start + 8]
            step_stats["calls"] += 1
            if len(set(grp)) <= 1:
                step_stats["zero_std_groups"] += 1
        step_stats["gt_reward_sum"] += sum(gt_flags)
        step_stats["train_reward_sum"] += sum(rewards)
        step_stats["loop_sum"] += sum(loop_flags)
        step_stats["boxed_sum"] += sum(boxed_flags)
        step_stats["n_completions"] += len(rewards)
        return rewards

    class _WeightCheckpoint(TrainerCallback):
        def __init__(self, arm: str, offset: int) -> None:
            self.arm = arm
            self.offset = offset
            self.tokenizer = None

        def on_step_end(self, args, state, control, **kwargs):
            step = self.offset + int(state.global_step)
            live = root / "results" / "live_step.txt"
            live.parent.mkdir(parents=True, exist_ok=True)
            live.write_text(f"{self.arm} {step}\n")
            if step <= 0 or (step % 40 != 0 and step < MAX_STEPS):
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
    callback = _WeightCheckpoint(arm_name, done_steps)
    while True:
        try:
            trainer = GRPOTrainer(
                model=model_name,
                reward_funcs=reward_func,
                args=_grpo_config_seeded(output_dir, length, seed=seed, max_steps=remaining),
                train_dataset=data,
                callbacks=[callback],
            )
            trainer.train()
            trainer.save_model(str(output_dir))
            final = root / "ckpts" / arm_name / "step_0200"
            if not (final / "DONE").exists():
                final.mkdir(parents=True, exist_ok=True)
                trainer.model.save_pretrained(final, safe_serialization=True)
                AutoTokenizer.from_pretrained(BASE, trust_remote_code=True).save_pretrained(final)
                (final / "DONE").write_text("200\n")
                (final.parent / "latest.txt").write_text(f"200\n{final}\n")
                print(f"CHECKPOINT_READY {arm_name} step=200 path={final}", flush=True)
            log_history = list(getattr(trainer.state, "log_history", []))
            del trainer
            gc.collect()
            torch.cuda.empty_cache()
            break
        except torch.cuda.OutOfMemoryError:
            if length <= 256:
                raise
            length //= 2
            print(f"GRPO OOM, retrying max_completion_length={length}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()

    n_comp = max(1, step_stats["n_completions"])
    info = {
        "arm": arm_name,
        "reward_mode": reward_mode,
        "seed": seed,
        "n_train_rows": len(rows),
        "groups_total": step_stats["calls"],
        "zero_std_groups": step_stats["zero_std_groups"],
        "frac_zero_std_groups": round(step_stats["zero_std_groups"] / max(1, step_stats["calls"]), 4),
        "mean_gt_accuracy_during_train": round(step_stats["gt_reward_sum"] / n_comp, 4),
        "mean_train_reward": round(step_stats["train_reward_sum"] / n_comp, 4),
        "mean_loop_rate_during_train": round(step_stats["loop_sum"] / n_comp, 4),
        "mean_boxed_rate_during_train": round(step_stats["boxed_sum"] / n_comp, 4),
        "resumed_from": done_steps,
        "log_history": log_history,
    }
    stats_path = root / "results" / f"train_stats_{arm_name}.json"
    stats_path.write_text(json.dumps(info, indent=2) + "\n")
    print(
        f"TRAIN_DONE {arm_name} frac_zero_std={info['frac_zero_std_groups']} "
        f"gt_acc={info['mean_gt_accuracy_during_train']} loop={info['mean_loop_rate_during_train']}",
        flush=True,
    )
    return info


def _load_eval_rows(root: Path, dataset_name: str, limit: int = 150) -> list[dict]:
    from col864_eval.data import load_math500, stratified_subset

    if dataset_name == "math500":
        return stratified_subset(load_math500(root / "data" / "math500_test.jsonl"), limit, seed=0)
    if dataset_name in {"perturb_simple", "perturb_hard"}:
        fn = "math_perturb_simple.jsonl" if dataset_name == "perturb_simple" else "math_perturb_hard.jsonl"
        raw = [json.loads(l) for l in (root / "data" / fn).read_text().splitlines() if l.strip()]
        rows = [
            {
                "unique_id": f"{dataset_name}/{r['problem_id']}",
                "problem": r["problem"],
                "answer": str(r["answer"]),
                "subject": r.get("type", ""),
                "level": 5,
            }
            for r in raw
        ]
        rng = random.Random(0)
        rng.shuffle(rows)
        if 0 < limit < len(rows):
            rows = rows[:limit]
        rows.sort(key=lambda x: x["unique_id"])
        return rows
    raise ValueError(f"unknown dataset_name {dataset_name}")


def _update_summary_file(root: Path, tag: str, out_path: Path, dataset_name: str) -> None:
    rows = [json.loads(l) for l in out_path.read_text().splitlines() if l.strip()]
    if not rows:
        return
    n_probs = len(rows)
    p1 = sum(_pass_at_k(64, r["n_correct"], 1) for r in rows) / n_probs
    p16 = sum(_pass_at_k(64, r["n_correct"], 16) for r in rows) / n_probs
    p64 = sum(_pass_at_k(64, r["n_correct"], 64) for r in rows) / n_probs
    unsolved = sum(1 for r in rows if r["n_correct"] == 0)

    n_tot = 0
    n_loop = 0
    n_boxed = 0
    n_wait = 0
    n_noloop_corr = 0
    word_sum = 0
    for r in rows:
        for s in r["samples"]:
            n_tot += 1
            lp = bool(s.get("is_loop", False))
            n_loop += int(lp)
            n_boxed += int(bool(s.get("has_boxed", False)))
            n_wait += int(bool(s.get("has_wait", False)))
            word_sum += int(s.get("word_len", 0))
            if not lp and s.get("correct"):
                n_noloop_corr += 1
    nl = max(1, n_tot - n_loop)
    summary = {
        "tag": tag,
        "dataset": dataset_name,
        "n_problems": n_probs,
        "n_samples_total": n_tot,
        "pass_1": round(p1, 4),
        "pass_16": round(p16, 4),
        "pass_64": round(p64, 4),
        "unsolved": unsolved,
        "loop_rate": round(n_loop / max(1, n_tot), 4),
        "noloop_acc": round(n_noloop_corr / nl, 4),
        "boxed_rate": round(n_boxed / max(1, n_tot), 4),
        "wait_frac": round(n_wait / max(1, n_tot), 4),
        "mean_words": round(word_sum / max(1, n_tot), 1),
    }
    sum_path = root / "results" / "phase_d_eval_summaries.json"
    existing = {}
    if sum_path.exists():
        existing = json.loads(sum_path.read_text())
    existing[f"{dataset_name}::{tag}"] = summary
    sum_path.write_text(json.dumps(existing, indent=2) + "\n")
    print("EVAL_SUMMARY", json.dumps(summary), flush=True)


def stage_eval_full(root: Path, model: str, tag: str, out_name: str, dataset_name: str = "math500") -> None:
    import torch
    from vllm import SamplingParams

    from col864_eval.generate import STOP_TOKENS, append_record, load_done_ids, load_vllm
    from col864_eval.grade import grade_completion
    from col864_eval.prompts import render_prompt

    rows = _load_eval_rows(root, dataset_name, limit=150)
    out_path = root / "results" / out_name
    done = load_done_ids(out_path)
    pending = [r for r in rows if r["unique_id"] not in done]
    print(f"EVAL_FULL {dataset_name}::{tag} pending={len(pending)}/{len(rows)} model={model}", flush=True)
    if pending:
        llm = load_vllm(model, seed=0, gpu_memory_utilization=0.90)
        params = SamplingParams(n=64, temperature=0.7, top_p=0.95, max_tokens=3072, seed=0, stop=STOP_TOKENS)
        batch_size = 8
        for b_start in range(0, len(pending), batch_size):
            batch = pending[b_start : b_start + batch_size]
            prompts = [render_prompt(r["problem"]) for r in batch]
            outputs = llm.generate(prompts, params)
            for idx, (row, out) in enumerate(zip(batch, outputs)):
                compact = []
                n_corr = 0
                for s_idx, ch in enumerate(out.outputs):
                    txt = ch.text
                    ok, pred = grade_completion(txt, row["answer"])
                    n_corr += int(bool(ok))
                    lp = is_loop(txt)
                    bx = pred is not None and str(pred).strip() != ""
                    rec_s = {
                        "pred": pred,
                        "correct": bool(ok),
                        "is_loop": lp,
                        "has_boxed": bx,
                        "word_len": len(txt.split()),
                        "has_wait": "Wait" in txt,
                    }
                    if s_idx < 2 or ok:
                        rec_s["text"] = txt[:4000]
                    compact.append(rec_s)
                append_record(
                    out_path,
                    {
                        "unique_id": row["unique_id"],
                        "level": row["level"],
                        "subject": row["subject"],
                        "answer": row["answer"],
                        "model": model,
                        "model_tag": tag,
                        "n_samples": 64,
                        "n_correct": n_corr,
                        "samples": compact,
                    },
                )
            print(f"[{min(b_start + batch_size, len(pending))}/{len(pending)}] {dataset_name}::{tag}", flush=True)
        del llm
        gc.collect()
        torch.cuda.empty_cache()

    _update_summary_file(root, tag, out_path, dataset_name)
    print(f"EVAL_FULL_DONE {dataset_name}::{tag}", flush=True)


def _ensure_arm_trained(root: Path, arm_name: str, data_file: str, mode: str, seed: int = 0) -> str:
    resolved = _resolve_model_dir(root, arm_name)
    if (Path(resolved) / "config.json").exists():
        return resolved
    _train_grpo_arm(root, root / "results" / data_file, root / arm_name, reward_mode=mode, seed=seed)
    return _resolve_model_dir(root, arm_name)


def stage_session_a(root: Path) -> None:
    # 1. Train the two new answer-blind arms on exact 221 edge_train_v2.jsonl prompts
    _run_child(root, "train-arm", ["grpo_edge_boxed_v2", "edge_train_v2.jsonl", "boxed_only", "0"])
    _run_child(root, "train-arm", ["grpo_edge_hygiene_v2", "edge_train_v2.jsonl", "hygiene", "0"])

    # 2. Ensure core comparison arms exist (uses uploaded checkpoints if present, else fast 20m train)
    _run_child(root, "train-arm", ["grpo_edge_v2", "edge_train_v2.jsonl", "gt", "0"])
    _run_child(root, "train-arm", ["grpo_uniform_filtered_v2", "uniform_filtered_v2.jsonl", "gt", "0"])
    _run_child(root, "train-arm", ["grpo_edge_random_v2", "edge_train_v2.jsonl", "random", "0"])

    # 3. Full 9,600-sample N=64 eval150 across all 5 rungs (+ Base reference)
    for arm_name, tag, out_fn in [
        ("grpo_edge_boxed_v2", "edge_boxed_v2", "phase_d_eval150_edge_boxed_v2.jsonl"),
        ("grpo_edge_hygiene_v2", "edge_hygiene_v2", "phase_d_eval150_edge_hygiene_v2.jsonl"),
        ("grpo_edge_v2", "edge_v2_full", "phase_d_eval150_edge_v2.jsonl"),
        ("grpo_uniform_filtered_v2", "uniform_filtered_v2_full", "phase_d_eval150_uniform_filtered_v2.jsonl"),
        ("grpo_edge_random_v2", "edge_random_v2_full", "phase_d_eval150_edge_random_v2.jsonl"),
    ]:
        _run_child(root, "eval-full", [arm_name, tag, out_fn, "math500"])
    print("SESSION_A_DONE", flush=True)


def _build_merged_checkpoint(base_id: str, edge_dir: str, tmp_dir: Path, mode: str, alpha: float = 1.0) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    base_m = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    edge_m = AutoModelForCausalLM.from_pretrained(edge_dir, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    b_sd = base_m.state_dict()
    e_sd = edge_m.state_dict()

    with torch.no_grad():
        for k, b_w in b_sd.items():
            e_w = e_sd.get(k)
            if e_w is None or e_w.shape != b_w.shape:
                continue
            if mode == "alpha":
                merged = b_w.float() + alpha * (e_w.float() - b_w.float())
                b_w.copy_(merged.to(b_w.dtype))
            elif mode == "graft_interface":
                is_iface = (
                    "embed_tokens" in k
                    or "lm_head" in k
                    or any(f"layers.{i}." in k for i in range(5))
                )
                if is_iface:
                    b_w.copy_(e_w)
            elif mode == "graft_core":
                is_core = any(f"layers.{i}." in k for i in range(5, 28))
                if is_core:
                    b_w.copy_(e_w)
            elif mode == "graft_mlp":
                if ".mlp." in k:
                    b_w.copy_(e_w)
            elif mode == "graft_attn":
                if ".self_attn." in k:
                    b_w.copy_(e_w)
            else:
                raise ValueError(f"unknown merge mode {mode}")

    base_m.save_pretrained(tmp_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(base_id, trust_remote_code=True).save_pretrained(tmp_dir)
    del base_m, edge_m, b_sd, e_sd
    gc.collect()


def stage_alpha_and_graft(root: Path, spec: str) -> None:
    edge_dir = _ensure_arm_trained(root, "grpo_edge_v2", "edge_train_v2.jsonl", "gt", 0)
    hyg_dir = _ensure_arm_trained(root, "grpo_edge_hygiene_v2", "edge_train_v2.jsonl", "hygiene", 0)
    tmp_dir = Path("/content/tmp_merged_ckpt")

    if spec.startswith("edge_alpha_"):
        alpha = float(spec.split("_")[-1])
        _build_merged_checkpoint(BASE, edge_dir, tmp_dir, "alpha", alpha=alpha)
        stage_eval_full(root, str(tmp_dir), spec, f"phase_d_eval150_{spec}.jsonl", "math500")
    elif spec == "hygiene_alpha_2.0":
        _build_merged_checkpoint(BASE, hyg_dir, tmp_dir, "alpha", alpha=2.0)
        stage_eval_full(root, str(tmp_dir), spec, f"phase_d_eval150_{spec}.jsonl", "math500")
    elif spec in {"graft_interface", "graft_core", "graft_mlp", "graft_attn"}:
        _build_merged_checkpoint(BASE, edge_dir, tmp_dir, spec, alpha=1.0)
        stage_eval_full(root, str(tmp_dir), spec, f"phase_d_eval150_{spec}.jsonl", "math500")
    else:
        raise ValueError(f"unknown spec {spec}")

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)


def stage_kl_and_steering(root: Path) -> None:
    """Paired token-level KL bifurcation & Layer-14 contrastive residual steering."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from col864_eval.grade import grade_completion
    from col864_eval.prompts import render_prompt

    edge_dir = _ensure_arm_trained(root, "grpo_edge_v2", "edge_train_v2.jsonl", "gt", 0)
    hyg_dir = _ensure_arm_trained(root, "grpo_edge_hygiene_v2", "edge_train_v2.jsonl", "hygiene", 0)

    probe_path = root / "data" / "base_probe_400.jsonl"
    probe_rows = [json.loads(l) for l in probe_path.read_text().splitlines() if l.strip()]
    tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    # Pre-tokenize 400 rollouts and locate loop-onset token indices
    encoded_items = []
    for r in probe_rows:
        prompt = render_prompt(r["problem"])
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        words = r["text"].split()
        if r["is_loop"] and r["first_repeat_word"] > 0:
            pre_txt = " ".join(words[: r["first_repeat_word"]])
            pre_len = len(tok(pre_txt, add_special_tokens=False)["input_ids"])
        else:
            pre_len = None
        c_ids = tok(r["text"], add_special_tokens=False)["input_ids"][:1024]
        full_ids = (p_ids + c_ids)[:2048]
        p_len = len(p_ids)
        onset_tok = (p_len + pre_len) if pre_len is not None else None
        encoded_items.append(
            {
                "ids": torch.tensor(full_ids, dtype=torch.long),
                "p_len": p_len,
                "is_loop": bool(r["is_loop"]),
                "onset_tok": min(onset_tok, len(full_ids) - 1) if onset_tok is not None else None,
            }
        )

    def collect_logprobs_and_l14(model_path: str):
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, trust_remote_code=True).to("cuda")
        model.eval()
        all_logits_top = []
        loop_l14 = []
        clean_l14 = []
        with torch.inference_mode():
            for item in encoded_items:
                inp = item["ids"].unsqueeze(0).to("cuda")
                out = model(inp, output_hidden_states=True)
                # Shift logits to align with completion tokens
                comp_logits = out.logits[0, item["p_len"] - 1 : -1].float().cpu()
                all_logits_top.append(comp_logits)
                h14 = out.hidden_states[15][0].float().cpu()  # layer 14 output (0=emb, 1..28=layers)
                if item["is_loop"] and item["onset_tok"] is not None:
                    s = max(item["p_len"], item["onset_tok"] - 32)
                    e = max(s + 1, item["onset_tok"])
                    loop_l14.append(h14[s:e].mean(dim=0))
                elif not item["is_loop"]:
                    s = item["p_len"]
                    e = min(h14.shape[0], s + 64)
                    if e > s:
                        clean_l14.append(h14[s:e].mean(dim=0))
        del model
        gc.collect()
        torch.cuda.empty_cache()
        return all_logits_top, torch.stack(loop_l14), torch.stack(clean_l14)

    base_logits, base_loop_h14, base_clean_h14 = collect_logprobs_and_l14(BASE)
    hyg_logits, hyg_loop_h14, hyg_clean_h14 = collect_logprobs_and_l14(hyg_dir)
    edge_logits, edge_loop_h14, edge_clean_h14 = collect_logprobs_and_l14(edge_dir)

    # Compute token-level KL(p_edge || p_base) & KL(p_hyg || p_base) across regions
    kl_stats = {
        "edge_vs_base": {"pre_loop": [], "in_loop": [], "clean": []},
        "hyg_vs_base": {"pre_loop": [], "in_loop": [], "clean": []},
    }
    for item, bl, hl, el in zip(encoded_items, base_logits, hyg_logits, edge_logits):
        pb = F.softmax(bl, dim=-1).clamp_min(1e-8)
        ph = F.softmax(hl, dim=-1).clamp_min(1e-8)
        pe = F.softmax(el, dim=-1).clamp_min(1e-8)
        kl_e = (pe * (pe.log() - pb.log())).sum(dim=-1)
        kl_h = (ph * (ph.log() - pb.log())).sum(dim=-1)
        if item["is_loop"] and item["onset_tok"] is not None:
            rel_onset = max(1, item["onset_tok"] - item["p_len"])
            kl_stats["edge_vs_base"]["pre_loop"].append(float(kl_e[:rel_onset].mean()))
            kl_stats["hyg_vs_base"]["pre_loop"].append(float(kl_h[:rel_onset].mean()))
            if rel_onset < len(kl_e):
                kl_stats["edge_vs_base"]["in_loop"].append(float(kl_e[rel_onset:].mean()))
                kl_stats["hyg_vs_base"]["in_loop"].append(float(kl_h[rel_onset:].mean()))
        else:
            kl_stats["edge_vs_base"]["clean"].append(float(kl_e.mean()))
            kl_stats["hyg_vs_base"]["clean"].append(float(kl_h.mean()))

    kl_summary = {
        pair: {reg: round(sum(vals) / max(1, len(vals)), 6) for reg, vals in regs.items()}
        for pair, regs in kl_stats.items()
    }
    del base_logits, hyg_logits, edge_logits
    gc.collect()

    # Contrastive Layer-14 residual difference vectors at loop-onset prefixes
    dh_edge_loop = (edge_loop_h14 - base_loop_h14).mean(dim=0)
    dh_hyg_loop = (hyg_loop_h14 - base_loop_h14).mean(dim=0)
    cos_edge_hyg = float(F.cosine_similarity(dh_edge_loop.unsqueeze(0), dh_hyg_loop.unsqueeze(0)).item())

    # Also test causal inference-time steering on Base across the 50 highest-looping problems (N=8 each = 400 gens/cond)
    high_ids = set(json.loads((root / "data" / "high_loop_50_ids.json").read_text()))
    from col864_eval.data import load_math500

    steer_rows = [r for r in load_math500(root / "data" / "math500_test.jsonl") if r["unique_id"] in high_ids]
    base_m = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, trust_remote_code=True).to("cuda")
    base_m.eval()

    rng_g = torch.Generator().manual_seed(0)
    rand_dir = torch.randn(dh_edge_loop.shape, generator=rng_g)
    rand_dir = rand_dir * (dh_edge_loop.norm() / rand_dir.norm().clamp_min(1e-8))

    steering_results = {}
    conditions = [
        ("base_unsteered", None, 0.0),
        ("steer_edge_l14_g1", dh_edge_loop, 1.0),
        ("steer_edge_l14_g3", dh_edge_loop, 3.0),
        ("steer_hyg_l14_g3", dh_hyg_loop, 3.0),
        ("steer_random_g3", rand_dir, 3.0),
    ]

    for cond_name, vec, gamma in conditions:
        handle = None
        if vec is not None and gamma != 0.0:
            v_gpu = (vec * gamma).to(device="cuda", dtype=torch.bfloat16)

            def _hook(module, inputs, output):
                if isinstance(output, tuple):
                    return (output[0] + v_gpu,) + output[1:]
                return output + v_gpu

            handle = base_m.model.layers[14].register_forward_hook(_hook)

        n_tot = 0
        n_loop = 0
        n_corr = 0
        n_boxed = 0
        torch.manual_seed(0)
        for start in range(0, len(steer_rows), 10):
            batch = steer_rows[start : start + 10]
            prompts = [render_prompt(r["problem"]) for r in batch]
            tok.padding_side = "left"
            enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
            p_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                gen = base_m.generate(
                    **enc,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.95,
                    max_new_tokens=1536,
                    num_return_sequences=4,
                    pad_token_id=tok.pad_token_id,
                )
            for idx, r in enumerate(batch):
                for j in range(4):
                    seq = gen[idx * 4 + j, p_len:]
                    txt = tok.decode(seq, skip_special_tokens=True)
                    ok, pred = grade_completion(txt, r["answer"])
                    n_tot += 1
                    n_loop += int(is_loop(txt))
                    n_corr += int(bool(ok))
                    n_boxed += int(pred is not None and str(pred).strip() != "")
        if handle is not None:
            handle.remove()
        steering_results[cond_name] = {
            "n_samples": n_tot,
            "loop_rate": round(n_loop / max(1, n_tot), 4),
            "boxed_rate": round(n_boxed / max(1, n_tot), 4),
            "acc": round(n_corr / max(1, n_tot), 4),
        }
        print("STEER", cond_name, steering_results[cond_name], flush=True)

    del base_m
    gc.collect()
    torch.cuda.empty_cache()

    out = {
        "kl_summary": kl_summary,
        "l14_dh_edge_norm": round(float(dh_edge_loop.norm()), 4),
        "l14_dh_hyg_norm": round(float(dh_hyg_loop.norm()), 4),
        "l14_cos_edge_vs_hyg": round(cos_edge_hyg, 4),
        "steering_50_high_loop": steering_results,
    }
    (root / "results" / "phase_d_kl_steering.json").write_text(json.dumps(out, indent=2) + "\n")
    print("KL_STEERING_DONE", flush=True)


def stage_session_b(root: Path) -> None:
    for spec in [
        "edge_alpha_0.5",
        "edge_alpha_1.5",
        "edge_alpha_2.0",
        "edge_alpha_3.0",
        "hygiene_alpha_2.0",
        "graft_interface",
        "graft_core",
        "graft_mlp",
        "graft_attn",
    ]:
        _run_child(root, "alpha-graft", [spec])
    _run_child(root, "kl-steering")
    print("SESSION_B_DONE", flush=True)


def stage_session_c(root: Path) -> None:
    _ensure_arm_trained(root, "grpo_edge_v2", "edge_train_v2.jsonl", "gt", 0)
    _ensure_arm_trained(root, "grpo_uniform_filtered_v2", "uniform_filtered_v2.jsonl", "gt", 0)
    _ensure_arm_trained(root, "grpo_edge_random_v2", "edge_train_v2.jsonl", "random", 0)
    _ensure_arm_trained(root, "grpo_edge_hygiene_v2", "edge_train_v2.jsonl", "hygiene", 0)

    models = [
        (BASE, "base"),
        ("grpo_edge_random_v2", "edge_random_v2"),
        ("grpo_edge_hygiene_v2", "edge_hygiene_v2"),
        ("grpo_uniform_filtered_v2", "uniform_filtered_v2"),
        ("grpo_edge_v2", "edge_v2"),
        (INSTRUCT, "instruct"),
    ]
    for ds in ("perturb_simple", "perturb_hard"):
        for model_ref, tag in models:
            _run_child(root, "eval-full", [model_ref, tag, f"phase_d_{ds}_{tag}.jsonl", ds])
    print("SESSION_C_DONE", flush=True)


def stage_session_d(root: Path) -> None:
    # 1. Multi-seed replication (seeds 1 and 2) on the core triad
    for seed in (1, 2):
        for prefix, data_fn, mode in [
            ("grpo_edge", "edge_train_v2.jsonl", "gt"),
            ("grpo_uniform_filtered", "uniform_filtered_v2.jsonl", "gt"),
            ("grpo_edge_hygiene", "edge_train_v2.jsonl", "hygiene"),
        ]:
            arm = f"{prefix}_s{seed}"
            _run_child(root, "train-arm", [arm, data_fn, mode, str(seed)])
            _run_child(root, "eval-full", [arm, arm, f"phase_d_eval150_{arm}.jsonl", "math500"])

    # 2. Finish remaining N=1024 boundary passes
    from scripts.phase_bc_nov3 import stage_boundary_fast

    for arm, tag, out_fn in [
        ("grpo_uniform_filtered_v2", "uniform_filtered", "boundary_uniform_filtered.jsonl"),
        ("grpo_edge_random_v2", "edge_random", "boundary_edge_random.jsonl"),
        ("grpo_edge_hygiene_v2", "edge_hygiene", "boundary_edge_hygiene.jsonl"),
    ]:
        _run_child(root, "boundary-fast", [_resolve_model_dir(root, arm), tag, out_fn])
    print("SESSION_D_DONE", flush=True)


def _run_child(root: Path, stage: str, extra: list[str] | None = None) -> None:
    extra = extra or []
    tag = "_".join([stage, *extra]).replace("/", "_").replace(":", "_")
    marker = _mark(root, tag)
    if marker.exists():
        print(f"SKIP {tag}", flush=True)
        return
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), str(root), stage, *extra]
    subprocess.check_call(cmd)
    marker.write_text("ok\n")


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT_DEFAULT
    stage = sys.argv[2] if len(sys.argv) > 2 else "all"
    try:
        if stage == "all":
            stage_session_a(root)
            stage_session_b(root)
            stage_session_c(root)
            stage_session_d(root)
            print("PHASE_D_ALL_DONE", flush=True)
        elif stage == "session-a":
            stage_session_a(root)
        elif stage == "session-b":
            stage_session_b(root)
        elif stage == "session-c":
            stage_session_c(root)
        elif stage == "session-d":
            stage_session_d(root)
        elif stage == "train-arm":
            arm, data_fn, mode, seed_s = sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6]
            _ensure_arm_trained(root, arm, data_fn, mode, int(seed_s))
        elif stage == "eval-full":
            m_ref, tag, out_fn, ds = sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6]
            model_path = m_ref if "/" in m_ref else _resolve_model_dir(root, m_ref)
            stage_eval_full(root, model_path, tag, out_fn, ds)
        elif stage == "alpha-graft":
            stage_alpha_and_graft(root, sys.argv[3])
        elif stage == "kl-steering":
            stage_kl_and_steering(root)
        elif stage == "boundary-fast":
            from scripts.phase_bc_nov3 import stage_boundary_fast

            stage_boundary_fast(root, sys.argv[3], sys.argv[4], sys.argv[5])
        else:
            raise RuntimeError(f"unknown stage {stage}")
    except Exception:
        import traceback

        text = traceback.format_exc()
        print(text, flush=True)
        err = root / "results" / "phase_d_error.txt"
        err.parent.mkdir(parents=True, exist_ok=True)
        err.write_text(text)
        raise


if __name__ == "__main__":
    main()
