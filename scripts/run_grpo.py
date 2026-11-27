#!/usr/bin/env python3
"""Edge-of-competence GRPO on Qwen2.5-Math-1.5B.

Samples N=8 on a MATH training slice, keeps problems with 1 to 3 correct
answers, trains GRPO, then re-evaluates the same 150 MATH-500 problems.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from col864_eval.generate import run_eval
from col864_eval.grade import grade_completion
from col864_eval.prompts import render_prompt
from col864_eval.data import load_math500, stratified_subset

BASE = os.environ.get("COL864_BASE", "Qwen/Qwen2.5-Math-1.5B")  # override for the second model family (Amendment 3)
N_POOL = 1000
N_FILTER = 8
SEED = 0
MAX_STEPS = int(__import__("os").environ.get("COL864_MAX_STEPS", "200"))  # override only for smoke tests
PASSK = 4
GENERATIONS = 8


def filter_edge(pool_path: Path, out_path: Path) -> int:
    from vllm import LLM, SamplingParams

    rows = [json.loads(line) for line in pool_path.read_text().splitlines() if line.strip()]
    llm = LLM(
        model=BASE,
        seed=SEED,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.90,
    )
    params = SamplingParams(n=N_FILTER, temperature=0.7, top_p=0.95, max_tokens=2048, seed=SEED)
    prompts = [render_prompt(row["problem"]) for row in rows]
    kept = []
    for start in range(0, len(prompts), 16):
        chunk = prompts[start : start + 16]
        outputs = llm.generate(chunk, params)
        for row, output in zip(rows[start : start + 16], outputs):
            correct = sum(grade_completion(choice.text, row["answer"])[0] for choice in output.outputs)
            if 1 <= correct <= 3:
                kept.append({**row, "n_correct_filter": correct})
        print(f"filter {min(start + 16, len(prompts))}/{len(prompts)} kept={len(kept)}", flush=True)
    del llm
    out_path.write_text("".join(json.dumps(row) + "\n" for row in kept))
    print(f"FILTER_OK {len(kept)}", flush=True)
    return len(kept)


def _completion_text(completion) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        parts = []
        for message in completion:
            if isinstance(message, dict):
                parts.append(str(message.get("content") or ""))
            else:
                parts.append(str(message))
        return "\n".join(parts)
    return str(completion)


def _comb(n: int, k: int) -> int:
    if k < 0 or n < 0 or n < k:
        return 0
    return math.comb(n, k)


def passk_advantages(correct: list[bool], k: int = PASSK) -> list[float]:
    """Chen et al. 2025 analytical pass@k advantages (Eq. 14 and Eq. 15).

    N is the group size. Advantages are 0 when every k-subset has the same
    reward, because the group standard deviation is then 0.
    """
    n = len(correct)
    n_neg = sum(not flag for flag in correct)
    total = _comb(n, k)
    if total == 0:
        return [0.0] * n
    mean = 1.0 - _comb(n_neg, k) / total
    variance = mean * (1.0 - mean)
    if variance <= 0.0:
        return [0.0] * n
    sigma = math.sqrt(variance)
    pos = (1.0 - mean) / sigma
    neg_share = _comb(n_neg - 1, k - 1) / _comb(n - 1, k - 1)
    neg = (1.0 - mean - neg_share) / sigma
    return [pos if flag else neg for flag in correct]


def _grpo_config(
    output_dir: Path,
    length: int,
    scale_rewards: str | None = None,
    max_steps: int | None = None,
    seed: int = SEED,
    num_iterations: int = 1,
    epsilon: float = 0.2,
    mask_truncated_completions: bool = False,
    gradient_accumulation_steps: int = 1,
    generation_batch_size: int | None = None,
    generation_kwargs: dict | None = None,
):
    import inspect

    from trl import GRPOConfig

    wanted = {
        "output_dir": str(output_dir),
        "max_steps": MAX_STEPS if max_steps is None else max_steps,
        # Optimizer passes per generation batch. 1 = fully on-policy (ratio == 1, clipping never fires).
        "num_iterations": num_iterations,
        # PPO clip range (TRL default 0.2; epsilon_high defaults to the same value -> symmetric).
        "epsilon": epsilon,
        # True: completions that hit max_completion_length are dropped from the loss (their rewards still
        # enter the group mean/std, so they still shift their siblings' advantages).
        "mask_truncated_completions": mask_truncated_completions,
        "learning_rate": 1e-6,
        "beta": 0.01,
        "num_generations": GENERATIONS,
        "temperature": 0.8,
        "max_completion_length": length,
        # One prompt group per step. generation_batch_size must be divisible by num_generations.
        "per_device_train_batch_size": 8,
        # Optimizer batch = per_device_train_batch_size x gradient_accumulation_steps completions.
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "use_vllm": True,
        "vllm_mode": "colocate",
        "vllm_gpu_memory_utilization": 0.4,
        "vllm_enable_sleep_mode": True,
        "remove_unused_columns": False,
        "bf16": True,
        "logging_steps": int(os.environ.get("COL864_LOGGING_STEPS", "5")),  # Amendment 5 D1 diagnostic: 1
        "save_steps": MAX_STEPS if max_steps is None else max_steps,  # one Trainer save, at the end
        "report_to": "none",
        "seed": seed,
    }
    # Generation batch larger than the optimizer batch -> several optimizer updates per generation batch
    # (off-policy mini-batches; the PPO clip can fire). None keeps TRL's default of one update per batch.
    if generation_batch_size is not None:
        wanted["generation_batch_size"] = generation_batch_size
    if generation_kwargs is not None:  # e.g. {"stop": [...]} for few-shot prompts (vLLM SamplingParams)
        wanted["generation_kwargs"] = generation_kwargs
    if scale_rewards is not None:
        wanted["scale_rewards"] = scale_rewards
    allowed = set(inspect.signature(GRPOConfig.__init__).parameters)
    if scale_rewards is not None and "scale_rewards" not in allowed:
        raise RuntimeError(
            "trl GRPOConfig has no scale_rewards; group normalization would erase the pass@k advantages"
        )
    kept = {key: value for key, value in wanted.items() if key in allowed}
    dropped = sorted(set(wanted) - set(kept))
    if dropped:
        # A renamed field (e.g. a vLLM option) would otherwise silently fall back to a different default.
        raise RuntimeError(f"GRPOConfig in this trl version lacks {dropped}; refusing to run with changed settings")
    print(f"GRPOConfig fields={sorted(kept)}", flush=True)
    return GRPOConfig(**kept)


def train_grpo(edge_path: Path, output_dir: Path, advantage: str = "grpo") -> None:
    import torch
    from datasets import Dataset
    from trl import GRPOTrainer

    if advantage not in {"grpo", "passk"}:
        raise RuntimeError(f"unknown advantage {advantage!r}")
    rows = [json.loads(line) for line in edge_path.read_text().splitlines() if line.strip()]
    if len(rows) < 8:
        raise RuntimeError(f"edge set has {len(rows)} problems; need at least one GRPO group")
    data = Dataset.from_list(
        [{"prompt": render_prompt(row["problem"]), "answer": row["answer"]} for row in rows]
    )

    def reward_func(completions, answer, **kwargs):
        flags = []
        for completion, gold in zip(completions, answer):
            ok, _ = grade_completion(_completion_text(completion), gold)
            flags.append(bool(ok))
        if advantage == "grpo":
            return [1.0 if flag else 0.0 for flag in flags]
        if len(flags) % GENERATIONS != 0:
            raise RuntimeError(f"pass@k reward saw {len(flags)} completions, not a multiple of {GENERATIONS}")
        rewards = []
        for start in range(0, len(flags), GENERATIONS):
            rewards.extend(passk_advantages(flags[start : start + GENERATIONS]))
        if not getattr(reward_func, "logged", False):
            print(f"PASSK_ADVANTAGE k={PASSK} group={rewards[:GENERATIONS]}", flush=True)
            reward_func.logged = True
        return rewards

    length = 1024
    scale = "none" if advantage == "passk" else None
    print(f"ADVANTAGE {advantage} scale_rewards={scale or 'group'}", flush=True)
    while True:
        try:
            trainer = GRPOTrainer(
                model=BASE,
                reward_funcs=reward_func,
                args=_grpo_config(output_dir, length, scale_rewards=scale),
                train_dataset=data,
            )
            trainer.train()
            trainer.save_model(str(output_dir))
            del trainer
            torch.cuda.empty_cache()
            break
        except torch.cuda.OutOfMemoryError:
            if length <= 256:
                raise
            length //= 2
            print(f"GRPO OOM, retrying max_completion_length={length}", flush=True)
            import gc

            trainer = None
            gc.collect()
            torch.cuda.empty_cache()
    print("GRPO_OK", flush=True)


def build_pool(math500_path: Path, pool_path: Path) -> None:
    from datasets import load_dataset

    heldout = {row["problem"].strip() for row in load_math500(math500_path)}
    subjects = [
        "algebra",
        "counting_and_probability",
        "geometry",
        "intermediate_algebra",
        "number_theory",
        "prealgebra",
        "precalculus",
    ]
    rows = []
    for subject in subjects:
        data = load_dataset("EleutherAI/hendrycks_math", subject, split="train")
        for row in data:
            problem = row["problem"].strip()
            if problem in heldout:
                continue
            answer = row.get("answer") or ""
            if not answer and "\\boxed" in row.get("solution", ""):
                from col864_eval.grade import extract_boxed

                answer = extract_boxed(row["solution"]) or ""
            if not answer:
                continue
            rows.append({"problem": problem, "answer": answer, "level": row.get("level"), "subject": subject})
    random.Random(SEED).shuffle(rows)
    chosen = rows[:N_POOL]
    pool_path.write_text("".join(json.dumps(row) + "\n" for row in chosen))
    print(f"POOL_OK {len(chosen)}", flush=True)


def _count_rows(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.open() if line.strip())


def score_all(data_path: Path, out_path: Path) -> None:
    """N=8 base-model scores for every row. Writes the difficulty mix; drops nothing."""
    from vllm import LLM, SamplingParams

    rows = [json.loads(line) for line in data_path.read_text().splitlines() if line.strip()]
    llm = LLM(
        model=BASE,
        seed=SEED,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.90,
    )
    params = SamplingParams(n=N_FILTER, temperature=0.7, top_p=0.95, max_tokens=2048, seed=SEED)
    prompts = [render_prompt(row["problem"]) for row in rows]
    scored = []
    for start in range(0, len(prompts), 16):
        chunk = prompts[start : start + 16]
        outputs = llm.generate(chunk, params)
        for row, output in zip(rows[start : start + 16], outputs):
            correct = sum(grade_completion(choice.text, row["answer"])[0] for choice in output.outputs)
            scored.append({**row, "n_correct_filter": correct})
        print(f"score {min(start + 16, len(prompts))}/{len(prompts)}", flush=True)
    del llm
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(row) + "\n" for row in scored))
    hist = [0] * (N_FILTER + 1)
    for row in scored:
        hist[row["n_correct_filter"]] += 1
    print("SCORE_HIST " + " ".join(f"{c}:{hist[c]}" for c in range(N_FILTER + 1)), flush=True)
    print(f"SCORE_OK {len(scored)}", flush=True)


def _eval(root: Path, ckpt: Path, out_path: Path, tag: str) -> None:
    rows = stratified_subset(load_math500(root / "data" / "math500_test.jsonl"), 150, SEED)
    run_eval(
        rows=rows,
        model=str(ckpt),
        model_tag=tag,
        out_path=out_path,
        n_samples=64,
        temperature=0.7,
        top_p=0.95,
        max_new_tokens=3072,
        seed=SEED,
        template="qwen-boxed",
        backend="vllm",
        gpu_memory_utilization=0.90,
    )
    print("EVAL_OK", flush=True)


def main() -> None:
    root = Path(sys.argv[1])
    mode = sys.argv[2] if len(sys.argv) > 2 else "all"
    try:
        if mode == "score":
            score_all(Path(sys.argv[3]), Path(sys.argv[4]))
        elif mode == "train" and len(sys.argv) >= 5:
            train_grpo(Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5] if len(sys.argv) > 5 else "grpo")
        elif mode == "eval" and len(sys.argv) >= 6:
            _eval(root, Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5])
        else:
            _main(root, mode)
    except Exception:
        import traceback

        text = traceback.format_exc()
        print(text, flush=True)
        error_path = root / "results" / "grpo_error.txt"
        error_path.parent.mkdir(parents=True, exist_ok=True)
        error_path.write_text(text)
        raise


def _main(root: Path, mode: str) -> None:
    results = root / "results"
    results.mkdir(parents=True, exist_ok=True)
    pool = results / "math_train_pool.jsonl"
    edge = results / "edge_train.jsonl"
    grpo_dir = root / "grpo_ckpt"
    if mode in {"all", "train"}:
        n_edge = _count_rows(edge)
        if n_edge >= 8:
            print(f"EDGE_REUSE {n_edge}", flush=True)
        else:
            build_pool(root / "data" / "math500_test.jsonl", pool)
            filter_edge(pool, edge)
        train_grpo(edge, grpo_dir)
        if mode == "train":
            return
    rows = stratified_subset(load_math500(root / "data" / "math500_test.jsonl"), 150, SEED)
    run_eval(
        rows=rows,
        model=str(grpo_dir),
        model_tag="grpo",
        out_path=results / "grpo.jsonl",
        n_samples=64,
        temperature=0.7,
        top_p=0.95,
        max_new_tokens=3072,
        seed=SEED,
        template="qwen-boxed",
        backend="vllm",
        gpu_memory_utilization=0.90,
    )
    print("EVAL_OK", flush=True)


if __name__ == "__main__":
    main()
