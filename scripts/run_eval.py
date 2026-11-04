#!/usr/bin/env python3
"""Days 1–3: sample and grade one checkpoint on a MATH-500 subset.

Example (CUDA, vLLM):

    python scripts/run_eval.py \\
        --model Qwen/Qwen2.5-Math-1.5B \\
        --tag base \\
        --n-problems 150 \\
        --n-samples 64 \\
        --backend vllm \\
        --out results/base.jsonl

The published post-trained checkpoint in the tracker is
``Qwen/Qwen2.5-Math-1.5B-Instruct``. That checkpoint includes supervised
finetuning, so it is not a pure RLVR arm. Tag it ``instruct`` and keep the
pure-RL comparison for the GRPO run in days 6–9.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from col864_eval.data import load_math500, stratified_subset
from col864_eval.generate import run_eval


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tag", required=True, help="short name stored with each row, e.g. base or instruct")
    parser.add_argument("--data", default=None, help="local MATH-500 json/jsonl; default downloads HuggingFaceH4/MATH-500")
    parser.add_argument("--n-problems", type=int, default=150, help="stratified subset size; <=0 uses all 500")
    parser.add_argument("--n-samples", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=3072)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--template", default="qwen-boxed", choices=["qwen-boxed", "qwen25-math-cot"])
    parser.add_argument("--backend", default="vllm", choices=["vllm", "transformers"])
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.85,
        help="fraction of GPU memory vLLM may reserve; A100 runs use 0.95",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="load data and print the subset, do not generate")
    args = parser.parse_args()
    if not args.dry_run and args.out is None:
        parser.error("--out is required unless --dry-run is set")
    return args


def main() -> None:
    args = parse_args()
    rows = stratified_subset(load_math500(args.data), args.n_problems, args.seed)
    by_level: dict[int, int] = {}
    for row in rows:
        by_level[row["level"]] = by_level.get(row["level"], 0) + 1
    print(f"subset={len(rows)} by_level={dict(sorted(by_level.items()))} model={args.model} tag={args.tag}")
    if args.dry_run:
        return
    run_eval(
        rows=rows,
        model=args.model,
        model_tag=args.tag,
        out_path=args.out,
        n_samples=args.n_samples,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        template=args.template,
        backend=args.backend,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
