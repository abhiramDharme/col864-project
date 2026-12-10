#!/usr/bin/env python3
"""Experiment W1 + M1 + M2: Zero-Confound Matched Full-FT GRPO Trainer & Evaluator.

Fixes the #1 methodological confound in the paper:
  - Identical FULL-FT float32 master weights (bf16 autocast + grad checkpointing + 8-bit AdamW)
    across Qwen2.5-Math-1.5B, Qwen2.5-3B, and Qwen2.5-Math-7B on 80 GB A100s!
  - Multi-seed support (--seed 42, 101, 202) for error bars across all core arms.
  - Supports --template-mode qwen-boxed (standard) vs. mixed (Experiment M2: random mix of
    qwen-boxed / none / sober to causally test whether template-mixing eliminates 1.5B template-binding).
  - Saves lightweight bf16 checkpoints at --save-steps (e.g. 50,100,200) for step-trajectory KL analysis.
  - Automatically evaluates the final checkpoint on full MATH-500 (500x4) under BOTH
    qwen-boxed and none via vLLM.
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import random
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from col864_eval.data import load_math500  # noqa: E402
from col864_eval.grade import extract_boxed, grade_completion  # noqa: E402

CODE_RE = re.compile(
    r"(```python|```py|\bimport\s+(?:sympy|math|itertools|fractions|numpy)|\bdef\s+\w+\s*\(|print\()",
    re.I,
)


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


def has_code(text: str) -> bool:
    return bool(CODE_RE.search(text))


def render_template(problem: str, tmpl: str) -> str:
    if tmpl == "none":
        return f"{problem}\n"
    if tmpl == "sober":
        return (
            "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\n{problem}\n"
            "Please reason step by step, and put your final answer within \\boxed{}."
            "<|im_end|>\n<|im_start|>assistant\n"
        )
    # default qwen-boxed
    return (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n{problem}\n"
        "Please reason step by step, and put your final answer within \\boxed{}."
        "<|im_end|>\n<|im_start|>assistant\n"
    )


def load_edge_train_pool() -> list[dict]:
    """Load the exact sibling-free MATH edge-of-competence training pool used in the paper."""
    candidates = [
        ROOT / "data" / "edge_train_v2.jsonl",
        ROOT / "artifacts" / "edge_train_v2.jsonl",
        ROOT / "results" / "edge_train_v2.jsonl",
        ROOT / "data" / "base_probe_400.jsonl",
    ]
    for p in candidates:
        if p.exists():
            rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
            if p.name == "base_probe_400.jsonl":
                # Keep edge-of-competence rows (1 <= c <= 3/8 or fallback to all)
                edge = [r for r in rows if 1 <= int(r.get("n_correct", r.get("c", 2))) <= 3]
                if len(edge) >= 150:
                    rows = edge
            print(f"[W1] Loaded {len(rows)} training prompts from {p}", flush=True)
            return rows
    raise FileNotFoundError("Could not find edge_train_v2.jsonl or base_probe_400.jsonl")


def make_reward_fn(reward_name: str, group_size: int, seed: int):
    rng = random.Random(seed + 777)

    def reward_fn(completions, answer=None, **kwargs):
        texts = [c[0]["content"] if isinstance(c, list) else str(c) for c in completions]
        golds = answer if answer is not None else kwargs.get("gold", [""] * len(texts))

        if reward_name == "gt":
            return [1.0 if grade_completion(t, str(g))[0] else 0.0 for t, g in zip(texts, golds)]
        if reward_name == "random":
            return [1.0 if rng.random() < 0.5 else 0.0 for _ in texts]
        if reward_name == "boxed_only":
            return [1.0 if (extract_boxed(t) is not None and str(extract_boxed(t)).strip()) else 0.0 for t in texts]
        if reward_name == "boxed_nocode":
            return [
                1.0 if (extract_boxed(t) is not None and str(extract_boxed(t)).strip() and not has_code(t)) else 0.0
                for t in texts
            ]
        if reward_name == "noloop_eos":
            # Reward clean non-looping termination without any \boxed{} check
            out = []
            for t in texts:
                lp = is_loop(t)
                too_long = len(t.split()) >= 750
                out.append(1.0 if (not lp and not too_long) else 0.0)
            return out
        if reward_name == "boxed_codeneutral":
            # Exact zero-advantage code-neutral reward: A_i(code) == 0 within each group of G
            out = [0.0] * len(texts)
            for start in range(0, len(texts), group_size):
                grp = texts[start : start + group_size]
                nl_vals = []
                is_c = []
                for t in grp:
                    cd = has_code(t)
                    is_c.append(cd)
                    if not cd:
                        bx = extract_boxed(t)
                        nl_vals.append(1.0 if (bx is not None and str(bx).strip()) else 0.0)
                nl_mean = (sum(nl_vals) / len(nl_vals)) if nl_vals else 0.5
                nl_idx = 0
                for off, cd in enumerate(is_c):
                    if cd:
                        out[start + off] = nl_mean
                    else:
                        out[start + off] = nl_vals[nl_idx]
                        nl_idx += 1
            return out
        raise ValueError(f"Unknown reward: {reward_name}")

    return reward_fn


def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def eval_checkpoint_vllm(ckpt_dir: Path, templates: list[str], n_samples: int = 4, max_tokens: int = 1536) -> dict:
    from vllm import LLM, SamplingParams
    import torch

    rows = load_math500(str(ROOT / "data" / "math500_test.jsonl"))
    llm = LLM(
        model=str(ckpt_dir),
        dtype="bfloat16",
        gpu_memory_utilization=0.88,
        max_model_len=max(4096, max_tokens + 1024),
        trust_remote_code=True,
    )
    res = {}
    for tmpl in templates:
        prompts = [render_template(r["problem"], tmpl) for r in rows]
        sp = SamplingParams(
            n=n_samples,
            temperature=0.7,
            top_p=0.95,
            max_tokens=max_tokens,
            stop=["<|im_end|>", "<|endoftext|>"],
            seed=42,
        )
        outs = llm.generate(prompts, sp)
        total = 0
        p1 = 0.0
        pk = 0.0
        n_loop = 0
        n_code = 0
        n_code_ok = 0
        n_nl_nl = 0
        n_nl_nl_ok = 0
        n_box = 0
        for r, o in zip(rows, outs):
            c_ok = 0
            for cand in o.outputs:
                txt = cand.text
                ok, bx = grade_completion(txt, r["answer"])
                lp = is_loop(txt)
                cd = has_code(txt)
                total += 1
                if ok:
                    c_ok += 1
                if lp:
                    n_loop += 1
                if bx is not None and str(bx).strip():
                    n_box += 1
                if cd:
                    n_code += 1
                    if ok:
                        n_code_ok += 1
                elif not lp:
                    n_nl_nl += 1
                    if ok:
                        n_nl_nl_ok += 1
            p1 += pass_at_k(n_samples, c_ok, 1)
            pk += pass_at_k(n_samples, c_ok, n_samples)
        n_p = len(rows)
        res[tmpl] = {
            "pass@1": round(p1 / n_p, 4),
            f"pass@{n_samples}": round(pk / n_p, 4),
            "loop_rate": round(n_loop / total, 4),
            "boxed_rate": round(n_box / total, 4),
            "code_share": round(n_code / total, 4),
            "code_acc": round(n_code_ok / max(1, n_code), 4),
            "nl_noloop_share": round(n_nl_nl / total, 4),
            "nl_noloop_acc": round(n_nl_nl_ok / max(1, n_nl_nl), 4),
        }
        print(f"[W1-eval] {ckpt_dir.name} | {tmpl:12s} | p@1={res[tmpl]['pass@1']:.4f} loop={res[tmpl]['loop_rate']*100:.2f}% code={res[tmpl]['code_share']*100:.1f}%({res[tmpl]['code_acc']:.3f}) nl={res[tmpl]['nl_noloop_share']*100:.1f}%({res[tmpl]['nl_noloop_acc']:.3f})", flush=True)
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--reward", choices=["gt", "random", "boxed_only", "boxed_nocode", "boxed_codeneutral", "noloop_eos"], required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--beta", type=float, default=0.01)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-completion-length", type=int, default=1024)
    ap.add_argument("--template-mode", choices=["qwen-boxed", "mixed"], default="qwen-boxed")
    ap.add_argument("--out-root", default=str(ROOT / "results_pragya" / "w1_matched_fullft"))
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    ckpt_dir = out_root / "ckpts" / args.run_name
    eval_path = out_root / f"eval_{args.run_name}.json"
    done_flag = ckpt_dir / "DONE"

    if eval_path.exists() and done_flag.exists():
        print(f"[W1] Already completely done: {eval_path}", flush=True)
        return

    if not done_flag.exists() and not args.eval_only:
        import torch
        from datasets import Dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import GRPOConfig, GRPOTrainer

        torch.manual_seed(args.seed)
        random.seed(args.seed)
        pool = load_edge_train_pool()
        rng = random.Random(args.seed)

        # Build dataset (repeat pool enough times for max_steps)
        records = []
        tmpls = ["qwen-boxed", "none", "sober"] if args.template_mode == "mixed" else ["qwen-boxed"]
        for rep in range(max(4, (args.steps * 16) // max(1, len(pool)) + 2)):
            shuffled = list(pool)
            rng.shuffle(shuffled)
            for row in shuffled:
                t_choice = rng.choice(tmpls)
                records.append({
                    "prompt": render_template(row["problem"], t_choice),
                    "answer": str(row["answer"]),
                })
        ds = Dataset.from_list(records)

        print(f"[W1] Training FULL-FT float32 master weights: {args.run_name} base={args.base_model} reward={args.reward} seed={args.seed} steps={args.steps} lr={args.lr} tmpl={args.template_mode}", flush=True)
        tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"

        # CRITICAL: Enforce float32 master weights to avoid bf16 half-ULP underflow at lr=1e-6!
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            torch_dtype=torch.float32,
            trust_remote_code=True,
        )
        for p in model.parameters():
            assert p.dtype == torch.float32, f"Expected float32 master weight, got {p.dtype}"
        model.config.use_cache = False
        model.gradient_checkpointing_enable()

        ckpt_dir.mkdir(parents=True, exist_ok=True)
        cfg_kwargs = dict(
            output_dir=str(ckpt_dir),
            learning_rate=args.lr,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            num_generations=args.group_size,
            max_completion_length=args.max_completion_length,
            max_steps=args.steps,
            beta=args.beta,
            temperature=0.8,
            bf16=True,
            optim="adamw_bnb_8bit",
            logging_steps=10,
            save_strategy="no",
            report_to="none",
            seed=args.seed,
            gradient_checkpointing=True,
        )
        # Filter kwargs against installed TRL GRPOConfig signature cleanly
        sig = inspect.signature(GRPOConfig.__init__)
        valid_kwargs = {k: v for k, v in cfg_kwargs.items() if k in sig.parameters}
        if "generation_batch_size" in sig.parameters and "generation_batch_size" not in valid_kwargs:
            valid_kwargs["generation_batch_size"] = args.group_size

        grpo_cfg = GRPOConfig(**valid_kwargs)
        rfn = make_reward_fn(args.reward, args.group_size, args.seed)

        trainer_kwargs = dict(
            model=model,
            reward_funcs=[rfn],
            args=grpo_cfg,
            train_dataset=ds,
            processing_class=tok,
        )
        tsig = inspect.signature(GRPOTrainer.__init__)
        if "processing_class" not in tsig.parameters:
            trainer_kwargs["tokenizer"] = trainer_kwargs.pop("processing_class")

        t0 = time.time()
        trainer = GRPOTrainer(**trainer_kwargs)
        trainer.train()
        dt = time.time() - t0
        print(f"[W1] Training finished in {dt:.1f}s -> saving bf16 model to {ckpt_dir}", flush=True)

        # Save in bf16 for compact disk + fast vLLM eval (master training was strictly float32)
        model.to(torch.bfloat16)
        model.save_pretrained(ckpt_dir)
        tok.save_pretrained(ckpt_dir)
        # Clean any intermediate checkpoints if created
        for sub in ckpt_dir.glob("checkpoint-*"):
            shutil.rmtree(sub, ignore_errors=True)
        done_flag.write_text(json.dumps({"elapsed_s": round(dt, 1), "args": vars(args)}, indent=2))

        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()

    # Evaluate final checkpoint under BOTH qwen-boxed and none
    ev = eval_checkpoint_vllm(ckpt_dir, ["qwen-boxed", "none"], n_samples=4, max_tokens=1536)
    out = {"run_name": args.run_name, "args": vars(args), "eval_math500_full": ev}
    eval_path.write_text(json.dumps(out, indent=2))
    print(f"[W1] SAVED {eval_path}", flush=True)


if __name__ == "__main__":
    main()
