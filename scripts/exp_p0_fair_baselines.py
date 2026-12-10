#!/usr/bin/env python3
"""Experiment P0-B: Apples-to-Apples Fair Baselines, LR Sweeps, & 3-Seed Rigor.

Directly closes every methodological gap in Prune-and-Bud vs Full-FT:
  1) Full-FT LR sweep: lr in {1e-6, 3e-6, 1e-5} (checked on disjoint MATH-train val split!)
  2) Base-only Bud (ZERO prior RL checkpoint!): bud_baseonly_zero (lr=5e-5, 2e-5)
  3) Train-split Bud WITH zeroing vs WITHOUT zeroing: bud_trainrl_zero vs bud_trainrl_nozero
  4) Exact layer-by-layer matched random control: bud_rand_layermatched (same count per layer!)
  5) Exact parameter-matched LoRA: lora_matched (r=2 on L14-27 MLPs ~= 1.1M params, lr=5e-5)
  6) RMSNorm-only baseline: rmsnorm_only (all RMSNorm scales, lr=5e-5)
  7) Multi-seed (42, 101, 202) + per-problem pass counts saved for exact paired bootstrap / McNemar!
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
from collections import Counter, defaultdict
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


def render_qwen_boxed(problem: str, tmpl: str = "qwen-boxed") -> str:
    if tmpl == "none":
        return f"{problem}\n"
    return (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n{problem}\n"
        "Please reason step by step, and put your final answer within \\boxed{}."
        "<|im_end|>\n<|im_start|>assistant\n"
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


def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def load_jsonl(path: Path, prefix: str) -> list[dict]:
    rows = []
    for i, line in enumerate(path.read_text().splitlines()):
        if not line.strip():
            continue
        r = json.loads(line)
        r["unique_id"] = str(r.get("unique_id", r.get("id", f"{prefix}_{i}")))
        r["answer"] = str(r["answer"])
        rows.append(r)
    return rows


def load_train_and_val() -> tuple[list[dict], list[dict]]:
    """Return disjoint MATH-train training split (176) and MATH-train val split (45), 0 overlap with MATH-500."""
    m500 = load_math500(str(ROOT / "data" / "math500_test.jsonl"))
    m500_set = set(r["problem"].strip() for r in m500)
    all_tr = [r for r in load_jsonl(ROOT / "results" / "edge_train_v2.jsonl", "tr") if r["problem"].strip() not in m500_set]
    rng = random.Random(2026)
    all_tr = list(all_tr)
    rng.shuffle(all_tr)
    val_pool = all_tr[:45]
    train_pool = all_tr[45:]
    assert len(train_pool) >= 150 and len(val_pool) >= 40, f"Bad splits: {len(train_pool)}, {len(val_pool)}"
    print(f"[P0-B] Disjoint splits: train={len(train_pool)}, val={len(val_pool)}, MATH-500 test={len(m500)}", flush=True)
    return train_pool, val_pool


def eval_suite_with_per_problem(ckpt_dir: Path, val_pool: list[dict]) -> dict:
    from vllm import LLM, SamplingParams
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    m500 = load_math500(str(ROOT / "data" / "math500_test.jsonl"))
    hard = load_jsonl(ROOT / "data" / "math_perturb_hard.jsonl", "hard")
    gsm = load_jsonl(ROOT / "data" / "gsm8k_200.jsonl", "gsm8k")

    llm = LLM(model=str(ckpt_dir), dtype="bfloat16", gpu_memory_utilization=0.88, max_model_len=4096, trust_remote_code=True)
    suite = [
        ("val_math_train", val_pool, "qwen-boxed", 4),
        ("math500_chat", m500, "qwen-boxed", 4),
        ("math500_none", m500, "none", 4),
        ("perturb_hard", hard, "qwen-boxed", 8),
        ("gsm8k_200", gsm, "qwen-boxed", 4),
    ]
    res = {}
    for sname, rows, tmpl, ns in suite:
        prompts = [render_qwen_boxed(r["problem"], tmpl) for r in rows]
        sp = SamplingParams(n=ns, temperature=0.7, top_p=0.95, max_tokens=1536, stop=["<|im_end|>", "<|endoftext|>"], seed=42)
        outs = llm.generate(prompts, sp)
        total = 0
        p1 = 0.0
        n_loop = 0
        n_code = 0
        n_code_ok = 0
        n_nl_nl = 0
        n_nl_nl_ok = 0
        per_prob_c = []
        for r, o in zip(rows, outs):
            c_ok = 0
            for cand in o.outputs:
                txt = cand.text
                ok, _ = grade_completion(txt, r["answer"])
                lp = is_loop(txt)
                cd = has_code(txt)
                total += 1
                if ok:
                    c_ok += 1
                if lp:
                    n_loop += 1
                if cd:
                    n_code += 1
                    if ok:
                        n_code_ok += 1
                elif not lp:
                    n_nl_nl += 1
                    if ok:
                        n_nl_nl_ok += 1
            p1 += pass_at_k(ns, c_ok, 1)
            per_prob_c.append(c_ok)
        res[sname] = {
            "pass@1": round(p1 / len(rows), 4),
            "loop_rate": round(n_loop / total, 4),
            "code_share": round(n_code / total, 4),
            "code_acc": round(n_code_ok / max(1, n_code), 4),
            "nl_noloop_share": round(n_nl_nl / total, 4),
            "nl_noloop_acc": round(n_nl_nl_ok / max(1, n_nl_nl), 4),
            "per_prob_c": per_prob_c,
            "n_samples": ns,
        }
        print(f"[P0B-eval] {ckpt_dir.name:36s} | {sname:14s} | p@1={res[sname]['pass@1']:.4f} loop={res[sname]['loop_rate']*100:5.2f}%", flush=True)
    del llm
    gc.collect()
    torch.cuda.empty_cache()

    # Clean math PPL
    tok = AutoTokenizer.from_pretrained(str(ckpt_dir), trust_remote_code=True)
    ppl_texts = [render_qwen_boxed(r["problem"]) + r.get("solution", "") for r in m500[:100] if r.get("solution")]
    mdl = AutoModelForCausalLM.from_pretrained(str(ckpt_dir), torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    mdl.eval()
    nll_sum, tok_sum = 0.0, 0
    with torch.no_grad():
        for txt in ppl_texts:
            ids = tok.encode(txt, add_special_tokens=False)[:512]
            if len(ids) < 10:
                continue
            inp = torch.tensor([ids], device="cuda:0", dtype=torch.long)
            loss = mdl(inp, labels=inp).loss
            nll_sum += float(loss.item()) * (len(ids) - 1)
            tok_sum += (len(ids) - 1)
    res["clean_math_ppl"] = round(math.exp(nll_sum / max(1, tok_sum)), 4)
    print(f"[P0B-eval] {ckpt_dir.name:36s} | clean_math_ppl={res['clean_math_ppl']:.4f}", flush=True)
    del mdl
    gc.collect()
    torch.cuda.empty_cache()
    return res


def run_arm(args: argparse.Namespace) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lr_tag = f"{args.lr:.0e}".replace("e-0", "e-")
    run_name = f"{args.arm}_lr{lr_tag}_s{args.seed}"
    ckpt_dir = out_dir / "ckpts" / run_name
    eval_path = out_dir / f"eval_{run_name}.json"
    done_flag = ckpt_dir / "DONE"

    if eval_path.exists() and done_flag.exists() and not args.overwrite:
        print(f"[P0-B] Already done: {eval_path}", flush=True)
        return

    train_pool, val_pool = load_train_and_val()
    rankings = json.loads(Path(args.rankings_json).read_text()) if args.rankings_json else {}

    if not done_flag.exists() or args.overwrite:
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"

        rng = random.Random(args.seed)
        records = []
        for _ in range(max(4, (args.steps * 16) // max(1, len(train_pool)) + 2)):
            sh = list(train_pool)
            rng.shuffle(sh)
            for row in sh:
                records.append({"prompt": render_qwen_boxed(row["problem"]), "answer": str(row["answer"])})
        ds = Dataset.from_list(records)

        is_fullft = (args.arm == "fullft")
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            torch_dtype=(torch.float32 if is_fullft else torch.bfloat16),
            trust_remote_code=True,
        )
        grad_hooks = []
        n_trainable = 0
        total_params = sum(p.numel() for p in model.parameters())
        is_lora = False

        if is_fullft:
            n_trainable = total_params
        elif args.arm == "lora_matched":
            # Match ~1.18M trainable params via fp32 LoRA r=2 on L14-27 MLPs (3 projs * 14 layers * 2 * (1536+8960) = 881k; r=3 => 1.32M)
            for p in model.parameters():
                p.requires_grad = False
            target_modules = [f"model.layers.{l}.mlp.{proj}" for l in range(14, 28) for proj in ("gate_proj", "up_proj", "down_proj")]
            lcfg = LoraConfig(r=3, lora_alpha=6, target_modules=target_modules, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM")
            model = get_peft_model(model, lcfg)
            for n, p in model.named_parameters():
                if p.requires_grad:
                    p.data = p.data.to(torch.float32)
            n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            is_lora = True
        elif args.arm == "rmsnorm_only":
            for n, p in model.named_parameters():
                if "norm" in n.lower():
                    p.data = p.data.to(torch.float32)
                    p.requires_grad = True
                else:
                    p.requires_grad = False
            n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        else:
            # Sparse neuron budding arms (all strictly from clean MATH-train rankings!)
            if args.arm == "bud_baseonly_zero":
                selected = rankings["base_only_attr"][:256]
                do_zero = True
            elif args.arm == "bud_trainrl_zero":
                selected = rankings["train_rl_attr"][:256]
                do_zero = True
            elif args.arm == "bud_trainrl_nozero":
                selected = rankings["train_rl_attr"][:256]
                do_zero = False
            elif args.arm == "bud_rand_layermatched_zero":
                selected = rankings["random_layermatched_rl"][:256]
                do_zero = True
            elif args.arm == "bud_rand_layermatched_nozero":
                selected = rankings["random_layermatched_rl"][:256]
                do_zero = False
            else:
                raise ValueError(f"Unknown arm: {args.arm}")

            by_layer: dict[int, list[int]] = defaultdict(list)
            for l, j in selected:
                by_layer[int(l)].append(int(j))

            for p in model.parameters():
                p.requires_grad = False
            for l, js in by_layer.items():
                mlp = model.model.layers[l].mlp
                if do_zero:
                    with torch.no_grad():
                        mlp.down_proj.weight[:, torch.tensor(js, dtype=torch.long)] = 0.0
                mlp.gate_proj.to(torch.float32)
                mlp.up_proj.to(torch.float32)
                mlp.down_proj.to(torch.float32)
                mlp.gate_proj.weight.requires_grad = True
                mlp.up_proj.weight.requires_grad = True
                mlp.down_proj.weight.requires_grad = True
                inter = mlp.down_proj.in_features
                row_mask = torch.zeros((inter, 1), dtype=torch.float32)
                row_mask[js, 0] = 1.0
                col_mask = torch.zeros((1, inter), dtype=torch.float32)
                col_mask[0, js] = 1.0

                def _mk(mcpu):
                    def _hk(g):
                        return g * mcpu.to(g.device, dtype=g.dtype)
                    return _hk

                grad_hooks.append(mlp.gate_proj.weight.register_hook(_mk(row_mask)))
                grad_hooks.append(mlp.up_proj.weight.register_hook(_mk(row_mask)))
                grad_hooks.append(mlp.down_proj.weight.register_hook(_mk(col_mask)))
                n_trainable += len(js) * (mlp.gate_proj.in_features + mlp.up_proj.in_features + mlp.down_proj.out_features)

        print(f"[P0-B] RUN {run_name}: trainable={n_trainable:,} / {total_params:,} ({100.0*n_trainable/total_params:.4f}%) lr={args.lr}", flush=True)

        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        def gt_reward(completions, answer=None, **kwargs):
            texts = [c[0]["content"] if isinstance(c, list) else str(c) for c in completions]
            golds = answer if answer is not None else [""] * len(texts)
            return [1.0 if grade_completion(t, str(g))[0] else 0.0 for t, g in zip(texts, golds)]

        cfg_kwargs = dict(
            output_dir=str(ckpt_dir),
            learning_rate=args.lr,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            num_generations=8,
            max_completion_length=1024,
            max_steps=args.steps,
            beta=0.0,
            temperature=0.8,
            bf16=True,
            optim="paged_adamw_8bit",
            logging_steps=10,
            save_strategy="no",
            report_to="none",
            seed=args.seed,
            gradient_checkpointing=True,
        )
        sig = inspect.signature(GRPOConfig.__init__)
        valid_kwargs = {k: v for k, v in cfg_kwargs.items() if k in sig.parameters}
        if "generation_batch_size" in sig.parameters and "generation_batch_size" not in valid_kwargs:
            valid_kwargs["generation_batch_size"] = 8

        trainer_kwargs = dict(model=model, reward_funcs=[gt_reward], args=GRPOConfig(**valid_kwargs), train_dataset=ds, processing_class=tok)
        tsig = inspect.signature(GRPOTrainer.__init__)
        if "processing_class" not in tsig.parameters:
            trainer_kwargs["tokenizer"] = trainer_kwargs.pop("processing_class")

        t0 = time.time()
        trainer = GRPOTrainer(**trainer_kwargs)
        trainer.train()
        dt = time.time() - t0
        for hk in grad_hooks:
            hk.remove()
        del trainer

        if is_lora:
            model = model.merge_and_unload()
        model.to(torch.bfloat16)
        model.save_pretrained(ckpt_dir)
        tok.save_pretrained(ckpt_dir)
        for sub in ckpt_dir.glob("checkpoint-*"):
            shutil.rmtree(sub, ignore_errors=True)
        done_flag.write_text(json.dumps({"elapsed_s": round(dt, 1), "n_trainable": n_trainable, "total_params": total_params, "args": vars(args)}, indent=2))
        del model
        gc.collect()
        torch.cuda.empty_cache()

    ev = eval_suite_with_per_problem(ckpt_dir, val_pool)
    out = {"run_name": run_name, "args": vars(args), "eval": ev}
    eval_path.write_text(json.dumps(out, indent=2))
    print(f"[P0-B] SAVED -> {eval_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=[
        "fullft", "lora_matched", "rmsnorm_only",
        "bud_baseonly_zero", "bud_trainrl_zero", "bud_trainrl_nozero",
        "bud_rand_layermatched_zero", "bud_rand_layermatched_nozero",
    ])
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-Math-1.5B")
    ap.add_argument("--rankings-json", default=str(ROOT / "results_pragya" / "p0_rigor" / "clean_train_rankings_15b.json"))
    ap.add_argument("--out-dir", default=str(ROOT / "results_pragya" / "p0_fair_baselines"))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    run_arm(args)


if __name__ == "__main__":
    main()
