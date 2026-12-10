#!/usr/bin/env python3
"""Surgical Unembedding Audit & Prune-and-Bud RLVR Across Model Sizes and Families.

Modes:
  1) --mode unembed_audit:
     Projects top-K grad_attr vs static_dw vs random_late MLP neurons through the
     final RMSNorm + unembedding matrix (W_U) and computes exact signed logit writes
     onto exit tokens (EOS, <|im_end|>, \\boxed) at loop/failure onset.
     Auto-computes neuron rankings for any (base_model, trained_ckpt) if missing.

  2) --mode bud_train:
     Tests two surgical hypotheses across scales and families:
       - Hypothesis A (Ultra-Sparse Budding, ~0.1% MLP params):
         arm in {bud_grad_256, bud_random_256, bud_static_256}
         Zeroes selected K=256 down_proj columns, freezes 99.9% of the model, and
         trains ONLY those 256 neuron slots (gate_proj[j], up_proj[j], down_proj[:,j])
         via exact gradient masks under ground-truth GRPO.
       - Hypothesis B (Prune-then-RL Capacity Unlocking):
         arm == prune_then_fullft
         Zeroes top-256 loop/failure neurons on untouched base first, then runs
         standard Full-FT (or LoRA) ground-truth GRPO identically to W1 baseline.
     Evaluates every finished model on full MATH-500 (500x4, in-template + none),
     MATH-Perturb Hard (100x8), GSM8K-200 (200x4), and clean math perplexity.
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


def render_prompt(problem: str, family: str, tmpl: str, tok=None) -> str:
    if tmpl == "none":
        return f"{problem}\n"
    if family == "qwen":
        return (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\n{problem}\n"
            "Please reason step by step, and put your final answer within \\boxed{}."
            "<|im_end|>\n<|im_start|>assistant\n"
        )
    if family in ("llama", "gemma") and tok is not None:
        msg = [
            {
                "role": "user",
                "content": f"{problem}\nPlease reason step by step, and put your final answer within \\boxed{{}}.",
            }
        ]
        try:
            return tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        except Exception:
            pass
    return f"Problem: {problem}\nPlease reason step by step, and put your final answer within \\boxed{{}}.\nSolution:"


def stop_tokens_for(family: str) -> list[str]:
    if family == "qwen":
        return ["<|im_end|>", "<|endoftext|>"]
    if family == "llama":
        return ["<|eot_id|>", "<|end_of_text|>"]
    if family == "gemma":
        return ["<end_of_turn>", "<eos>"]
    return ["<|endoftext|>"]


def get_transformer_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers, getattr(model.model, "norm", None)
    if hasattr(model, "language_model") and hasattr(model.language_model, "model"):
        lm = model.language_model.model
        return lm.layers, getattr(lm, "norm", None)
    raise RuntimeError(f"Unsupported architecture for layer access: {type(model)}")


def get_lm_head(model):
    if hasattr(model, "lm_head"):
        return model.lm_head
    if hasattr(model, "language_model") and hasattr(model.language_model, "lm_head"):
        return model.language_model.lm_head
    return model.get_output_embeddings()


def collect_failure_probes(tok, family: str, rollouts_jsonl: Path, max_probes: int = 32) -> list[tuple[list[int], int]]:
    """Collect loop-onset probes (or pre-final-line probes if model rarely loops)."""
    loop_probes = []
    unboxed_probes = []
    for line in rollouts_jsonl.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        prob = r.get("problem", "")
        p_ids = tok.encode(render_prompt(prob, family, "chat", tok), add_special_tokens=False)
        for comp in r.get("completions", []):
            txt = comp if isinstance(comp, str) else comp.get("text", "")
            if not txt:
                continue
            ids = tok.encode(txt, add_special_tokens=False)
            if len(ids) < 32:
                continue
            # 1) Try periodic loop onset P in [8, 96]
            found = None
            if not has_code(txt):
                for t in range(80, min(len(ids) - 16, 1200)):
                    for P in range(8, 97):
                        if t >= 2 * P and ids[t - P : t] == ids[t - 2 * P : t - P]:
                            found = (t, ids[t])
                            break
                    if found:
                        break
            if found and len(loop_probes) < max_probes:
                t_on, v_rep = found
                loop_probes.append((p_ids + ids[:t_on], v_rep))
            elif len(unboxed_probes) < max_probes and extract_boxed(txt) is None:
                # Fallback probe: 15 tokens before end of unboxed rollout
                t_on = max(16, len(ids) - 15)
                unboxed_probes.append((p_ids + ids[:t_on], ids[t_on]))
        if len(loop_probes) >= max_probes:
            break
    if len(loop_probes) >= 8:
        print(f"[probes] Collected {len(loop_probes)} periodic loop-onset probes from {rollouts_jsonl.name}", flush=True)
        return loop_probes
    merged = loop_probes + unboxed_probes[: max_probes - len(loop_probes)]
    print(f"[probes] Collected {len(loop_probes)} loop + {len(merged) - len(loop_probes)} unboxed probes from {rollouts_jsonl.name}", flush=True)
    assert len(merged) >= 8, f"Too few probes ({len(merged)}) from {rollouts_jsonl}"
    return merged


def compute_or_load_rankings(
    base_model_name: str,
    trained_ckpt: str,
    family: str,
    rollouts_jsonl: Path,
    rankings_path: Path,
) -> dict[str, list[list[int]]]:
    if rankings_path.exists():
        raw = json.loads(rankings_path.read_text())
        # Verify non-degenerate rankings
        if raw.get("grad_attr") and raw["grad_attr"][0] != [27, 8959]:
            print(f"[rank] Loaded verified rankings from {rankings_path} (top-3 grad_attr={raw['grad_attr'][:3]})", flush=True)
            return raw

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[rank] Computing grad_attr & static_dw for {base_model_name} vs {trained_ckpt}", flush=True)
    tok = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(base_model_name, torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    tr = AutoModelForCausalLM.from_pretrained(trained_ckpt, torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    base.eval()
    tr.eval()

    b_layers, _ = get_transformer_layers(base)
    t_layers, _ = get_transformer_layers(tr)
    n_layers = len(b_layers)

    # 1) Static ||Delta W|| per MLP neuron
    static_scores = []
    with torch.no_grad():
        for l in range(n_layers):
            bm = b_layers[l].mlp
            tm = t_layers[l].mlp
            dg = (tm.gate_proj.weight.float() - bm.gate_proj.weight.float()).norm(dim=1)
            du = (tm.up_proj.weight.float() - bm.up_proj.weight.float()).norm(dim=1)
            dd = (tm.down_proj.weight.float() - bm.down_proj.weight.float()).norm(dim=0)
            sc = (dg + du + dd).cpu().tolist()
            for j, val in enumerate(sc):
                static_scores.append((val, l, j))
    static_scores.sort(reverse=True)
    static_top = [[l, j] for _, l, j in static_scores[:512]]

    # 2) Dynamic gradient attribution patching
    probes = collect_failure_probes(tok, family, rollouts_jsonl, max_probes=32)
    exit_ids = set()
    for s in stop_tokens_for(family) + ["\\boxed", "boxed", "\\boxed{"]:
        for tid in tok.encode(s, add_special_tokens=False):
            exit_ids.add(tid)
    if tok.eos_token_id is not None:
        exit_ids.add(tok.eos_token_id)
    exit_t = torch.tensor(sorted(exit_ids), device="cuda:0", dtype=torch.long)

    attr_acc = [torch.zeros(b_layers[l].mlp.down_proj.in_features, dtype=torch.float64) for l in range(n_layers)]
    for seq_ids, v_rep in probes:
        inp = torch.tensor([seq_ids[-1024:]], device="cuda:0", dtype=torch.long)
        h_tr_dict = {}
        hooks_tr = []
        for l in range(n_layers):
            def _mk_tr(li):
                def _hook(mod, inputs, output):
                    h_tr_dict[li] = inputs[0][0, -1].detach().float().cpu()
                return _hook
            hooks_tr.append(t_layers[l].mlp.down_proj.register_forward_hook(_mk_tr(l)))
        with torch.no_grad():
            tr(inp, use_cache=False)
        for hk in hooks_tr:
            hk.remove()

        h_b_dict = {}
        hooks_b = []
        for l in range(n_layers):
            def _mk_b(li):
                def _hook(mod, inputs, output):
                    x = inputs[0]
                    x.retain_grad()
                    h_b_dict[li] = x
                return _hook
            hooks_b.append(b_layers[l].mlp.down_proj.register_forward_hook(_mk_b(l)))

        base.zero_grad(set_to_none=True)
        logits = base(inp, use_cache=False).logits[0, -1].float()
        m_loop = torch.logsumexp(logits[exit_t], dim=0) - logits[v_rep]
        m_loop.backward()
        for hk in hooks_b:
            hk.remove()

        for l in range(n_layers):
            hb = h_b_dict[l][0, -1].detach().float().cpu()
            gb = h_b_dict[l].grad[0, -1].detach().float().cpu()
            attr_acc[l] += ((h_tr_dict[l] - hb) * gb).double()

    grad_list = []
    for l in range(n_layers):
        arr = (attr_acc[l] / max(1, len(probes))).numpy()
        for j, val in enumerate(arr):
            grad_list.append((float(val), l, j))
    grad_list.sort(reverse=True)
    grad_top = [[l, j] for _, l, j in grad_list[:512]]

    # 3) Random late-layer control (last 5 layers, excluding top-64 grad)
    rng = random.Random(12345)
    excl = set(tuple(x) for x in grad_top[:64])
    late_pool = [
        [l, j]
        for l in range(max(0, n_layers - 5), n_layers)
        for j in range(b_layers[l].mlp.down_proj.in_features)
        if (l, j) not in excl
    ]
    rng.shuffle(late_pool)
    rand_top = late_pool[:512]

    rankings = {"grad_attr": grad_top, "static_dw": static_top, "random_late": rand_top}
    rankings_path.parent.mkdir(parents=True, exist_ok=True)
    rankings_path.write_text(json.dumps(rankings))
    print(f"[rank] Saved rankings -> {rankings_path} (top-5 grad_attr={grad_top[:5]})", flush=True)
    del base, tr
    gc.collect()
    torch.cuda.empty_cache()
    return rankings


def run_unembed_audit(args: argparse.Namespace) -> None:
    """Directly measure whether top-256 grad_attr neurons suppress EOS/\\boxed at loop onset."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rankings_path = Path(args.rankings_json) if args.rankings_json else (out_dir / f"rankings_{args.tag}.json")
    rankings = compute_or_load_rankings(args.base_model, args.trained_ckpt, args.family, Path(args.rollouts_jsonl), rankings_path)

    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    base.eval()
    layers, norm = get_transformer_layers(base)
    lm_head = get_lm_head(base)
    W_U = lm_head.weight.detach().float()  # [V, d_model]
    rms_w = norm.weight.detach().float() if (norm is not None and hasattr(norm, "weight")) else torch.ones(W_U.shape[1], device="cuda:0")

    probes = collect_failure_probes(tok, args.family, Path(args.rollouts_jsonl), max_probes=32)
    exit_ids = sorted(set(
        [tid for s in stop_tokens_for(args.family) + ["\\boxed", "boxed"] for tid in tok.encode(s, add_special_tokens=False)]
        + ([tok.eos_token_id] if tok.eos_token_id is not None else [])
    ))
    exit_t = torch.tensor(exit_ids, device="cuda:0", dtype=torch.long)

    # Capture mean base activation h_{l,j} at loop onset across probes for all selected neurons
    needed_layers = set()
    for crit in ["grad_attr", "static_dw", "random_late"]:
        for l, _ in rankings[crit][:256]:
            needed_layers.add(l)

    h_sum = {l: torch.zeros(layers[l].mlp.down_proj.in_features, device="cuda:0", dtype=torch.float64) for l in needed_layers}
    with torch.no_grad():
        for seq_ids, _ in probes:
            inp = torch.tensor([seq_ids[-1024:]], device="cuda:0", dtype=torch.long)
            hooks = []
            for l in needed_layers:
                def _mk(li):
                    def _hk(mod, inputs, output):
                        h_sum[li] += inputs[0][0, -1].detach().double()
                    return _hk
                hooks.append(layers[l].mlp.down_proj.register_forward_hook(_mk(l)))
            base(inp, use_cache=False)
            for hk in hooks:
                hk.remove()
    h_mean = {l: (v / len(probes)).float() for l, v in h_sum.items()}

    report = {"tag": args.tag, "base_model": args.base_model, "n_probes": len(probes), "exit_tokens": [tok.decode([i]) for i in exit_ids], "criteria": {}}
    with torch.no_grad():
        for crit in ["grad_attr", "static_dw", "random_late"]:
            neurons = rankings[crit][:256]
            exit_writes = []
            mean_abs_h = []
            top_promoted_examples = []
            top_suppressed_examples = []
            n_suppress_exit = 0
            for idx, (l, j) in enumerate(neurons):
                w_col = layers[l].mlp.down_proj.weight[:, j].detach().float()  # [d_model]
                hj = float(h_mean[l][j].item())
                # Effective signed contribution to final logits (scaled by RMSNorm weights)
                eff_dir = hj * (w_col * rms_w)
                logits_write = W_U @ eff_dir  # [V]
                # Center relative to vocab mean
                logits_centered = logits_write - logits_write.mean()
                exit_write = float(logits_centered[exit_t].mean().item())
                exit_writes.append(exit_write)
                mean_abs_h.append(abs(hj))
                if exit_write < 0:
                    n_suppress_exit += 1
                if idx < 10:
                    top_pos = torch.topk(logits_centered, 5).indices.tolist()
                    top_neg = torch.topk(-logits_centered, 5).indices.tolist()
                    top_promoted_examples.append({
                        "neuron": f"L{l}.N{j}",
                        "h_onset": round(hj, 3),
                        "exit_logit_write": round(exit_write, 4),
                        "promotes": [tok.decode([t]) for t in top_pos],
                        "suppresses": [tok.decode([t]) for t in top_neg],
                    })
            report["criteria"][crit] = {
                "k": len(neurons),
                "mean_exit_logit_write": round(sum(exit_writes) / len(exit_writes), 4),
                "sum_exit_logit_write": round(sum(exit_writes), 3),
                "frac_suppressing_exit": round(n_suppress_exit / len(neurons), 4),
                "mean_abs_h_at_onset": round(sum(mean_abs_h) / len(mean_abs_h), 3),
                "layer_min_max": [min(l for l, _ in neurons), max(l for l, _ in neurons)],
                "top10_neurons": top_promoted_examples,
            }
            c = report["criteria"][crit]
            print(f"[unembed] {args.tag} | {crit:12s} | sum_exit_write={c['sum_exit_logit_write']:+8.3f} | frac_suppress_exit={c['frac_suppressing_exit']*100:5.1f}% | mean_|h|={c['mean_abs_h_at_onset']:.3f} | layers={c['layer_min_max']}", flush=True)

    out_path = out_dir / f"unembed_audit_{args.tag}.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"[unembed] SAVED -> {out_path}", flush=True)
    del base
    gc.collect()
    torch.cuda.empty_cache()


def load_edge_train_pool() -> list[dict]:
    for p in [ROOT / "results" / "edge_train_v2.jsonl", ROOT / "data" / "base_probe_400.jsonl"]:
        if p.exists():
            rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
            if p.name == "base_probe_400.jsonl":
                edge = [r for r in rows if 1 <= int(r.get("n_correct", r.get("c", 2))) <= 3]
                if len(edge) >= 150:
                    rows = edge
            return rows
    raise FileNotFoundError("Missing training pool")


def load_jsonl_dataset(path: Path, prefix: str) -> list[dict]:
    rows = []
    for i, line in enumerate(path.read_text().splitlines()):
        if not line.strip():
            continue
        r = json.loads(line)
        r["unique_id"] = str(r.get("unique_id", r.get("id", f"{prefix}_{i}")))
        r["answer"] = str(r["answer"])
        rows.append(r)
    return rows


def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def eval_full_suite(ckpt_dir: Path, family: str, max_tokens: int = 1536) -> dict:
    from vllm import LLM, SamplingParams
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    m500 = load_math500(str(ROOT / "data" / "math500_test.jsonl"))
    hard = load_jsonl_dataset(ROOT / "data" / "math_perturb_hard.jsonl", "hard")
    gsm = load_jsonl_dataset(ROOT / "data" / "gsm8k_200.jsonl", "gsm8k")
    tok = AutoTokenizer.from_pretrained(str(ckpt_dir), trust_remote_code=True)

    llm = LLM(
        model=str(ckpt_dir),
        dtype="bfloat16",
        gpu_memory_utilization=0.88,
        max_model_len=max(4096, max_tokens + 1024),
        trust_remote_code=True,
    )
    stops = stop_tokens_for(family)
    suite = [
        ("math500_chat", m500, "chat", 4),
        ("math500_none", m500, "none", 4),
        ("perturb_hard", hard, "chat", 8),
        ("gsm8k_200", gsm, "chat", 4),
    ]
    res = {}
    for sname, rows, tmpl, nsamp in suite:
        prompts = [render_prompt(r["problem"], family, tmpl, tok) for r in rows]
        sp = SamplingParams(n=nsamp, temperature=0.7, top_p=0.95, max_tokens=max_tokens, stop=stops, seed=42)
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
            p1 += pass_at_k(nsamp, c_ok, 1)
            pk += pass_at_k(nsamp, c_ok, nsamp)
        n_p = len(rows)
        res[sname] = {
            "pass@1": round(p1 / n_p, 4),
            f"pass@{nsamp}": round(pk / n_p, 4),
            "loop_rate": round(n_loop / total, 4),
            "boxed_rate": round(n_box / total, 4),
            "code_share": round(n_code / total, 4),
            "code_acc": round(n_code_ok / max(1, n_code), 4),
            "nl_noloop_share": round(n_nl_nl / total, 4),
            "nl_noloop_acc": round(n_nl_nl_ok / max(1, n_nl_nl), 4),
        }
        print(f"[bud-eval] {ckpt_dir.name} | {sname:14s} | p@1={res[sname]['pass@1']:.4f} loop={res[sname]['loop_rate']*100:5.2f}% code={res[sname]['code_share']*100:4.1f}%({res[sname]['code_acc']:.3f}) nl={res[sname]['nl_noloop_share']*100:4.1f}%({res[sname]['nl_noloop_acc']:.3f})", flush=True)
    del llm
    gc.collect()
    torch.cuda.empty_cache()

    # Clean math perplexity check on 100 MATH-500 gold solutions
    ppl_texts = [render_prompt(r["problem"], family, "chat", tok) + r.get("solution", "") for r in m500[:100] if r.get("solution")]
    mdl = AutoModelForCausalLM.from_pretrained(str(ckpt_dir), torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    mdl.eval()
    nll_sum = 0.0
    tok_sum = 0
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
    print(f"[bud-eval] {ckpt_dir.name} | clean_math_ppl={res['clean_math_ppl']:.4f}", flush=True)
    del mdl
    gc.collect()
    torch.cuda.empty_cache()
    return res


def run_bud_train(args: argparse.Namespace) -> None:
    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_name = f"{args.tag}_{args.arm}_s{args.seed}"
    ckpt_dir = out_dir / "ckpts" / run_name
    eval_path = out_dir / f"eval_{run_name}.json"
    done_flag = ckpt_dir / "DONE"

    if eval_path.exists() and done_flag.exists() and not args.overwrite:
        print(f"[bud] Already complete: {eval_path}", flush=True)
        return

    rankings_path = Path(args.rankings_json) if args.rankings_json else (out_dir / f"rankings_{args.tag}.json")
    rankings = compute_or_load_rankings(args.base_model, args.trained_ckpt, args.family, Path(args.rollouts_jsonl), rankings_path)

    if not done_flag.exists() or args.overwrite:
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"

        pool = load_edge_train_pool()
        rng = random.Random(args.seed)
        records = []
        for _ in range(max(4, (args.steps * 16) // max(1, len(pool)) + 2)):
            sh = list(pool)
            rng.shuffle(sh)
            for row in sh:
                records.append({"prompt": render_prompt(row["problem"], args.family, "chat", tok), "answer": str(row["answer"])})
        ds = Dataset.from_list(records)

        is_sparse_bud = args.arm.startswith("bud_")
        # Sparse bud keeps frozen weights in bf16 (tiny VRAM even at 7B/9B!) and ONLY unfrozen target layers in fp32!
        # Prune-then-fullft uses float32 master weights identically to W1.
        load_dtype = torch.bfloat16 if is_sparse_bud else torch.float32
        model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=load_dtype, trust_remote_code=True)
        layers, _ = get_transformer_layers(model)

        if args.arm == "bud_grad_256":
            selected = rankings["grad_attr"][: args.k]
            lr = args.bud_lr
        elif args.arm == "bud_random_256":
            selected = rankings["random_late"][: args.k]
            lr = args.bud_lr
        elif args.arm == "bud_static_256":
            selected = rankings["static_dw"][: args.k]
            lr = args.bud_lr
        elif args.arm == "prune_then_fullft":
            selected = rankings["grad_attr"][: args.k]
            lr = args.fullft_lr
        elif args.arm == "prune_only":
            selected = rankings["grad_attr"][: args.k]
            lr = 0.0
        else:
            raise ValueError(f"Unknown arm: {args.arm}")

        by_layer: dict[int, list[int]] = defaultdict(list)
        for l, j in selected:
            by_layer[int(l)].append(int(j))

        # Step 1 ("Cut off the dead/harmful branch"): Zero out down_proj[:, j] for the selected neurons!
        # For bud_grad_256 & prune_then_fullft & prune_only, we prune grad_attr loop neurons first.
        # For bud_random_256 / bud_static_256, we re-purpose those exact 256 slots (zeroing down_proj[:,j] as fresh bud).
        with torch.no_grad():
            for l, js in by_layer.items():
                idx_t = torch.tensor(js, dtype=torch.long)
                layers[l].mlp.down_proj.weight[:, idx_t] = 0.0
                if is_sparse_bud:
                    # Keep gate_proj & up_proj intact (or slight perturbation) so bud starts at the clean pruned optimum!
                    pass

        n_trainable_slots = 0
        grad_hooks = []
        if is_sparse_bud:
            for p in model.parameters():
                p.requires_grad = False
            for l, js in by_layer.items():
                mlp = layers[l].mlp
                # Upcast ONLY the touched MLP projections to float32 so zero bf16 ULP underflow!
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

                def _mk_hook(mask_cpu):
                    def _hk(grad):
                        return grad * mask_cpu.to(grad.device, dtype=grad.dtype)
                    return _hk

                grad_hooks.append(mlp.gate_proj.weight.register_hook(_mk_hook(row_mask)))
                grad_hooks.append(mlp.up_proj.weight.register_hook(_mk_hook(row_mask)))
                grad_hooks.append(mlp.down_proj.weight.register_hook(_mk_hook(col_mask)))
                n_trainable_slots += len(js) * (mlp.gate_proj.in_features + mlp.up_proj.in_features + mlp.down_proj.out_features)
            total_params = sum(p.numel() for p in model.parameters())
            print(f"[bud] SPARSE BUD {run_name}: training {len(selected)} neurons = {n_trainable_slots:,} / {total_params:,} params ({100.0*n_trainable_slots/total_params:.4f}%) across {len(by_layer)} layers at lr={lr}", flush=True)
        elif args.arm == "prune_then_fullft":
            print(f"[bud] PRUNE-THEN-FULLFT {run_name}: zeroed {len(selected)} grad_attr neurons, training full fp32 model at lr={lr}", flush=True)

        ckpt_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        if args.arm != "prune_only":
            model.config.use_cache = False
            model.gradient_checkpointing_enable()

            def gt_reward(completions, answer=None, **kwargs):
                texts = [c[0]["content"] if isinstance(c, list) else str(c) for c in completions]
                golds = answer if answer is not None else [""] * len(texts)
                return [1.0 if grade_completion(t, str(g))[0] else 0.0 for t, g in zip(texts, golds)]

            cfg_kwargs = dict(
                output_dir=str(ckpt_dir),
                learning_rate=lr,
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

            grpo_cfg = GRPOConfig(**valid_kwargs)
            trainer_kwargs = dict(model=model, reward_funcs=[gt_reward], args=grpo_cfg, train_dataset=ds, processing_class=tok)
            tsig = inspect.signature(GRPOTrainer.__init__)
            if "processing_class" not in tsig.parameters:
                trainer_kwargs["tokenizer"] = trainer_kwargs.pop("processing_class")

            trainer = GRPOTrainer(**trainer_kwargs)
            trainer.train()
            for hk in grad_hooks:
                hk.remove()
            del trainer

        dt = time.time() - t0
        model.to(torch.bfloat16)
        model.save_pretrained(ckpt_dir)
        tok.save_pretrained(ckpt_dir)
        for sub in ckpt_dir.glob("checkpoint-*"):
            shutil.rmtree(sub, ignore_errors=True)
        done_flag.write_text(json.dumps({"elapsed_s": round(dt, 1), "n_trainable_slots": n_trainable_slots, "args": vars(args)}, indent=2))
        del model
        gc.collect()
        torch.cuda.empty_cache()

    ev = eval_full_suite(ckpt_dir, args.family, max_tokens=1536)
    out = {"run_name": run_name, "args": vars(args), "eval": ev}
    eval_path.write_text(json.dumps(out, indent=2))
    print(f"[bud] SAVED -> {eval_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["unembed_audit", "bud_train"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--family", choices=["qwen", "llama", "gemma"], default="qwen")
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--trained-ckpt", required=True)
    ap.add_argument("--rollouts-jsonl", required=True)
    ap.add_argument("--rankings-json", default="")
    ap.add_argument("--out-dir", default=str(ROOT / "results_pragya" / "budding_surgical"))
    ap.add_argument("--arm", choices=["bud_grad_256", "bud_random_256", "bud_static_256", "prune_then_fullft", "prune_only"], default="bud_grad_256")
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--bud-lr", type=float, default=5e-5)
    ap.add_argument("--fullft-lr", type=float, default=1e-6)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.mode == "unembed_audit":
        run_unembed_audit(args)
    else:
        run_bud_train(args)


if __name__ == "__main__":
    main()
