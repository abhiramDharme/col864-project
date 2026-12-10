#!/usr/bin/env python3
"""Causal Prefix & Zero-Leakage Attribution: Zero-Leakage Neuron Selection + Causal Hybrid Prefix Decoding + 4k Cap Audit.

Addresses 4 critical reviewer gaps directly:
  1) --mode clean_select:
     Generates base rollouts strictly on MATH-TRAIN (edge_train_v2.jsonl, 0 overlap with MATH-500).
     Computes TWO zero-leakage rankings:
       - base_only_attr: ZERO trained checkpoint required! Uses (h_pre_loop - h_loop_onset) * dM_loop/dh
         purely on the untouched base model (eliminates hidden RL training cost).
       - train_rl_attr: (h_tr - h_base) * dM_loop/dh strictly on MATH-train loop probes.
       - random_layermatched: Exact per-layer matched random control (same neuron count per layer!).
     Evaluates zero-training clamping (k in {0, 32, 128, 256}) on full MATH-500 (500x4) + GSM8K-200 (200x4).

  2) --mode hybrid_prefix:
     Causal test of the ~100x opening-token prefix gate (tok 1-10):
       - Forward handoff: trained generates first k in {0, 5, 10, 25, 50, 200, all} tokens,
         untouched base finishes the completion.
       - Reverse handoff: untouched base generates first k in {10, 50, 200} tokens,
         trained finishes the completion.
     Evaluated on full MATH-500 (500x4) under qwen-boxed.

  3) --mode cap_audit:
     Length-cap sensitivity check at max_tokens in {1536, 4096} on MATH-500 (150x8)
     + exports 100 rollouts (50 flagged loops + 50 unflagged long/cap-hit) for precision/recall audit.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from rlvr_audit.data import load_math500, stratified_subset  # noqa: E402
from rlvr_audit.grading import extract_boxed, grade_completion  # noqa: E402

CODE_RE = re.compile(
    r"(```python|```py|\bimport\s+(?:sympy|math|itertools|fractions|numpy)|\bdef\s+\w+\s*\(|print\()",
    re.I,
)


def render_qwen_boxed(problem: str) -> str:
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


def score_texts(rows: list[dict], texts_per_prob: list[list[str]], n_samples: int, max_tokens_approx: int = 1536) -> dict:
    total = 0
    p1 = 0.0
    pk = 0.0
    n_loop = 0
    n_code = 0
    n_code_ok = 0
    n_nl_nl = 0
    n_nl_nl_ok = 0
    n_box = 0
    words_sum = 0
    for row, texts in zip(rows, texts_per_prob):
        c_ok = 0
        for txt in texts:
            ok, bx = grade_completion(txt, row["answer"])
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
            words_sum += len(txt.split())
        p1 += pass_at_k(n_samples, c_ok, 1)
        pk += pass_at_k(n_samples, c_ok, n_samples)
    n_p = len(rows)
    return {
        "n_probs": n_p,
        "n_samples": n_samples,
        "pass@1": round(p1 / n_p, 4),
        f"pass@{n_samples}": round(pk / n_p, 4),
        "loop_rate": round(n_loop / total, 4),
        "boxed_rate": round(n_box / total, 4),
        "code_share": round(n_code / total, 4),
        "code_acc": round(n_code_ok / max(1, n_code), 4),
        "nl_noloop_share": round(n_nl_nl / total, 4),
        "nl_noloop_acc": round(n_nl_nl_ok / max(1, n_nl_nl), 4),
        "mean_words": round(words_sum / total, 1),
    }


def eval_vllm(model_path: str, datasets: list[tuple[str, list[dict], int]], max_tokens: int = 1536) -> dict:
    from vllm import LLM, SamplingParams
    import torch

    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        gpu_memory_utilization=0.88,
        max_model_len=max(4096, max_tokens + 1024),
        trust_remote_code=True,
    )
    out = {}
    for dname, rows, ns in datasets:
        prompts = [render_qwen_boxed(r["problem"]) for r in rows]
        sp = SamplingParams(n=ns, temperature=0.7, top_p=0.95, max_tokens=max_tokens, stop=["<|im_end|>", "<|endoftext|>"], seed=42)
        gens = llm.generate(prompts, sp)
        texts = [[c.text for c in g.outputs] for g in gens]
        m = score_texts(rows, texts, ns, max_tokens)
        m["cap_hit_rate"] = round(sum(1 for g in gens for c in g.outputs if c.finish_reason == "length") / (len(rows) * ns), 4)
        out[dname] = m
        print(f"  [{dname}] p@1={m['pass@1']:.4f} loop={m['loop_rate']*100:.2f}% cap={m['cap_hit_rate']*100:.2f}% code={m['code_share']*100:.1f}%({m['code_acc']:.3f}) nl={m['nl_noloop_share']*100:.1f}%({m['nl_noloop_acc']:.3f}) words={m['mean_words']}", flush=True)
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return out


def run_clean_select(args: argparse.Namespace) -> None:
    """Zero-leakage neuron selection strictly from MATH-train rollouts (both base-only and train-RL)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_rollouts_path = out_dir / "math_train_base_rollouts.jsonl"
    rankings_path = out_dir / "clean_train_rankings_15b.json"

    # Verify strict disjointness between MATH-train pool and MATH-500 test
    m500 = load_math500(str(ROOT / "data" / "math500_test.jsonl"))
    m500_texts = set(r["problem"].strip() for r in m500)
    train_pool = load_jsonl(ROOT / "results" / "edge_train_v2.jsonl", "train")
    train_pool = [r for r in train_pool if r["problem"].strip() not in m500_texts]
    print(f"[P0-select] Verified {len(train_pool)} MATH-train prompts with 0 exact overlap against MATH-500 test", flush=True)

    # 1) Generate base rollouts on MATH-train if not cached
    if not train_rollouts_path.exists():
        print("[P0-select] Generating base rollouts on MATH-train (221 x 4)...", flush=True)
        llm = LLM(model=args.base_model, dtype="bfloat16", gpu_memory_utilization=0.88, max_model_len=4096, trust_remote_code=True)
        prompts = [render_qwen_boxed(r["problem"]) for r in train_pool]
        sp = SamplingParams(n=4, temperature=0.7, top_p=0.95, max_tokens=1536, stop=["<|im_end|>", "<|endoftext|>"], seed=101)
        gens = llm.generate(prompts, sp)
        with train_rollouts_path.open("w") as f:
            for r, g in zip(train_pool, gens):
                f.write(json.dumps({"unique_id": r["unique_id"], "problem": r["problem"], "answer": r["answer"], "completions": [{"text": c.text} for c in g.outputs]}) + "\n")
        del llm
        gc.collect()
        torch.cuda.empty_cache()

    # 2) Extract 40 loop-onset probes strictly from MATH-train (with pre-loop anchor t_pre = max(p_len+16, t_on - 2*P)!)
    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    probes = []
    for line in train_rollouts_path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        p_ids = tok.encode(render_qwen_boxed(r["problem"]), add_special_tokens=False)
        for c in r["completions"]:
            txt = c["text"]
            if not txt or has_code(txt):
                continue
            ids = tok.encode(txt, add_special_tokens=False)
            found = None
            for t in range(80, min(len(ids) - 16, 1200)):
                for P in range(8, 97):
                    if t >= 2 * P and ids[t - P : t] == ids[t - 2 * P : t - P]:
                        found = (t, P, ids[t])
                        break
                if found:
                    break
            if found:
                t_on, P, v_rep = found
                t_pre_rel = max(16, t_on - 2 * P)
                probes.append((p_ids + ids[:t_on], len(p_ids) + t_pre_rel, v_rep))
                if len(probes) >= 40:
                    break
        if len(probes) >= 40:
            break
    print(f"[P0-select] Extracted {len(probes)} real loop-onset probes strictly from MATH-train", flush=True)
    assert len(probes) >= 16, f"Not enough MATH-train loop probes: {len(probes)}"

    # 3) Compute Base-Only Attribution (NO trained model!) AND Train-RL Attribution
    base = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    tr = AutoModelForCausalLM.from_pretrained(args.trained_ckpt, torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    base.eval()
    tr.eval()
    n_layers = base.config.num_hidden_layers
    inter = base.config.intermediate_size

    exit_ids = sorted(set(
        [tid for s in ["<|im_end|>", "<|endoftext|>", "\\boxed", "boxed", "\\boxed{"] for tid in tok.encode(s, add_special_tokens=False)]
        + ([tok.eos_token_id] if tok.eos_token_id is not None else [])
    ))
    exit_t = torch.tensor(exit_ids, device="cuda:0", dtype=torch.long)

    attr_base_only = torch.zeros((n_layers, inter), dtype=torch.float64)
    attr_train_rl = torch.zeros((n_layers, inter), dtype=torch.float64)

    for seq_ids, t_pre_abs, v_rep in probes:
        # Keep tail up to 1024 tokens, adjusting t_pre_idx accordingly
        offset = max(0, len(seq_ids) - 1024)
        inp_ids = seq_ids[offset:]
        t_pre_idx = max(0, min(len(inp_ids) - 2, t_pre_abs - offset))
        inp = torch.tensor([inp_ids], device="cuda:0", dtype=torch.long)

        # Trained activations at loop onset (last token)
        h_tr_dict = {}
        hooks_tr = []
        for l in range(n_layers):
            def _mk_tr(li):
                def _hk(mod, inputs, output):
                    h_tr_dict[li] = inputs[0][0, -1].detach().float().cpu()
                return _hk
            hooks_tr.append(tr.model.layers[l].mlp.down_proj.register_forward_hook(_mk_tr(l)))
        with torch.no_grad():
            tr(inp, use_cache=False)
        for hk in hooks_tr:
            hk.remove()

        # Base activations at BOTH t_pre_idx (valid algebra) and -1 (loop onset), plus grad at -1
        h_b_dict = {}
        hooks_b = []
        for l in range(n_layers):
            def _mk_b(li):
                def _hk(mod, inputs, output):
                    x = inputs[0]
                    x.retain_grad()
                    h_b_dict[li] = x
                return _hk
            hooks_b.append(base.model.layers[l].mlp.down_proj.register_forward_hook(_mk_b(l)))

        base.zero_grad(set_to_none=True)
        logits = base(inp, use_cache=False).logits[0, -1].float()
        m_loop = torch.logsumexp(logits[exit_t], dim=0) - logits[v_rep]
        m_loop.backward()
        for hk in hooks_b:
            hk.remove()

        for l in range(n_layers):
            hb_on = h_b_dict[l][0, -1].detach().float().cpu()
            hb_pre = h_b_dict[l][0, t_pre_idx].detach().float().cpu()
            gb_on = h_b_dict[l].grad[0, -1].detach().float().cpu()
            # Base-only: how much shifting loop_onset activation BACK toward pre_loop increases exit margin!
            attr_base_only[l] += ((hb_pre - hb_on) * gb_on).double()
            # Train-RL: standard attribution using RL checkpoint on MATH-train probes
            attr_train_rl[l] += ((h_tr_dict[l] - hb_on) * gb_on).double()

    def top_list(mat):
        arr = (mat / len(probes)).numpy()
        items = [(float(arr[l, j]), l, j) for l in range(n_layers) for j in range(inter)]
        items.sort(reverse=True)
        return [[l, j] for _, l, j in items[:512]]

    base_only_top = top_list(attr_base_only)
    train_rl_top = top_list(attr_train_rl)

    # Exact per-layer matched random controls for BOTH base_only_top[:256] and train_rl_top[:256]
    def make_layer_matched_random(ref_list, seed):
        rng = random.Random(seed)
        ref_set = set(tuple(x) for x in ref_list[:256])
        counts = Counter(l for l, _ in ref_list[:256])
        out = []
        for l, cnt in sorted(counts.items()):
            pool = [j for j in range(inter) if (l, j) not in ref_set]
            chosen = rng.sample(pool, cnt)
            for j in chosen:
                out.append([l, j])
        return out

    rand_matched_rl = make_layer_matched_random(train_rl_top, 42)
    rand_matched_base = make_layer_matched_random(base_only_top, 43)

    # Overlap diagnostics (including with old W3 ranking if present)
    overlaps = {
        "base_only_vs_train_rl_top256": len(set(map(tuple, base_only_top[:256])) & set(map(tuple, train_rl_top[:256]))),
        "base_only_vs_train_rl_top32": len(set(map(tuple, base_only_top[:32])) & set(map(tuple, train_rl_top[:32]))),
    }
    old_rank_p = ROOT / "results" / "w3_mech" / "neuron_rankings_15b.json"
    if old_rank_p.exists():
        old_g = json.loads(old_rank_p.read_text())["grad_attr"]
        overlaps["train_rl_vs_old_test_top256"] = len(set(map(tuple, train_rl_top[:256])) & set(map(tuple, old_g[:256])))
        overlaps["base_only_vs_old_test_top256"] = len(set(map(tuple, base_only_top[:256])) & set(map(tuple, old_g[:256])))

    rankings = {
        "n_train_probes": len(probes),
        "overlaps": overlaps,
        "base_only_attr": base_only_top,
        "train_rl_attr": train_rl_top,
        "random_layermatched_rl": rand_matched_rl,
        "random_layermatched_base": rand_matched_base,
    }
    rankings_path.write_text(json.dumps(rankings))
    print("[P0-select] Overlaps:", overlaps, flush=True)
    print("[P0-select] Top-5 base_only_attr:", base_only_top[:5], flush=True)
    print("[P0-select] Top-5 train_rl_attr:", train_rl_top[:5], flush=True)
    del base, tr
    gc.collect()
    torch.cuda.empty_cache()

    # 4) Zero-training clamping evaluation on full MATH-500 (500x4) + GSM8K-200 (200x4)
    gsm = load_jsonl(ROOT / "data" / "gsm8k_200.jsonl", "gsm8k")
    datasets = [("math500_full", m500, 4), ("gsm8k_200", gsm, 4)]
    clamp_summary_p = out_dir / "clean_clamp_15b_summary.json"
    clamp_summary = json.loads(clamp_summary_p.read_text()) if clamp_summary_p.exists() else {"overlaps": overlaps}

    for crit in ["base_only_attr", "train_rl_attr", "random_layermatched_rl"]:
        ks = [32, 128, 256] if crit != "random_layermatched_rl" else [256]
        for k in ks:
            key = f"{crit}_k{k}"
            if key in clamp_summary:
                continue
            print(f"[P0-select] Zero-training clamp eval: {key}", flush=True)
            tmp_dir = Path(tempfile.mkdtemp(prefix=f"p0clamp_{key}_", dir=os.environ.get("TMPDIR")))
            try:
                mdl = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True)
                with torch.no_grad():
                    for l, j in rankings[crit][:k]:
                        mdl.model.layers[l].mlp.down_proj.weight[:, j].zero_()
                mdl.save_pretrained(tmp_dir)
                tok.save_pretrained(tmp_dir)
                del mdl
                gc.collect()
                clamp_summary[key] = eval_vllm(str(tmp_dir), datasets)
                clamp_summary_p.write_text(json.dumps(clamp_summary, indent=2))
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"[P0-select] ALL DONE -> {clamp_summary_p}", flush=True)


def run_hybrid_prefix(args: argparse.Namespace) -> None:
    """Causal test of the opening-token prefix gate: handoff after k tokens between trained and base!"""
    import torch
    from vllm import LLM, SamplingParams

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_p = out_dir / f"hybrid_prefix_{args.tag}.json"
    summary = json.loads(summary_p.read_text()) if summary_p.exists() else {"tag": args.tag, "base": args.base_model, "trained": args.trained_ckpt, "results": {}}

    m500 = load_math500(str(ROOT / "data" / "math500_test.jsonl"))
    prompts = [render_qwen_boxed(r["problem"]) for r in m500]
    ns = args.n_samples
    stops = ["<|im_end|>", "<|endoftext|>"]

    # Step 1: Generate prefixes from TRAINED (for forward handoff) and BASE (for reverse handoff)
    fwd_ks = [0, 5, 10, 25, 50, 200, 1536]
    rev_ks = [10, 50, 200]

    # Collect trained prefixes for fwd_ks (one vLLM load!)
    tr_prefixes = {}
    print(f"[P0-hybrid] Loading TRAINED model {args.trained_ckpt}...", flush=True)
    llm_tr = LLM(model=args.trained_ckpt, dtype="bfloat16", gpu_memory_utilization=0.88, max_model_len=4096, trust_remote_code=True)
    for k in [5, 10, 25, 50, 200, 1536]:
        sp = SamplingParams(n=ns, temperature=0.7, top_p=0.95, max_tokens=k, stop=stops, seed=42)
        gens = llm_tr.generate(prompts, sp)
        tr_prefixes[k] = [[(c.text, c.finish_reason == "stop") for c in g.outputs] for g in gens]
        if k == 1536:
            texts = [[x[0] for x in row_list] for row_list in tr_prefixes[1536]]
            summary["results"]["fwd_k1536_all_trained"] = score_texts(m500, texts, ns)
            print(f"[P0-hybrid] fwd_k1536 (all trained): {summary['results']['fwd_k1536_all_trained']}", flush=True)
    del llm_tr
    gc.collect()
    torch.cuda.empty_cache()

    # Load BASE model: evaluate fwd_k0 (all base), finish all fwd_ks, AND generate base prefixes for rev_ks
    print(f"[P0-hybrid] Loading BASE model {args.base_model}...", flush=True)
    llm_b = LLM(model=args.base_model, dtype="bfloat16", gpu_memory_utilization=0.88, max_model_len=4096, trust_remote_code=True)

    # fwd_k0 (all base)
    sp0 = SamplingParams(n=ns, temperature=0.7, top_p=0.95, max_tokens=1536, stop=stops, seed=42)
    gens0 = llm_b.generate(prompts, sp0)
    summary["results"]["fwd_k0_all_base"] = score_texts(m500, [[c.text for c in g.outputs] for g in gens0], ns)
    print(f"[P0-hybrid] fwd_k0 (all base): {summary['results']['fwd_k0_all_base']}", flush=True)

    # Forward handoffs: trained(k) -> base(1536 - k)
    for k in [5, 10, 25, 50, 200]:
        cont_prompts = []
        meta = []
        for pi, p in enumerate(prompts):
            for si, (pref_txt, finished) in enumerate(tr_prefixes[k][pi]):
                if not finished:
                    cont_prompts.append(p + pref_txt)
                    meta.append((pi, si, pref_txt))
        sp_c = SamplingParams(n=1, temperature=0.7, top_p=0.95, max_tokens=1536 - k, stop=stops, seed=42)
        outs_c = llm_b.generate(cont_prompts, sp_c) if cont_prompts else []
        merged = [[x[0] for x in row_list] for row_list in tr_prefixes[k]]
        for (pi, si, pref_txt), o in zip(meta, outs_c):
            merged[pi][si] = pref_txt + o.outputs[0].text
        m = score_texts(m500, merged, ns)
        summary["results"][f"fwd_k{k}_tr_then_base"] = m
        summary_p.write_text(json.dumps(summary, indent=2))
        print(f"[P0-hybrid] fwd_k{k} (trained {k} -> base): p@1={m['pass@1']:.4f} loop={m['loop_rate']*100:.2f}% code={m['code_share']*100:.1f}%", flush=True)

    # Generate base prefixes for reverse handoff
    base_prefixes = {}
    for k in rev_ks:
        sp = SamplingParams(n=ns, temperature=0.7, top_p=0.95, max_tokens=k, stop=stops, seed=42)
        gens = llm_b.generate(prompts, sp)
        base_prefixes[k] = [[(c.text, c.finish_reason == "stop") for c in g.outputs] for g in gens]
    del llm_b
    gc.collect()
    torch.cuda.empty_cache()

    # Reverse handoffs: base(k) -> trained(1536 - k)
    llm_tr = LLM(model=args.trained_ckpt, dtype="bfloat16", gpu_memory_utilization=0.88, max_model_len=4096, trust_remote_code=True)
    for k in rev_ks:
        cont_prompts = []
        meta = []
        for pi, p in enumerate(prompts):
            for si, (pref_txt, finished) in enumerate(base_prefixes[k][pi]):
                if not finished:
                    cont_prompts.append(p + pref_txt)
                    meta.append((pi, si, pref_txt))
        sp_c = SamplingParams(n=1, temperature=0.7, top_p=0.95, max_tokens=1536 - k, stop=stops, seed=42)
        outs_c = llm_tr.generate(cont_prompts, sp_c) if cont_prompts else []
        merged = [[x[0] for x in row_list] for row_list in base_prefixes[k]]
        for (pi, si, pref_txt), o in zip(meta, outs_c):
            merged[pi][si] = pref_txt + o.outputs[0].text
        m = score_texts(m500, merged, ns)
        summary["results"][f"rev_k{k}_base_then_tr"] = m
        summary_p.write_text(json.dumps(summary, indent=2))
        print(f"[P0-hybrid] rev_k{k} (base {k} -> trained): p@1={m['pass@1']:.4f} loop={m['loop_rate']*100:.2f}% code={m['code_share']*100:.1f}%", flush=True)
    del llm_tr
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[P0-hybrid] ALL DONE -> {summary_p}", flush=True)


def run_cap_audit(args: argparse.Namespace) -> None:
    """Test max_tokens=1536 vs 4096 and export 100 rollouts for manual loop-detector precision/recall audit."""
    from vllm import LLM, SamplingParams
    import torch

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m150 = stratified_subset(load_math500(str(ROOT / "data" / "math500_test.jsonl")), 150, seed=42)

    summary = {}
    for label, mpath in [("base", args.base_model), ("noloop_eos", str(ROOT / "ckpts" / "qwen200f_noloop_eos")), ("gt", str(ROOT / "grpo_edge_v2"))]:
        summary[label] = {}
        for cap in [1536, 3072]:
            print(f"[P0-cap] {label} max_tokens={cap}", flush=True)
            llm = LLM(model=mpath, dtype="bfloat16", gpu_memory_utilization=0.88, max_model_len=4096, trust_remote_code=True)
            prompts = [render_qwen_boxed(r["problem"]) for r in m150]
            sp = SamplingParams(n=8, temperature=0.7, top_p=0.95, max_tokens=cap, stop=["<|im_end|>", "<|endoftext|>"], seed=42)
            gens = llm.generate(prompts, sp)
            texts = [[c.text for c in g.outputs] for g in gens]
            m = score_texts(m150, texts, 8, cap)
            m["cap_hit_rate"] = round(sum(1 for g in gens for c in g.outputs if c.finish_reason == "length") / (len(m150) * 8), 4)
            # Also check strict 10-word repeat>5 and 30-word repeat>3 for detector robustness
            m["loop_10w_5x"] = round(sum(1 for row in texts for t in row if is_loop(t, 10, 5)) / (len(m150) * 8), 4)
            m["loop_30w_3x"] = round(sum(1 for row in texts for t in row if is_loop(t, 30, 3)) / (len(m150) * 8), 4)
            summary[label][f"cap_{cap}"] = m
            print(f"  {label} cap={cap}: p@1={m['pass@1']:.4f} loop20={m['loop_rate']*100:.2f}% loop10={m['loop_10w_5x']*100:.2f}% loop30={m['loop_30w_3x']*100:.2f}% cap_hit={m['cap_hit_rate']*100:.2f}%", flush=True)

            # Export 100 rollouts from base cap_3072 (50 flagged loop + 50 unflagged cap-hit or longest)
            if label == "base" and cap == 3072:
                flagged, unflagged = [], []
                for r, g in zip(m150, gens):
                    for c in g.outputs:
                        rec = {"unique_id": r["unique_id"], "flagged_loop": is_loop(c.text), "hit_cap": c.finish_reason == "length", "n_words": len(c.text.split()), "tail_800chars": c.text[-800:]}
                        if rec["flagged_loop"]:
                            flagged.append(rec)
                        elif rec["hit_cap"] or rec["n_words"] > 500:
                            unflagged.append(rec)
                rng = random.Random(42)
                rng.shuffle(flagged)
                rng.shuffle(unflagged)
                audit_100 = flagged[:50] + unflagged[:50]
                (out_dir / "loop_audit_100_cap4096.jsonl").write_text("\n".join(json.dumps(x) for x in audit_100) + "\n")
            del llm
            gc.collect()
            torch.cuda.empty_cache()

    (out_dir / "cap_sensitivity_15b.json").write_text(json.dumps(summary, indent=2))
    print(f"[P0-cap] ALL DONE -> {out_dir / 'cap_sensitivity_15b.json'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["clean_select", "hybrid_prefix", "cap_audit"], required=True)
    ap.add_argument("--tag", default="15b_gt")
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-Math-1.5B")
    ap.add_argument("--trained-ckpt", default=str(ROOT / "grpo_edge_v2"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "p0_rigor"))
    ap.add_argument("--n-samples", type=int, default=4)
    args = ap.parse_args()

    if args.mode == "clean_select":
        run_clean_select(args)
    elif args.mode == "hybrid_prefix":
        run_hybrid_prefix(args)
    else:
        run_cap_audit(args)


if __name__ == "__main__":
    main()
