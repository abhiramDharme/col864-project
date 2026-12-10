#!/usr/bin/env python3
"""Experiment W3:
  1) --mode graft_7b: Post-hoc MLP-only vs Attention-only weight grafting on
     Qwen2.5-Math-7B (gt and boxed_codeneutral) evaluated on full MATH-500
     (500x4) and MATH-Perturb Hard (100x8).
  2) --mode topk_clamp: Full-benchmark zero-training causal neuron clamping
     dose-response on untouched Qwen2.5-Math-1.5B base across k in
     {0, 2, 8, 32, 128, 256} comparing:
       - grad_attr (loop-onset gradient attribution from noloop_eos)
       - static_dw (static ||Delta W|| Frobenius norm)
       - random_late (layer-matched random L23-27 control)
     on full MATH-500 (500x4) + GSM8K-200 (200x4) + clean math perplexity.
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

from col864_eval.data import load_math500  # noqa: E402
from col864_eval.grade import extract_boxed, grade_completion  # noqa: E402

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


def score_generations(rows: list[dict], all_texts: list[list[str]], n_samples: int) -> dict:
    total = 0
    p1 = 0.0
    pk = 0.0
    n_loop = 0
    n_code = 0
    n_code_ok = 0
    n_nl_nl = 0
    n_nl_nl_ok = 0
    n_box = 0
    for row, texts in zip(rows, all_texts):
        gold = row["answer"]
        c_ok = 0
        for txt in texts:
            ok, bx = grade_completion(txt, gold)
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
    }


def eval_vllm_model(model_path: str, datasets: list[tuple[str, list[dict], int]], max_tokens: int = 1536) -> dict:
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        gpu_memory_utilization=0.88,
        max_model_len=max(4096, max_tokens + 1024),
        trust_remote_code=True,
    )
    out = {}
    for dname, rows, n_samp in datasets:
        t0 = time.time()
        prompts = [render_qwen_boxed(r["problem"]) for r in rows]
        sp = SamplingParams(
            n=n_samp,
            temperature=0.7,
            top_p=0.95,
            max_tokens=max_tokens,
            stop=["<|im_end|>", "<|endoftext|>"],
            seed=42,
        )
        gens = llm.generate(prompts, sp)
        texts = [[c.text for c in g.outputs] for g in gens]
        m = score_generations(rows, texts, n_samp)
        m["elapsed_s"] = round(time.time() - t0, 1)
        out[dname] = m
        print(f"  [{dname}] p@1={m['pass@1']:.4f} loop={m['loop_rate']*100:.2f}% code={m['code_share']*100:.1f}%({m['code_acc']:.3f}) nl={m['nl_noloop_share']*100:.1f}%({m['nl_noloop_acc']:.3f}) ({m['elapsed_s']}s)", flush=True)
    del llm
    gc.collect()
    import torch
    torch.cuda.empty_cache()
    return out


def build_grafted_checkpoint(base_model: str, trained_model: str, keep_mode: str, dst_dir: Path) -> None:
    """Create a grafted checkpoint keeping only MLP or only Attention deltas from trained_model."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[graft] Building {keep_mode} graft from {trained_model} onto {base_model} -> {dst_dir}", flush=True)
    base = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True)
    tr = AutoModelForCausalLM.from_pretrained(trained_model, torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True)
    sd_b = base.state_dict()
    sd_t = tr.state_dict()

    n_copied = 0
    for k in sd_b.keys():
        is_mlp = ".mlp." in k
        is_attn = ".self_attn." in k
        if (keep_mode == "mlp_only" and is_mlp) or (keep_mode == "attn_only" and is_attn):
            sd_b[k].copy_(sd_t[k])
            n_copied += 1

    dst_dir.mkdir(parents=True, exist_ok=True)
    base.save_pretrained(dst_dir)
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    tok.save_pretrained(dst_dir)
    print(f"[graft] Saved {keep_mode} ({n_copied} tensors grafted)", flush=True)
    del base, tr, sd_b, sd_t
    gc.collect()


def run_graft_7b(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "graft_7b_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    m500 = load_math500(str(ROOT / "data" / "math500_test.jsonl"))
    hard = load_jsonl_dataset(ROOT / "data" / "math_perturb_hard.jsonl", "hard")
    datasets = [("math500_full", m500, 4), ("perturb_hard", hard, 8)]

    base_model = args.base_model
    if "base" not in summary:
        print("[W3-graft7b] Evaluating Untrained Qwen2.5-Math-7B base...", flush=True)
        summary["base"] = eval_vllm_model(base_model, datasets)
        summary_path.write_text(json.dumps(summary, indent=2))

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for arm in arms:
        arm_path = str(ROOT / "ckpts" / arm)
        if not Path(arm_path).exists():
            print(f"[W3-graft7b] SKIP missing {arm_path}", flush=True)
            continue
        for variant in ["full", "mlp_only", "attn_only"]:
            key = f"{arm}__{variant}"
            if key in summary and not args.overwrite:
                print(f"[W3-graft7b] Already done: {key}", flush=True)
                continue
            print(f"[W3-graft7b] === {key} ===", flush=True)
            if variant == "full":
                summary[key] = eval_vllm_model(arm_path, datasets)
            else:
                tmp_dir = Path(tempfile.mkdtemp(prefix=f"graft_{variant}_", dir=os.environ.get("TMPDIR")))
                try:
                    build_grafted_checkpoint(base_model, arm_path, variant, tmp_dir)
                    summary[key] = eval_vllm_model(str(tmp_dir), datasets)
                finally:
                    shutil.rmtree(tmp_dir, ignore_errors=True)
            summary_path.write_text(json.dumps(summary, indent=2))
    print(f"[W3-graft7b] ALL DONE -> {summary_path}", flush=True)


def compute_neuron_rankings(base_model_name: str, trained_ckpt: str, out_dir: Path) -> dict[str, list[tuple[int, int]]]:
    """Compute exact (layer, neuron_idx) rankings for grad_attr, static_dw, and random_late."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cache_path = out_dir / "neuron_rankings_15b.json"
    if cache_path.exists():
        raw = json.loads(cache_path.read_text())
        return {k: [tuple(x) for x in v] for k, v in raw.items()}

    print("[W3-clamp] Computing grad_attr and static_dw neuron rankings on Qwen2.5-Math-1.5B...", flush=True)
    tok = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(base_model_name, torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    tr = AutoModelForCausalLM.from_pretrained(trained_ckpt, torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    base.eval()
    tr.eval()

    n_layers = base.config.num_hidden_layers
    inter_size = base.config.intermediate_size

    # 1) Static ||Delta W|| per MLP neuron (gate_proj + up_proj + down_proj column)
    static_scores = []
    with torch.no_grad():
        for l in range(n_layers):
            bm = base.model.layers[l].mlp
            tm = tr.model.layers[l].mlp
            dg = (tm.gate_proj.weight.float() - bm.gate_proj.weight.float()).norm(dim=1)
            du = (tm.up_proj.weight.float() - bm.up_proj.weight.float()).norm(dim=1)
            dd = (tm.down_proj.weight.float() - bm.down_proj.weight.float()).norm(dim=0)
            sc = (dg + du + dd).cpu().tolist()
            for j, val in enumerate(sc):
                static_scores.append((val, l, j))
    static_scores.sort(reverse=True)
    static_top = [(l, j) for _, l, j in static_scores[:512]]

    # 2) Dynamic gradient attribution patching on real base looping trajectories
    # Collect 32 real base loop-onset probes from W2 base rollouts (preferred) or saved results
    probes = []
    cand_files = [
        ROOT / "results_pragya" / "w2_templates" / "qwen15b_base_qwen-boxed_rollouts.jsonl",
    ] + sorted((ROOT / "results").glob("*base*math500*.jsonl")) + sorted((ROOT / "results_hpc").glob("*base*math500*.jsonl"))
    cand_files = [cf for cf in cand_files if cf.exists()]
    for cf in cand_files:
        for line in cf.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            prob = r.get("problem", "")
            for comp in r.get("completions", []):
                txt = comp if isinstance(comp, str) else comp.get("text", "")
                if not txt or has_code(txt):
                    continue
                ids = tok.encode(txt, add_special_tokens=False)
                # Find periodic repeat P in [8, 96]
                found = None
                for t in range(80, min(len(ids) - 16, 1200)):
                    for P in range(8, 97):
                        if t >= 2 * P and ids[t - P : t] == ids[t - 2 * P : t - P]:
                            found = (t, ids[t])
                            break
                    if found:
                        break
                if found:
                    p_ids = tok.encode(render_qwen_boxed(prob), add_special_tokens=False)
                    t_on, v_rep = found
                    probes.append((p_ids + ids[:t_on], v_rep))
                    if len(probes) >= 32:
                        break
            if len(probes) >= 32:
                break
        if len(probes) >= 32:
            break

    assert len(probes) >= 10, f"Too few loop-onset probes collected: {len(probes)} from {cand_files}"
    print(f"[W3-clamp] Collected {len(probes)} real loop-onset probes for gradient attribution", flush=True)
    # Build exit token ids
    exit_ids = set()
    for s in ["<|im_end|>", "<|endoftext|>", "\\boxed", "boxed", "\\boxed{"]:
        for tid in tok.encode(s, add_special_tokens=False):
            exit_ids.add(tid)
    if tok.eos_token_id is not None:
        exit_ids.add(tok.eos_token_id)
    exit_t = torch.tensor(sorted(exit_ids), device="cuda:0", dtype=torch.long)

    # First-order attribution: Attr_{l,j} = (h_tr - h_base) * dM_loop / dh_base
    attr_acc = torch.zeros((n_layers, inter_size), dtype=torch.float64)
    for seq_ids, v_rep in probes:
        inp = torch.tensor([seq_ids[-1024:]], device="cuda:0", dtype=torch.long)
        # Capture trained activations at last token
        h_tr_dict = {}
        hooks_tr = []
        for l in range(n_layers):
            def _mk_tr(li):
                def _hook(mod, inputs, output):
                    h_tr_dict[li] = inputs[0][0, -1].detach().float().cpu()
                return _hook
            hooks_tr.append(tr.model.layers[l].mlp.down_proj.register_forward_hook(_mk_tr(l)))
        with torch.no_grad():
            tr(inp, use_cache=False)
        for hk in hooks_tr:
            hk.remove()

        # Capture base activations + gradients w.r.t. M_loop
        h_b_dict = {}
        hooks_b = []
        for l in range(n_layers):
            def _mk_b(li):
                def _hook(mod, inputs, output):
                    x = inputs[0]
                    x.retain_grad()
                    h_b_dict[li] = x
                return _hook
            hooks_b.append(base.model.layers[l].mlp.down_proj.register_forward_hook(_mk_b(l)))

        base.zero_grad(set_to_none=True)
        logits = base(inp, use_cache=False).logits[0, -1].float()
        m_loop = torch.logsumexp(logits[exit_t], dim=0) - logits[v_rep]
        m_loop.backward()
        for hk in hooks_b:
            hk.remove()

        for l in range(n_layers):
            hb = h_b_dict[l][0, -1].detach().float().cpu()
            gb = h_b_dict[l].grad[0, -1].detach().float().cpu()
            dh = h_tr_dict[l] - hb
            attr_acc[l] += (dh * gb).double()

    attr_mean = (attr_acc / max(1, len(probes))).numpy()
    grad_list = []
    for l in range(n_layers):
        for j in range(inter_size):
            grad_list.append((float(attr_mean[l, j]), l, j))
    grad_list.sort(reverse=True)
    grad_top = [(l, j) for _, l, j in grad_list[:512]]

    # 3) Random late-layer (L23-27) control (excluding top-64 grad neurons)
    rng = random.Random(12345)
    excl = set(grad_top[:64])
    late_pool = [(l, j) for l in range(max(0, n_layers - 5), n_layers) for j in range(inter_size) if (l, j) not in excl]
    rng.shuffle(late_pool)
    rand_top = late_pool[:512]

    rankings = {
        "grad_attr": grad_top,
        "static_dw": static_top,
        "random_late": rand_top,
    }
    cache_path.write_text(json.dumps(rankings))
    print("[W3-clamp] Top-5 grad_attr:", grad_top[:5], flush=True)
    print("[W3-clamp] Top-5 static_dw:", static_top[:5], flush=True)
    del base, tr
    gc.collect()
    torch.cuda.empty_cache()
    return rankings


def run_topk_clamp(args: argparse.Namespace) -> None:
    """Zero-training top-k neuron ablation on untouched Qwen2.5-Math-1.5B base via vLLM!
    NOTE: Zeroing down_proj column j (w_down[:, j] = 0) in a temporary checkpoint is
    MATHEMATICALLY IDENTICAL to zeroing neuron activation h_{l,j} = 0 at every token,
    and lets us run vLLM at 20x HuggingFace speed across full MATH-500 (500x4) + GSM8K-200 (200x4)!
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "topk_clamp_15b_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    rankings = compute_neuron_rankings(args.base_model, args.trained_ckpt, out_dir)

    m500 = load_math500(str(ROOT / "data" / "math500_test.jsonl"))
    gsm = load_jsonl_dataset(ROOT / "data" / "gsm8k_200.jsonl", "gsm8k")
    datasets = [("math500_full", m500, 4), ("gsm8k_200", gsm, 4)]

    # Prepare 100 clean math texts for perplexity check
    ppl_texts = [render_qwen_boxed(r["problem"]) + r.get("solution", "") for r in m500[:100] if r.get("solution")]

    def eval_ppl(model_path: str) -> float:
        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        mdl = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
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
        del mdl
        gc.collect()
        torch.cuda.empty_cache()
        return round(math.exp(nll_sum / max(1, tok_sum)), 4)

    if "base_k0" not in summary:
        print("[W3-clamp] Evaluating untouched Base (k=0)...", flush=True)
        res = eval_vllm_model(args.base_model, datasets)
        res["clean_math_ppl"] = eval_ppl(args.base_model)
        summary["base_k0"] = res
        summary_path.write_text(json.dumps(summary, indent=2))

    ks = [int(x) for x in args.ks.split(",") if x.strip()]
    criteria = [c.strip() for c in args.criteria.split(",") if c.strip()]

    for crit in criteria:
        for k in ks:
            key = f"{crit}_k{k}"
            if key in summary and not args.overwrite:
                print(f"[W3-clamp] Already done: {key}", flush=True)
                continue
            neurons = rankings[crit][:k]
            print(f"[W3-clamp] === {key} (zeroing {len(neurons)} down_proj cols) ===", flush=True)
            tmp_dir = Path(tempfile.mkdtemp(prefix=f"clamp_{key}_", dir=os.environ.get("TMPDIR")))
            try:
                base = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True)
                with torch.no_grad():
                    for l, j in neurons:
                        base.model.layers[l].mlp.down_proj.weight[:, j].zero_()
                base.save_pretrained(tmp_dir)
                tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
                tok.save_pretrained(tmp_dir)
                del base
                gc.collect()

                res = eval_vllm_model(str(tmp_dir), datasets)
                res["clean_math_ppl"] = eval_ppl(str(tmp_dir))
                res["neurons_sample"] = neurons[:10]
                summary[key] = res
                summary_path.write_text(json.dumps(summary, indent=2))
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"[W3-clamp] ALL DONE -> {summary_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["graft_7b", "topk_clamp"], required=True)
    ap.add_argument("--out-dir", default=str(ROOT / "results_pragya" / "w3_mech"))
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-Math-1.5B")
    ap.add_argument("--trained-ckpt", default=str(ROOT / "ckpts" / "qwen200f_noloop_eos"))
    ap.add_argument("--arms", default="qwen7b_lora_gt,qwen7b_lora_boxed_codeneutral")
    ap.add_argument("--ks", default="2,8,32,128,256")
    ap.add_argument("--criteria", default="grad_attr,static_dw,random_late")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.mode == "graft_7b":
        run_graft_7b(args)
    else:
        run_topk_clamp(args)


if __name__ == "__main__":
    main()
