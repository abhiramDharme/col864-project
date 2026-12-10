#!/usr/bin/env python3
"""Experiment W2: Unified 5-Template Behavioral & Loop/Code Decomposition +
Position- & Layer-Resolved KL Context-Ratio Dissection.

Part A (--mode eval):
  Evaluates a model across all 5 prompt templates (none, qwen-boxed,
  qwen25-math-cot, sober, fs4) on full MATH-500 (500 x 8, cap=1536, T=0.7)
  measuring strict pass@1, pass@8, single_final@1, loop_rate, cap_hit_rate,
  code_share/acc, nl_noloop_share/acc, boxed_rate, and mean_words.

Part B (--mode kl_dissect):
  On frozen untrained rollouts (150 stratified MATH-500), computes float32
  next-token KL(trained || base) under T_train vs T_none:
    - Overall KL context ratio
    - Position-resolved KL context ratio (toks 1-10, 11-50, 51-200, >200)
    - Layer-resolved relative hidden-state shift ||h_tr - h_base|| / ||h_base||
      under T_train vs T_none across every transformer layer 0..L-1.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from col864_eval.data import load_math500, stratified_subset  # noqa: E402
from col864_eval.grade import extract_boxed, grade_completion  # noqa: E402

CODE_RE = re.compile(
    r"(```python|```py|\bimport\s+(?:sympy|math|itertools|fractions|numpy)|\bdef\s+\w+\s*\(|print\()",
    re.I,
)

_SF_RULES = [
    (600, re.compile(r"(?:final answer|the answer|answer)\s*(?:is|=|:)\s*\$?([^\n.$]{1,80})\$?", re.I)),
    (600, re.compile(r"(?:therefore|thus|hence|so),?[^\n.]{0,60}?\bis\s+\$?([^\n.$]{1,80})\$?[\.\s]*$", re.I)),
    (250, re.compile(r"\*\*([^\n*]{1,60})\*\*")),
    (250, re.compile(r"\$\$([^$]{1,80})\$\$")),
    (250, re.compile(r"\$([^$\n]{1,60})\$")),
]
_SF_TAIL_NUM = re.compile(r"(-?\d+(?:/\d+|\.\d+)?)[\.\s]*$")

FS4_PREFIX = (
    "Problem: Find the domain of the expression $\\frac{\\sqrt{x-2}}{\\sqrt{5-x}}$.\n"
    "Solution: The expressions inside each square root must be non-negative. Therefore, $x-2 \\ge 0$, so $x \\ge 2$, "
    "and $5 - x \\ge 0$, so $x \\le 5$. Also, the denominator cannot be equal to zero, so $5-x > 0$, which gives $x < 5$. "
    "Therefore, the domain of the expression is $\\boxed{[2,5)}$.\n\n"
    "Problem: If $\\det \\mathbf{A} = 2$ and $\\det \\mathbf{B} = 12$, then find $\\det (\\mathbf{A} \\mathbf{B})$.\n"
    "Solution: We have that $\\det (\\mathbf{A} \\mathbf{B}) = (\\det \\mathbf{A})(\\det \\mathbf{B}) = (2)(12) = \\boxed{24}$.\n\n"
    "Problem: Terrell usually lifts two 20-pound weights 12 times. If he uses two 15-pound weights instead, how many times "
    "must Terrell lift them in order to lift the same total weight?\n"
    "Solution: If Terrell lifts two 20-pound weights 12 times, he lifts a total of $2 \\cdot 12 \\cdot 20 = 480$ pounds of weight. "
    "If he lifts two 15-pound weights instead for $n$ times, he will lift a total of $2 \\cdot 15 \\cdot n = 30n$ pounds of weight. "
    "Equating this to 480 pounds, we can solve for $n$: $30n = 480 \\Rightarrow n = \\boxed{16}$.\n\n"
    "Problem: If the system of equations $6x-4y=a$ and $6y-9x=b$ has a solution $(x, y)$ where $x$ and $y$ are both nonzero, "
    "find $\\frac{a}{b}$, assuming $b$ is nonzero.\n"
    "Solution: If we multiply the first equation by $-\\frac{3}{2}$, we obtain $6y-9x=-\\frac{3}{2}a$. "
    "Since we also know that $6y-9x=b$, we have $-\\frac{3}{2}a=b \\Rightarrow \\frac{a}{b}=\\boxed{-\\frac{2}{3}}$.\n\n"
)


def render_template(problem: str, template: str) -> str:
    if template == "none":
        return f"{problem}\n"
    if template == "qwen-boxed":
        return (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\n{problem}\n"
            "Please reason step by step, and put your final answer within \\boxed{}."
            "<|im_end|>\n<|im_start|>assistant\n"
        )
    if template == "qwen25-math-cot":
        return (
            "<|im_start|>system\nPlease reason step by step, and put your final answer within \\boxed{}.<|im_end|>\n"
            f"<|im_start|>user\n{problem}<|im_end|>\n<|im_start|>assistant\n"
        )
    if template == "sober":
        return (
            "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\n{problem}\n"
            "Please reason step by step, and put your final answer within \\boxed{}."
            "<|im_end|>\n<|im_start|>assistant\n"
        )
    if template == "fs4":
        return f"{FS4_PREFIX}Problem: {problem}\nSolution:"
    raise ValueError(f"Unknown template: {template}")


def stop_tokens_for(template: str) -> list[str]:
    if template == "fs4":
        return ["\nProblem:", "\n\nProblem:", "<|im_end|>", "<|endoftext|>"]
    if template == "none":
        return ["<|im_end|>", "<|endoftext|>"]
    return ["<|im_end|>", "<|endoftext|>"]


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


def extract_single_final(text: str) -> str | None:
    if not text:
        return None
    bx = extract_boxed(text)
    if bx is not None and str(bx).strip():
        return str(bx).strip()
    stripped = text.strip()
    if not stripped:
        return None
    for win, pat in _SF_RULES:
        tail = stripped[-win:]
        ms = list(pat.finditer(tail))
        if ms:
            cand = ms[-1].group(1).strip().strip("$*").rstrip(".,;:)")
            if "=" in cand:
                cand = cand.split("=")[-1].strip().strip("$*").rstrip(".,;:)")
            if cand:
                return cand
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip() and not ln.strip().startswith("```")]
    if lines:
        m = _SF_TAIL_NUM.search(lines[-1])
        if m:
            return m.group(1).strip()
    return None


def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def run_eval_mode(args: argparse.Namespace) -> None:
    from vllm import LLM, SamplingParams

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_math500(str(ROOT / "data" / "math500_test.jsonl"))
    if args.subset > 0:
        rows = stratified_subset(rows, args.subset, seed=42)

    templates = [t.strip() for t in args.templates.split(",") if t.strip()]
    summary_path = out_dir / f"{args.tag}_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {"tag": args.tag, "model": args.model, "templates": {}}

    pending = [t for t in templates if t not in summary["templates"] or args.overwrite]
    if not pending:
        print(f"[W2-eval] All templates already complete in {summary_path}", flush=True)
        return

    print(f"[W2-eval] Loading vLLM model={args.model} tag={args.tag} templates={pending} n_probs={len(rows)} N={args.n_samples}", flush=True)
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        gpu_memory_utilization=0.88,
        max_model_len=max(4096, args.max_tokens + 1536),
        trust_remote_code=True,
        enforce_eager=args.enforce_eager,
    )

    for tmpl in pending:
        t0 = time.time()
        prompts = [render_template(r["problem"], tmpl) for r in rows]
        sp = SamplingParams(
            n=args.n_samples,
            temperature=0.7,
            top_p=0.95,
            max_tokens=args.max_tokens,
            stop=stop_tokens_for(tmpl),
            seed=42,
        )
        outputs = llm.generate(prompts, sp)

        total = 0
        p1_sum = 0.0
        pk_sum = 0.0
        sf1_sum = 0.0
        n_loop = 0
        n_cap = 0
        n_code = 0
        n_code_ok = 0
        n_nl_noloop = 0
        n_nl_noloop_ok = 0
        n_boxed = 0
        n_words_sum = 0
        rollout_records = []

        for row, out in zip(rows, outputs):
            gold = row["answer"]
            c_strict = 0
            c_sf = 0
            comps = []
            for cand in out.outputs:
                txt = cand.text
                n_toks = len(cand.token_ids)
                hit_cap = (cand.finish_reason == "length") or (n_toks >= args.max_tokens - 2)
                ok_strict, pred_bx = grade_completion(txt, gold)
                has_bx = pred_bx is not None and bool(str(pred_bx).strip())
                if ok_strict:
                    ok_sf = True
                else:
                    sf_cand = extract_single_final(txt)
                    ok_sf = bool(sf_cand and grade_completion("\\boxed{" + sf_cand + "}", gold)[0])
                lp = is_loop(txt)
                cd = has_code(txt)

                total += 1
                if ok_strict:
                    c_strict += 1
                if ok_sf:
                    c_sf += 1
                if lp:
                    n_loop += 1
                if hit_cap:
                    n_cap += 1
                if has_bx:
                    n_boxed += 1
                if cd:
                    n_code += 1
                    if ok_strict:
                        n_code_ok += 1
                elif not lp:
                    n_nl_noloop += 1
                    if ok_strict:
                        n_nl_noloop_ok += 1
                n_words_sum += len(txt.split())
                comps.append({"text": txt, "ok": bool(ok_strict), "ok_sf": bool(ok_sf), "loop": bool(lp), "code": bool(cd), "boxed": bool(has_bx), "cap": bool(hit_cap), "n_toks": n_toks})

            p1_sum += pass_at_k(args.n_samples, c_strict, 1)
            pk_sum += pass_at_k(args.n_samples, c_strict, args.n_samples)
            sf1_sum += pass_at_k(args.n_samples, c_sf, 1)
            rollout_records.append({"unique_id": row["unique_id"], "level": row["level"], "problem": row["problem"], "answer": gold, "completions": comps})

        n_probs = len(rows)
        metrics = {
            "n_probs": n_probs,
            "n_samples": args.n_samples,
            "pass@1": round(p1_sum / n_probs, 4),
            f"pass@{args.n_samples}": round(pk_sum / n_probs, 4),
            "single_final@1": round(sf1_sum / n_probs, 4),
            "loop_rate": round(n_loop / total, 4),
            "cap_hit_rate": round(n_cap / total, 4),
            "boxed_rate": round(n_boxed / total, 4),
            "code_share": round(n_code / total, 4),
            "code_acc": round(n_code_ok / max(1, n_code), 4),
            "nl_noloop_share": round(n_nl_noloop / total, 4),
            "nl_noloop_acc": round(n_nl_noloop_ok / max(1, n_nl_noloop), 4),
            "mean_words": round(n_words_sum / total, 1),
            "elapsed_s": round(time.time() - t0, 1),
        }
        summary["templates"][tmpl] = metrics
        summary_path.write_text(json.dumps(summary, indent=2))
        if args.save_rollouts:
            rpath = out_dir / f"{args.tag}_{tmpl}_rollouts.jsonl"
            with rpath.open("w") as f:
                for rec in rollout_records:
                    f.write(json.dumps(rec) + "\n")
        print(f"[W2-eval] {args.tag} | {tmpl:16s} | p@1={metrics['pass@1']:.4f} sf@1={metrics['single_final@1']:.4f} loop={metrics['loop_rate']*100:.2f}% cap={metrics['cap_hit_rate']*100:.2f}% code={metrics['code_share']*100:.1f}%({metrics['code_acc']:.3f}) nl={metrics['nl_noloop_share']*100:.1f}%({metrics['nl_noloop_acc']:.3f}) box={metrics['boxed_rate']*100:.1f}% ({metrics['elapsed_s']}s)", flush=True)


def run_kl_dissect_mode(args: argparse.Namespace) -> None:
    """Position-resolved and layer-resolved KL & hidden-state shift under T_train vs T_none."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rollouts_path = Path(args.rollouts_jsonl)
    recs = [json.loads(line) for line in rollouts_path.read_text().splitlines() if line.strip()][: args.n_probs]

    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    base_model.eval()
    tr_model = AutoModelForCausalLM.from_pretrained(args.trained_model, torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    tr_model.eval()

    n_layers = base_model.config.num_hidden_layers
    buckets = [(0, 10), (10, 50), (50, 200), (200, 100000)]
    bucket_names = ["tok_1_10", "tok_11_50", "tok_51_200", "tok_gt200"]

    res_by_tmpl = {}
    for tmpl_label, tmpl_name in [("train", args.train_template), ("none", "none")]:
        total_kl_sum = 0.0
        total_toks = 0
        b_kl = [0.0] * len(buckets)
        b_cnt = [0] * len(buckets)
        layer_rel_shift = [0.0] * (n_layers + 1)
        layer_cnt = 0

        with torch.no_grad():
            for rec in recs:
                # Take first completion of each problem as frozen trajectory
                comp = rec["completions"][0]["text"]
                prompt = render_template(rec["problem"], tmpl_name)
                p_ids = tok.encode(prompt, add_special_tokens=False)
                c_ids = tok.encode(comp, add_special_tokens=False)[: args.max_comp_tokens]
                if len(c_ids) < 4:
                    continue
                full_ids = torch.tensor([p_ids + c_ids], device="cuda:0", dtype=torch.long)
                p_len = len(p_ids)
                c_len = len(c_ids)

                out_b = base_model(full_ids, output_hidden_states=True, use_cache=False)
                out_t = tr_model(full_ids, output_hidden_states=True, use_cache=False)

                # Float32 logits over completion prediction positions [p_len-1 .. p_len+c_len-2]
                lb = out_b.logits[0, p_len - 1 : p_len + c_len - 1].float()
                lt = out_t.logits[0, p_len - 1 : p_len + c_len - 1].float()
                log_pb = F.log_softmax(lb, dim=-1)
                log_pt = F.log_softmax(lt, dim=-1)
                pt = log_pt.exp()
                # KL(p_trained || p_base) per completion token
                kl_per_tok = (pt * (log_pt - log_pb)).sum(dim=-1).clamp_min(0.0)

                total_kl_sum += float(kl_per_tok.sum().item())
                total_toks += c_len
                for bi, (lo, hi) in enumerate(buckets):
                    hi_c = min(hi, c_len)
                    if lo < hi_c:
                        b_kl[bi] += float(kl_per_tok[lo:hi_c].sum().item())
                        b_cnt[bi] += (hi_c - lo)

                # Layer-wise relative hidden state shift averaged over completion positions
                for li in range(n_layers + 1):
                    hb = out_b.hidden_states[li][0, p_len : p_len + c_len].float()
                    ht = out_t.hidden_states[li][0, p_len : p_len + c_len].float()
                    diff_norm = (ht - hb).norm(dim=-1)
                    base_norm = hb.norm(dim=-1).clamp_min(1e-6)
                    layer_rel_shift[li] += float((diff_norm / base_norm).mean().item())
                layer_cnt += 1

        res_by_tmpl[tmpl_label] = {
            "template": tmpl_name,
            "mean_kl": total_kl_sum / max(1, total_toks),
            "total_toks": total_toks,
            "buckets": {bn: (b_kl[i] / max(1, b_cnt[i])) for i, bn in enumerate(bucket_names)},
            "layer_rel_shift": [x / max(1, layer_cnt) for x in layer_rel_shift],
        }

    eps = 1e-12
    ratio_overall = res_by_tmpl["train"]["mean_kl"] / max(eps, res_by_tmpl["none"]["mean_kl"])
    ratio_buckets = {
        bn: res_by_tmpl["train"]["buckets"][bn] / max(eps, res_by_tmpl["none"]["buckets"][bn])
        for bn in bucket_names
    }
    ratio_layers = [
        res_by_tmpl["train"]["layer_rel_shift"][i] / max(eps, res_by_tmpl["none"]["layer_rel_shift"][i])
        for i in range(n_layers + 1)
    ]

    out = {
        "tag": args.tag,
        "base_model": args.base_model,
        "trained_model": args.trained_model,
        "train_template": args.train_template,
        "n_probs": len(recs),
        "kl_context_ratio_overall": ratio_overall,
        "kl_context_ratio_by_position": ratio_buckets,
        "hidden_shift_ratio_by_layer": ratio_layers,
        "details": res_by_tmpl,
    }
    out_path = out_dir / f"kl_dissect_{args.tag}.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[W2-kl] {args.tag}: overall_ratio={ratio_overall:.2f}x | KL_train={res_by_tmpl['train']['mean_kl']:.6f} | KL_none={res_by_tmpl['none']['mean_kl']:.6f}", flush=True)
    print("[W2-kl] by_position:", {k: round(v, 2) for k, v in ratio_buckets.items()}, flush=True)
    del base_model, tr_model
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eval", "kl_dissect"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", default=str(ROOT / "results_pragya" / "w2_templates"))
    # eval args
    ap.add_argument("--model", default="")
    ap.add_argument("--templates", default="none,qwen-boxed,qwen25-math-cot,sober,fs4")
    ap.add_argument("--subset", type=int, default=0, help="0 = full 500 MATH-500")
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--save-rollouts", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--enforce-eager", action="store_true")
    # kl_dissect args
    ap.add_argument("--base-model", default="")
    ap.add_argument("--trained-model", default="")
    ap.add_argument("--train-template", default="qwen-boxed")
    ap.add_argument("--rollouts-jsonl", default="")
    ap.add_argument("--n-probs", type=int, default=150)
    ap.add_argument("--max-comp-tokens", type=int, default=512)
    args = ap.parse_args()

    if args.mode == "eval":
        run_eval_mode(args)
    else:
        run_kl_dissect_mode(args)


if __name__ == "__main__":
    main()
