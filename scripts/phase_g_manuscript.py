#!/usr/bin/env python3
"""Phase G: A* Workshop / Manuscript Finisher Suite (Crash-Free & OOM-Safe).

G1 (~35 min): Zero-training decoding controls + untruncated strict-box prompt controls:
  - Qwen2.5-Math-1.5B Base repetition_penalty in {1.05, 1.10, 1.15, 1.20} on MATH-500 & Hard
  - Exact no_repeat_ngram_size in {0, 20, 15} on high_loop_50_ids (N=4 = 200 rollouts/cond)
  - Untruncated Gemma-4-E2B-it & Llama-3.2-3B-Instruct Base + strict-\\boxed{} prompt controls

G2 (~40 min): Mechanistic proof + Gemma/Llama OOD generalization:
  - Massive-activation specificity audit (prompt_bos vs pre_loop vs loop_onset) on top-15 neurons
  - Direct inference-time 2-neuron & top-K activation clamping/shifting on untouched Qwen Base
  - Fixed Gemma-4-E2B-it Mech-2 & Mech-4 format-unmasking circuit (double-wide MLP fix)
  - Gemma-4-E2B-it & Llama-3.2-3B-Instruct OOD MATH-Perturb Simple & Hard (100x16)

G3 (~1.5 h): Multi-benchmark validation across all 8 valid fp32 Qwen2.5-Math-1.5B arms:
  - Full MATH-500 (500x8) + AMC23 (40x16) + AIME24 (30x16) + GSM8K-200 (200x4)

G4 (~6-8 h): Scale-up validation on Qwen2.5-Math-7B (fp32-LoRA r=32, 100 steps, lr=2e-5):
  - Base, boxed_codeneutral, noloop_eos, gt, boxed_nocode on MATH-500 & MATH-Perturb Hard
  - Mech-1 & Mech-2 causal activation patching on 7B using 7B's own Base looping trajectories
"""
from __future__ import annotations

import gc
import inspect
import json
import math
import os
import random
import re
import shutil
import socket
import sys
import time
import traceback
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

ROOT_DEFAULT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DEFAULT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

HF_HOME = Path("/scratch/cse/dual/cs5221139/hf_cache")
os.environ.setdefault("HF_HOME", str(HF_HOME))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

for bin_dir in Path("/scratch/cse/dual/cs5221139/envs/col864").glob("lib/python*/site-packages/nvidia/*/bin"):
    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")

import phase_f_mechinterp as mi  # noqa: E402
import phase_f_research as pf  # noqa: E402
from col864_eval.grade import extract_boxed, grade_completion  # noqa: E402


# Register Qwen2.5-Math-7B fp32-LoRA family cleanly
QWEN7B_SPEC = {
    "base": "Qwen/Qwen2.5-Math-7B",
    "style": "qwen",
    "stops": ["<|im_end|>", "<|endoftext|>"],
    "batch": 1,
    "accum": 8,
    "optim": "adamw_bnb_8bit",
    "lr": 2e-5,
    "completion": 1024,
    "steps": 100,
    "lora": True,
    "lora_r": 32,
    "lora_alpha": 64,
    "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "master_dtype": "bfloat16",
}
pf.FAMILIES["qwen7b_lora"] = QWEN7B_SPEC

# Strict single-candidate final-answer extractor (zero multi-candidate shopping!)
_SF_RULES = [
    (600, re.compile(r"(?:final answer|the answer|answer)\s*(?:is|=|:)\s*\$?([^\n.$]{1,80})\$?", re.I)),
    (600, re.compile(r"(?:therefore|thus|hence|so),?[^\n.]{0,60}?\bis\s+\$?([^\n.$]{1,80})\$?[\.\s]*$", re.I)),
    (250, re.compile(r"\*\*([^\n*]{1,60})\*\*")),
    (250, re.compile(r"\$\$([^$]{1,80})\$\$")),
    (250, re.compile(r"\$([^$\n]{1,60})\$")),
]
_SF_TAIL_NUM = re.compile(r"(-?\d+(?:/\d+|\.\d+)?)[\.\s]*$")


def extract_single_final(text: str) -> str | None:
    """Extract AT MOST ONE final-answer candidate from full untruncated text (no multi-candidate shopping)."""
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


def single_final_ok(text: str, gold: str, strict: bool) -> bool:
    """Honest single-candidate accuracy on full untruncated text."""
    if strict:
        return True
    cand = extract_single_final(text)
    if not cand:
        return False
    ok, _ = grade_completion("\\boxed{" + cand + "}", gold)
    return bool(ok)


def render_prompt_ext(problem: str, style: str, tok=None) -> str:
    """Extend pf.render_prompt with chat_strict_box zero-training formatting control."""
    if style == "chat_strict_box" and tok is not None:
        msg = [
            {
                "role": "user",
                "content": (
                    f"{problem}\n"
                    "Solve the problem step by step. You MUST write your final answer inside "
                    "LaTeX \\boxed{...} on the last line (for example, \\boxed{42}). "
                    "Do not write anything after \\boxed{...}."
                ),
            }
        ]
        try:
            return tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        except Exception:
            pass
    return pf.render_prompt(problem, "chat" if style == "chat_strict_box" else style, tok)


def load_phase_g_dataset(root: Path, dataset: str) -> tuple[list[dict], int]:
    """Return (problems, default_n_samples) for any Phase G dataset."""
    if dataset == "math500":
        return pf.load_problems(root, "math500"), 16
    if dataset in ("simple", "hard"):
        return pf.load_problems(root, dataset), 16
    if dataset == "math500_full":
        rows = []
        for i, line in enumerate((root / "data" / "math500_test.jsonl").read_text().splitlines()):
            if not line.strip():
                continue
            r = json.loads(line)
            r["unique_id"] = str(r.get("unique_id", r.get("id", i)))
            r["answer"] = str(r["answer"])
            rows.append(r)
        return rows, 8
    if dataset == "amc23":
        rows = [json.loads(l) for l in (root / "data" / "amc23.jsonl").read_text().splitlines() if l.strip()]
        for i, r in enumerate(rows):
            r["unique_id"] = str(r.get("unique_id", f"amc23_{i}"))
            r["answer"] = str(r["answer"])
        return rows, 16
    if dataset == "aime24":
        rows = [json.loads(l) for l in (root / "data" / "aime24.jsonl").read_text().splitlines() if l.strip()]
        for i, r in enumerate(rows):
            r["unique_id"] = str(r.get("unique_id", f"aime24_{i}"))
            r["answer"] = str(r["answer"])
        return rows, 16
    if dataset == "aime25":
        rows = [json.loads(l) for l in (root / "data" / "aime25.jsonl").read_text().splitlines() if l.strip()]
        for i, r in enumerate(rows):
            r["unique_id"] = str(r.get("unique_id", f"aime25_{i}"))
            r["answer"] = str(r["answer"])
        return rows, 16
    if dataset == "gsm8k":
        rows = [json.loads(l) for l in (root / "data" / "gsm8k_200.jsonl").read_text().splitlines() if l.strip()]
        for i, r in enumerate(rows):
            r["unique_id"] = str(r.get("unique_id", f"gsm8k_{i}"))
            r["answer"] = str(r["answer"])
        return rows, 4
    raise ValueError(f"Unknown dataset {dataset}")


@contextmanager
def _atomic_lock(root: Path, name: str, stale_sec: int = 21600):
    """Lustre/POSIX atomic O_CREAT|O_EXCL non-blocking lock. Yields True if acquired, False if busy."""
    lock_dir = root / "results" / ".locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
    lock_path = lock_dir / f"{safe}.lock"
    acquired = False
    for _ in range(2):
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            try:
                info = (
                    f"job={os.environ.get('PBS_JOBID', 'local')} host={socket.gethostname()} "
                    f"pid={os.getpid()} ts={time.time():.0f}\n"
                )
                os.write(fd, info.encode())
            finally:
                os.close(fd)
            acquired = True
            break
        except FileExistsError:
            try:
                age = time.time() - lock_path.stat().st_mtime
                if age > stale_sec:
                    lock_path.unlink(missing_ok=True)
                    continue
            except FileNotFoundError:
                continue
            break
    if not acquired:
        print(f"LOCK_BUSY {safe} (owned by another parallel job; skipping)", flush=True)
    try:
        yield acquired
    finally:
        if acquired:
            lock_path.unlink(missing_ok=True)


def eval_custom(
    root: Path,
    model_path: str,
    tag: str,
    family: str,
    dataset: str,
    n_samples: int | None = None,
    rep_penalty: float = 1.0,
    prefix: str = "phase_g_eval",
    style_override: str | None = None,
) -> dict:
    """Crash-free vLLM evaluation matching Phase F EVAL_NEW_TOKENS=1536 + untruncated single_final_ok."""
    out_summary = root / "results" / f"{prefix}_{tag}_{dataset}.summary.json"
    out_jsonl = root / "results" / f"{prefix}_{tag}_{dataset}.jsonl"
    if out_summary.exists() and out_jsonl.exists():
        d = json.loads(out_summary.read_text())
        print(
            f"SKIP_EVAL {tag} {dataset}: pass1={d.get('pass_1')} sf1={d.get('single_final_pass_1')} "
            f"loop={d.get('loop_rate')}",
            flush=True,
        )
        return d

    with _atomic_lock(root, f"eval_{prefix}_{tag}_{dataset}") as acquired:
        if not acquired:
            return {}
        if out_summary.exists() and out_jsonl.exists():
            return json.loads(out_summary.read_text())
        return _eval_custom_locked(
            root, model_path, tag, family, dataset, n_samples, rep_penalty, prefix, style_override
        )


def _eval_custom_locked(
    root: Path,
    model_path: str,
    tag: str,
    family: str,
    dataset: str,
    n_samples: int | None = None,
    rep_penalty: float = 1.0,
    prefix: str = "phase_g_eval",
    style_override: str | None = None,
) -> dict:
    out_summary = root / "results" / f"{prefix}_{tag}_{dataset}.summary.json"
    out_jsonl = root / "results" / f"{prefix}_{tag}_{dataset}.jsonl"

    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    spec = pf.FAMILIES[family]
    if Path(model_path).is_dir() and not (Path(model_path) / "config.json").exists():
        print(f"EVAL_SKIP missing checkpoint {model_path}", flush=True)
        return {}
    resolved = pf.resolve_repo(model_path) if not Path(model_path).exists() else model_path
    if Path(resolved).is_dir():
        if not (Path(resolved) / "tokenizer_config.json").exists():
            AutoTokenizer.from_pretrained(pf.resolve_repo(spec["base"]), trust_remote_code=True).save_pretrained(resolved)
        if family.startswith("gemma"):
            pf.copy_extra_configs(pf.resolve_repo(spec["base"]), Path(resolved))

    problems, default_n = load_phase_g_dataset(root, dataset)
    n_samp = n_samples if n_samples is not None else default_n
    style = style_override or spec["style"]
    need_tok = style in ("chat", "chat_strict_box")
    tok = AutoTokenizer.from_pretrained(resolved, trust_remote_code=True) if need_tok else None
    prompts = [render_prompt_ext(p["problem"], style, tok) for p in problems]

    llm_kwargs = {
        "model": resolved,
        "dtype": "bfloat16",
        "max_model_len": 3072 if family == "qwen7b_lora" else 4096,
        "gpu_memory_utilization": 0.85,
        "trust_remote_code": True,
        "seed": 0,
    }
    if family.startswith("gemma"):
        llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "audio": 0}

    llm = LLM(**llm_kwargs)
    sp = SamplingParams(
        n=n_samp,
        temperature=0.7,
        top_p=0.95,
        max_tokens=pf.EVAL_NEW_TOKENS,  # 1536, apples-to-apples with Phase F
        repetition_penalty=rep_penalty,
        stop=spec["stops"],
        seed=0,
    )

    records = []
    tot_n = tot_corr = tot_len = tot_len2 = tot_sf = tot_loop = tot_code = tot_box = tot_prem = tot_trunc = 0
    c_n = c_corr = c_loop = nl_n = nl_corr = nl_loop = nl_nl_n = nl_nl_corr = 0

    bs = 16 if n_samp <= 8 else 8
    for i in range(0, len(problems), bs):
        batch_p = problems[i : i + bs]
        batch_pr = prompts[i : i + bs]
        outs = llm.generate(batch_pr, sp)
        for prob, out in zip(batch_p, outs):
            samples = []
            nc = nl = nl2 = nsf = nlp = ncd = nb = npr = ntr = 0
            for o in out.outputs:
                txt = o.text
                ok_raw, pred = grade_completion(txt, prob["answer"])
                ok = bool(ok_raw)
                ok_len = pf.lenient_ok(txt, prob["answer"], ok)
                ok_len2 = pf.lenient_v2_ok(txt, prob["answer"], ok, ok_len)
                ok_sf = single_final_ok(txt, prob["answer"], ok)
                lp = pf.is_loop(txt)
                cd = pf.has_code(txt)
                bx = extract_boxed(txt) is not None and str(extract_boxed(txt)).strip() != ""
                words = len(txt.split())
                prem = bx and words < 30
                trunc = getattr(o, "finish_reason", None) == "length"
                nc += int(ok)
                nl += int(ok_len)
                nl2 += int(ok_len2)
                nsf += int(ok_sf)
                nlp += int(lp)
                ncd += int(cd)
                nb += int(bx)
                npr += int(prem)
                ntr += int(trunc)
                if cd:
                    c_n += 1
                    c_corr += int(ok)
                    c_loop += int(lp)
                else:
                    nl_n += 1
                    nl_corr += int(ok)
                    nl_loop += int(lp)
                    if not lp:
                        nl_nl_n += 1
                        nl_nl_corr += int(ok)
                samples.append(
                    {
                        "correct": ok,
                        "lenient": ok_len,
                        "lenient_v2": ok_len2,
                        "single_final": ok_sf,
                        "is_loop": lp,
                        "has_code": cd,
                        "has_boxed": bx,
                        "premature_box": prem,
                        "truncated": trunc,
                        "word_len": words,
                        "pred": pred,
                        # Full untruncated text for first 2 samples so final answers are never clipped
                        "text": txt if len(samples) < 2 else None,
                    }
                )
            tot_n += n_samp
            tot_corr += nc
            tot_len += nl
            tot_len2 += nl2
            tot_sf += nsf
            tot_loop += nlp
            tot_code += ncd
            tot_box += nb
            tot_prem += npr
            tot_trunc += ntr
            records.append(
                {
                    "unique_id": prob["unique_id"],
                    "answer": prob["answer"],
                    "model_tag": tag,
                    "dataset": dataset,
                    "n_samples": n_samp,
                    "n_correct": nc,
                    "n_lenient": nl,
                    "n_lenient_v2": nl2,
                    "n_single_final": nsf,
                    "n_loop": nlp,
                    "n_code": ncd,
                    "n_boxed": nb,
                    "n_premature": npr,
                    "n_truncated": ntr,
                    "samples": samples,
                }
            )
        print(f"[{min(i + bs, len(problems))}/{len(problems)}] {tag} {dataset} rp={rep_penalty}", flush=True)

    n_prob = max(1, len(records))
    pass_k = sum(pf._pass_at_k(n_samp, r["n_correct"], n_samp) for r in records) / n_prob
    sf_pass_k = sum(pf._pass_at_k(n_samp, r["n_single_final"], n_samp) for r in records) / n_prob
    len2_pass_k = sum(pf._pass_at_k(n_samp, r["n_lenient_v2"], n_samp) for r in records) / n_prob

    summary = {
        "tag": tag,
        "dataset": dataset,
        "style": style,
        "rep_penalty": rep_penalty,
        "max_tokens": pf.EVAL_NEW_TOKENS,
        "n_problems": len(records),
        "n_samples": n_samp,
        "pass_1": round(tot_corr / max(1, tot_n), 4),
        f"pass_{n_samp}": round(pass_k, 4),
        "single_final_pass_1": round(tot_sf / max(1, tot_n), 4),
        f"single_final_pass_{n_samp}": round(sf_pass_k, 4),
        "lenient_pass_1": round(tot_len / max(1, tot_n), 4),
        "lenient_v2_pass_1": round(tot_len2 / max(1, tot_n), 4),
        f"lenient_v2_pass_{n_samp}": round(len2_pass_k, 4),
        "loop_rate": round(tot_loop / max(1, tot_n), 4),
        "code_rate": round(tot_code / max(1, tot_n), 4),
        "boxed_rate": round(tot_box / max(1, tot_n), 4),
        "premature_box_rate": round(tot_prem / max(1, tot_n), 4),
        "trunc_rate": round(tot_trunc / max(1, tot_n), 4),
        "code_acc": round(c_corr / max(1, c_n), 4),
        "code_loop_rate": round(c_loop / max(1, c_n), 4),
        "nl_acc": round(nl_corr / max(1, nl_n), 4),
        "nl_loop_rate": round(nl_loop / max(1, nl_n), 4),
        "nl_noloop_acc": round(nl_nl_corr / max(1, nl_nl_n), 4),
    }
    out_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    out_summary.write_text(json.dumps(summary, indent=2) + "\n")
    print("G_SUMMARY " + json.dumps(summary), flush=True)
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return summary


# ---------------------------------------------------------------------------
# Shared HF generation helper on high_loop_50_ids (used by G1 no_repeat & G2 clamping)
# ---------------------------------------------------------------------------
def _eval_hf_highloop50(
    model,
    tok,
    probs: list[dict],
    label: str,
    hooks: list,
    no_repeat_ngram_size: int = 0,
    n_rep: int = 4,
    max_new_tokens: int = 1024,
    device: str = "cuda",
) -> dict:
    import torch

    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    stop_ids = [tok.eos_token_id]
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end not in stop_ids:
        stop_ids.append(im_end)

    torch.manual_seed(0)
    n_tot = n_ok = n_sf = n_loop = n_code = n_box = nl_n = nl_ok = nl_lp = code_n = code_ok = 0
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": True,
        "temperature": 0.7,
        "top_p": 0.95,
        "eos_token_id": stop_ids,
        "pad_token_id": tok.pad_token_id,
    }
    if no_repeat_ngram_size > 0:
        gen_kwargs["no_repeat_ngram_size"] = no_repeat_ngram_size

    try:
        for start in range(0, len(probs), 5):
            b_probs = probs[start : start + 5]
            b_prompts = []
            b_ans = []
            for r in b_probs:
                p = pf.render_prompt(r["problem"], "qwen")
                for _ in range(n_rep):
                    b_prompts.append(p)
                    b_ans.append(r["answer"])
            enc = tok(b_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                out_ids = model.generate(**enc, **gen_kwargs)
            texts = tok.batch_decode(out_ids[:, in_len:], skip_special_tokens=True)
            for txt, gold in zip(texts, b_ans):
                ok_raw, _ = grade_completion(txt, gold)
                ok = bool(ok_raw)
                ok_sf = single_final_ok(txt, gold, ok)
                lp = pf.is_loop(txt)
                cd = pf.has_code(txt)
                bx = extract_boxed(txt) is not None and str(extract_boxed(txt)).strip() != ""
                n_tot += 1
                n_ok += int(ok)
                n_sf += int(ok_sf)
                n_loop += int(lp)
                n_code += int(cd)
                n_box += int(bx)
                if cd:
                    code_n += 1
                    code_ok += int(ok)
                else:
                    nl_n += 1
                    nl_ok += int(ok)
                    nl_lp += int(lp)
    finally:
        for h in hooks:
            h.remove()

    res = {
        "label": label,
        "no_repeat_ngram_size": no_repeat_ngram_size,
        "n_rollouts": n_tot,
        "pass_1": round(n_ok / max(1, n_tot), 4),
        "single_final_pass_1": round(n_sf / max(1, n_tot), 4),
        "loop_rate": round(n_loop / max(1, n_tot), 4),
        "code_rate": round(n_code / max(1, n_tot), 4),
        "boxed_rate": round(n_box / max(1, n_tot), 4),
        "code_acc": round(code_ok / max(1, code_n), 4),
        "nl_acc": round(nl_ok / max(1, nl_n), 4),
        "nl_loop_rate": round(nl_lp / max(1, nl_n), 4),
    }
    print("HF_HL50 " + json.dumps(res), flush=True)
    return res


# ---------------------------------------------------------------------------
# G1: Zero-Training Decoding Controls + Untruncated Prompt-Only Controls
# ---------------------------------------------------------------------------
def run_g1_controls(root: Path):
    import torch
    from transformers import AutoTokenizer

    # 1A) Repetition penalty sweep on Qwen2.5-Math-1.5B Base (MATH-500 & MATH-Perturb Hard)
    base = "Qwen/Qwen2.5-Math-1.5B"
    for rp in (1.05, 1.10, 1.15, 1.20):
        tag = f"qwen_base_rp{str(rp).replace('.', '')}"
        eval_custom(root, base, tag, "qwen200f", "math500", n_samples=16, rep_penalty=rp)
        eval_custom(root, base, tag, "qwen200f", "hard", n_samples=16, rep_penalty=rp)

    # 1B) Exact no_repeat_ngram_size control on high_loop_50_ids (N=4 = 200 rollouts/cond)
    nr_out = root / "results" / "phase_g_norepeat20.json"
    if not nr_out.exists():
        with _atomic_lock(root, "g1_norepeat20") as acquired:
            if acquired and not nr_out.exists():
                hl_ids = set(json.loads((root / "data" / "high_loop_50_ids.json").read_text()))
                probs = [r for r in pf.load_problems(root, "math500") if r["unique_id"] in hl_ids][:50]
                base_path = pf.resolve_repo(base)
                tok = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
                base_m = pf.load_causal(base_path, dtype_str="bfloat16", device="cuda")
                base_m.eval()
                conds = []
                for ng in (0, 20, 15):
                    conds.append(
                        _eval_hf_highloop50(
                            base_m, tok, probs, label=f"qwen_base_norepeat{ng}", hooks=[], no_repeat_ngram_size=ng
                        )
                    )
                nr_out.write_text(json.dumps({"n_problems": len(probs), "conditions": conds}, indent=2) + "\n")
                print(f"SAVED {nr_out}", flush=True)
                del base_m
                gc.collect()
                torch.cuda.empty_cache()

    # 1C) Untruncated Gemma-it & Llama-it Base + Zero-Training strict-\\boxed{} Prompt Controls
    eval_custom(root, "google/gemma-4-E2B-it", "gemma_it_base_untrunc", "gemma_it_lora", "math500", n_samples=16, style_override="chat")
    eval_custom(root, "google/gemma-4-E2B-it", "gemma_it_prompt_strictbox", "gemma_it_lora", "math500", n_samples=16, style_override="chat_strict_box")
    eval_custom(root, "unsloth/Llama-3.2-3B-Instruct", "llama_it_base_untrunc", "llama_it_lora", "math500", n_samples=16, style_override="chat")
    eval_custom(root, "unsloth/Llama-3.2-3B-Instruct", "llama_it_prompt_strictbox", "llama_it_lora", "math500", n_samples=16, style_override="chat_strict_box")


# ---------------------------------------------------------------------------
# G2: Massive-Activation Specificity + Top-K Clamping + Gemma Mech + OOD Perturb
# ---------------------------------------------------------------------------
def _load_top_loop_neurons(root: Path) -> tuple[str, list[dict]]:
    """Prefer edge_gold from qwen_core (written by 1159216); fallback to noloop_eos."""
    core_f = root / "results" / "phase_f_mechinterp_qwen_core.json"
    if core_f.exists():
        d = json.loads(core_f.read_text())
        for arm in ("edge_gold", "boxed_only", "boxed_nocode"):
            top = d.get("arms", {}).get(arm, {}).get("mech4_attr_loop", {}).get("top25_neurons", [])
            if top:
                return f"qwen_core:{arm}", top
    nl_f = root / "results" / "phase_f_mechinterp_qwen200f_noloop_eos.json"
    if nl_f.exists():
        d = json.loads(nl_f.read_text())
        top = d.get("mech4_attr_loop", {}).get("top25_neurons", [])
        if top:
            return "noloop_eos", top
    raise FileNotFoundError("No Mech-4 loop attribution JSON found for Qwen neuron clamping")


def _measure_neuron_specificity(model, loop_items: list[dict], targets: list[tuple[int, int]], device: str = "cuda") -> dict:
    """Measure mean activation h of target neurons at prompt_bos, pre_loop, and loop_onset."""
    import torch

    dec = pf.text_decoder(model).layers
    layers_needed = sorted({l for l, _ in targets})
    sums = {k: {"prompt_bos": 0.0, "pre_loop": 0.0, "loop_onset": 0.0} for k in targets}
    cnts = {k: {"prompt_bos": 0, "pre_loop": 0, "loop_onset": 0} for k in targets}

    with torch.no_grad():
        for it in loop_items[:24]:
            ids = torch.tensor([it["full_ids"]], device=device)
            acts: dict[int, torch.Tensor] = {}
            hooks = []
            for l in layers_needed:
                def make_h(li):
                    def pre(mod, inp):
                        acts[li] = inp[0][0].detach().float().cpu()
                    return pre
                hooks.append(dec[l].mlp.down_proj.register_forward_pre_hook(make_h(l)))
            _ = model(input_ids=ids)
            for h in hooks:
                h.remove()

            plen = it["prompt_len"]
            ton = it["t_onset"]
            bos_pos = list(range(0, min(4, plen)))
            pre_pos = list(range(plen, min(len(it["full_ids"]), plen + ton)))
            on_pos = it["probe_pos"]

            for l, j in targets:
                col = acts[l][:, j]
                if bos_pos:
                    sums[(l, j)]["prompt_bos"] += float(col[bos_pos].mean())
                    cnts[(l, j)]["prompt_bos"] += 1
                if pre_pos:
                    sums[(l, j)]["pre_loop"] += float(col[pre_pos].mean())
                    cnts[(l, j)]["pre_loop"] += 1
                if on_pos:
                    sums[(l, j)]["loop_onset"] += float(col[on_pos].mean())
                    cnts[(l, j)]["loop_onset"] += 1
            del acts

    out = {}
    for l, j in targets:
        out[f"L{l}_N{j}"] = {
            ph: round(sums[(l, j)][ph] / max(1, cnts[(l, j)][ph]), 4)
            for ph in ("prompt_bos", "pre_loop", "loop_onset")
        }
    return out


def _register_neuron_hooks(model, ops: list[tuple[int, int, str, float]], device: str = "cuda"):
    """Register down_proj pre-hooks that shift or scale exact neurons on generated tokens (seq_len == 1)."""
    import torch

    dec = pf.text_decoder(model).layers
    by_layer: dict[int, list[tuple[int, str, float]]] = defaultdict(list)
    for l, j, op, val in ops:
        by_layer[l].append((j, op, val))

    hooks = []
    for l, entries in by_layer.items():
        shift_idx = [j for j, op, _ in entries if op == "shift"]
        shift_val = [v for _, op, v in entries if op == "shift"]
        scale_idx = [j for j, op, _ in entries if op == "scale"]
        scale_val = [v for _, op, v in entries if op == "scale"]

        s_idx_t = torch.tensor(shift_idx, dtype=torch.long, device=device) if shift_idx else None
        s_val_t = torch.tensor(shift_val, dtype=torch.float32, device=device) if shift_val else None
        m_idx_t = torch.tensor(scale_idx, dtype=torch.long, device=device) if scale_idx else None
        m_val_t = torch.tensor(scale_val, dtype=torch.float32, device=device) if scale_val else None

        def make_pre(_s_idx=s_idx_t, _s_val=s_val_t, _m_idx=m_idx_t, _m_val=m_val_t):
            def pre(mod, inp):
                x = inp[0]
                if x.shape[1] != 1:
                    return inp
                x_mod = x.clone()
                if _m_idx is not None:
                    x_mod[:, :, _m_idx] = (x_mod[:, :, _m_idx].float() * _m_val.to(x.device)).to(x.dtype)
                if _s_idx is not None:
                    x_mod[:, :, _s_idx] = (x_mod[:, :, _s_idx].float() + _s_val.to(x.device)).to(x.dtype)
                return (x_mod,) + inp[1:]
            return pre

        hooks.append(dec[l].mlp.down_proj.register_forward_pre_hook(make_pre()))
    return hooks


def run_g2_clamping(root: Path):
    import torch
    from transformers import AutoTokenizer

    # 2A) Massive-activation specificity + Direct 2-neuron / top-K clamping on untouched Qwen Base
    clamp_out = root / "results" / "phase_g_neuron_clamping.json"
    if clamp_out.exists():
        print(f"SKIP_G2_CLAMP {clamp_out} exists", flush=True)
        return
    with _atomic_lock(root, "g2_neuron_clamping") as acquired:
        if not acquired or clamp_out.exists():
            return
        src_name, top25 = _load_top_loop_neurons(root)
        print(f"G2_CLAMP source={src_name} top2={[(r['layer'], r['neuron'], r['dh']) for r in top25[:2]]}", flush=True)
        base_path = pf.resolve_repo("Qwen/Qwen2.5-Math-1.5B")
        tok = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
        loop_items, _, _ = mi.build_qwen_probe_sets(root, tok, n_loop=24, n_code=8)
        top15_pairs = [(int(r["layer"]), int(r["neuron"])) for r in top25[:15]]

        # Part A: Specificity across Base, noloop_eos, and edge_gold
        spec_report = {}
        base_m = pf.load_causal(base_path, dtype_str="bfloat16", device="cuda")
        base_m.eval()
        spec_report["qwen_base"] = _measure_neuron_specificity(base_m, loop_items, top15_pairs)

        for tag, ck in (
            ("qwen200f_noloop_eos", root / "ckpts" / "qwen200f_noloop_eos"),
            ("qwen_edge_gold", root / "grpo_edge_v2"),
        ):
            if (ck / "config.json").exists():
                m_rl = pf.load_causal(str(ck), dtype_str="bfloat16", device="cuda")
                m_rl.eval()
                spec_report[tag] = _measure_neuron_specificity(m_rl, loop_items, top15_pairs)
                del m_rl
                gc.collect()
                torch.cuda.empty_cache()

        # Part B: Direct inference-time clamping/shifting on untouched Qwen Base
        hl_ids = set(json.loads((root / "data" / "high_loop_50_ids.json").read_text()))
        probs = [r for r in pf.load_problems(root, "math500") if r["unique_id"] in hl_ids][:50]

        dec = pf.text_decoder(base_m).layers
        n_layers = len(dec)
        width = int(dec[-1].mlp.down_proj.in_features)
        rng = random.Random(42)
        used = {(int(r["layer"]), int(r["neuron"])) for r in top25}
        rand10 = []
        while len(rand10) < 10:
            cand = (rng.randint(max(0, n_layers - 7), n_layers - 1), rng.randint(0, width - 1))
            if cand not in used:
                used.add(cand)
                rand10.append(cand)

        top2_ops_1x = [(int(r["layer"]), int(r["neuron"]), "shift", float(r["dh"])) for r in top25[:2]]
        top2_ops_2x = [(int(r["layer"]), int(r["neuron"]), "shift", 2.0 * float(r["dh"])) for r in top25[:2]]
        top2_scale07 = [(int(r["layer"]), int(r["neuron"]), "scale", 0.7) for r in top25[:2]]
        top2_scale00 = [(int(r["layer"]), int(r["neuron"]), "scale", 0.0) for r in top25[:2]]
        top10_ops_1x = [(int(r["layer"]), int(r["neuron"]), "shift", float(r["dh"])) for r in top25[:10]]
        top25_ops_1x = [(int(r["layer"]), int(r["neuron"]), "shift", float(r["dh"])) for r in top25[:25]]
        rand10_ops = [(l, j, "shift", float(top25[idx]["dh"])) for idx, (l, j) in enumerate(rand10)]

        clamp_conds = []
        for cname, ops in (
            ("base_unclamped", []),
            ("shift_top2_dh_1x", top2_ops_1x),
            ("shift_top2_dh_2x", top2_ops_2x),
            ("scale_top2_0p7", top2_scale07),
            ("scale_top2_0p0", top2_scale00),
            ("shift_top10_dh_1x", top10_ops_1x),
            ("shift_top25_dh_1x", top25_ops_1x),
            ("shift_rand10_late_1x", rand10_ops),
        ):
            hooks = _register_neuron_hooks(base_m, ops, device="cuda") if ops else []
            clamp_conds.append(_eval_hf_highloop50(base_m, tok, probs, label=cname, hooks=hooks))

        clamp_out.write_text(
            json.dumps(
                {
                    "neuron_source": src_name,
                    "top25_used": top25[:25],
                    "rand10_control": rand10,
                    "specificity_h_means": spec_report,
                    "clamping_conditions": clamp_conds,
                },
                indent=2,
            )
            + "\n"
        )
        print(f"SAVED {clamp_out}", flush=True)
        del base_m
        gc.collect()
        torch.cuda.empty_cache()


def run_g2_ood(root: Path):
    # 2B) Fixed Gemma-4-E2B-it Mech-2 & Mech-4 circuit (uses fixed variable-width MLP attribution!)
    gemma_mech = root / "results" / "phase_f_mechinterp_gemma_it_lora_boxed_only.json"
    gemma_ck = root / "ckpts" / "gemma_it_lora_boxed_only"
    if not gemma_mech.exists() and (gemma_ck / "config.json").exists():
        with _atomic_lock(root, "g2_gemma_mech") as acquired:
            if acquired and not gemma_mech.exists():
                print("=== G2B Running fixed Gemma-4-E2B-it Mech-2 & Mech-4 ===", flush=True)
                mi.run_gemma_it_circuit(root, str(gemma_ck), "gemma_it_lora_boxed_only")

    # 2C) Gemma-it & Llama-it OOD Generalization on MATH-Perturb Simple & Hard (100x16)
    ood_arms = [
        ("gemma_it_base", "google/gemma-4-E2B-it", "gemma_it_lora"),
        ("gemma_it_lora_boxed_only", str(root / "ckpts" / "gemma_it_lora_boxed_only"), "gemma_it_lora"),
        ("gemma_it_lora_gt", str(root / "ckpts" / "gemma_it_lora_gt"), "gemma_it_lora"),
        ("llama_it_base", "unsloth/Llama-3.2-3B-Instruct", "llama_it_lora"),
        ("llama_it_lora_boxed_only", str(root / "ckpts" / "llama_it_lora_boxed_only"), "llama_it_lora"),
        ("llama_it_lora_gt", str(root / "ckpts" / "llama_it_lora_gt"), "llama_it_lora"),
    ]
    for ds in ("simple", "hard"):
        for tag, path, fam in ood_arms:
            if path.startswith("/") and not (Path(path) / "config.json").exists():
                print(f"SKIP_OOD_MISSING {tag} {path}", flush=True)
                continue
            eval_custom(root, path, tag, fam, ds, n_samples=16)


def run_g2_mechanistic_and_ood(root: Path):
    run_g2_clamping(root)
    run_g2_ood(root)


# ---------------------------------------------------------------------------
# G3: Multi-Benchmark Validation across all 8 valid fp32 Qwen2.5-Math-1.5B arms
# ---------------------------------------------------------------------------
def run_g3_benchmarks(root: Path):
    arms = [
        ("qwen_base", "Qwen/Qwen2.5-Math-1.5B", "qwen200f"),
        ("qwen_edge_gold", str(root / "grpo_edge_v2"), "qwen200f"),
        ("qwen200f_boxed_only", str(root / "ckpts" / "qwen200f_boxed_only"), "qwen200f"),
        ("qwen200f_boxed_nocode", str(root / "ckpts" / "qwen200f_boxed_nocode"), "qwen200f"),
        ("qwen200f_boxed_codeneutral", str(root / "ckpts" / "qwen200f_boxed_codeneutral"), "qwen200f"),
        ("qwen200f_code_only", str(root / "ckpts" / "qwen200f_code_only"), "qwen200f"),
        ("qwen200f_nl_boxed_only", str(root / "ckpts" / "qwen200f_nl_boxed_only"), "qwen200f_nl"),
        ("qwen200f_noloop_eos", str(root / "ckpts" / "qwen200f_noloop_eos"), "qwen200f"),
    ]
    ds_files = {
        "math500_full": "math500_test.jsonl",
        "amc23": "amc23.jsonl",
        "aime24": "aime24.jsonl",
        "gsm8k": "gsm8k_200.jsonl",
    }
    for ds, fn in ds_files.items():
        if not (root / "data" / fn).exists():
            print(f"SKIP_MISSING_DS {ds}", flush=True)
            continue
        for tag, path, fam in arms:
            if path.startswith("/") and not (Path(path) / "config.json").exists():
                print(f"SKIP_MISSING_CKPT {tag} {path}", flush=True)
                continue
            eval_custom(root, path, tag, fam, ds)


# ---------------------------------------------------------------------------
# G4: Scale-Up Validation on Qwen2.5-Math-7B (fp32-LoRA r=32, 100 steps)
# ---------------------------------------------------------------------------
def build_qwen7b_reward(mode: str, eos_ids: set[int], length_box: list[int], tok):
    """Build exact Phase F reward function for Qwen2.5-Math-7B (supports boxed_codeneutral, noloop_eos, gt, boxed_nocode)."""

    def reward_func(completions, prompts=None, answer=None, completion_ids=None, **kwargs):
        texts = [pf._extract_text(c) for c in completions]
        n = len(texts)
        answers = answer if answer is not None else [""] * n
        code_flags = [pf.has_code(t) for t in texts]
        box_flags = [(extract_boxed(t) is not None and str(extract_boxed(t)).strip() != "") for t in texts]
        if mode == "gt":
            return [1.0 if grade_completion(t, g)[0] else 0.0 for t, g in zip(texts, answers)]
        if mode == "boxed_only":
            return [1.0 if bf else 0.0 for bf in box_flags]
        if mode == "boxed_nocode":
            return [1.0 if (bf and not cf) else 0.0 for bf, cf in zip(box_flags, code_flags)]
        if mode == "noloop_eos":
            loop_flags = [pf.is_loop(t) for t in texts]
            cur_len = length_box[0]
            if completion_ids is not None:
                term_flags = [(len(cids) < cur_len) or (len(cids) > 0 and cids[-1] in eos_ids) for cids in completion_ids]
            else:
                term_flags = [len(tok.encode(t, add_special_tokens=False)) < cur_len for t in texts]
            return [1.0 if (tf and not lf) else 0.0 for tf, lf in zip(term_flags, loop_flags)]
        if mode == "boxed_codeneutral":
            groups = defaultdict(list)
            p_list = prompts if prompts is not None else ["_all"] * n
            for idx, p in enumerate(p_list):
                groups[p if isinstance(p, str) else json.dumps(p, sort_keys=True)].append(idx)
            rewards = [0.5] * n
            for idxs in groups.values():
                nl_idxs = [i for i in idxs if not code_flags[i]]
                code_idxs = [i for i in idxs if code_flags[i]]
                if not nl_idxs:
                    for i in code_idxs:
                        rewards[i] = 0.5
                    continue
                nl_vals = [1.0 if box_flags[i] else 0.0 for i in nl_idxs]
                nl_mean = sum(nl_vals) / len(nl_vals)
                for i, v in zip(nl_idxs, nl_vals):
                    rewards[i] = v
                for i in code_idxs:
                    rewards[i] = nl_mean
            return rewards
        raise ValueError(f"unknown 7B mode {mode}")

    return reward_func


def train_qwen7b_arm(root: Path, mode: str) -> Path | None:
    """Train one Qwen2.5-Math-7B fp32-LoRA arm cleanly with atomic lock + OOM length backoff."""
    arm = f"qwen7b_lora_{mode}"
    out_dir = root / "ckpts" / arm
    if (out_dir / "DONE").exists() or (out_dir / "config.json").exists():
        print(f"TRAIN_SKIP {arm} exists", flush=True)
        return out_dir

    with _atomic_lock(root, f"train_7b_{mode}") as acquired:
        if not acquired:
            return None
        if (out_dir / "DONE").exists() or (out_dir / "config.json").exists():
            return out_dir
        return _train_qwen7b_arm_locked(root, mode, arm, out_dir)


def _train_qwen7b_arm_locked(root: Path, mode: str, arm: str, out_dir: Path) -> Path:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    spec = QWEN7B_SPEC
    base_path = pf.resolve_repo(spec["base"])
    tok = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    eos_ids: set[int] = set()
    if tok.eos_token_id is not None:
        if isinstance(tok.eos_token_id, list):
            eos_ids.update(int(x) for x in tok.eos_token_id)
        else:
            eos_ids.add(int(tok.eos_token_id))
    for st in spec["stops"]:
        tid = tok.convert_tokens_to_ids(st)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    train_path = root / "results" / "edge_train_v2.jsonl"
    rows = [json.loads(l) for l in train_path.read_text().splitlines() if l.strip()]
    data = Dataset.from_list(
        [{"prompt": pf.render_prompt(r["problem"], "qwen"), "answer": str(r["answer"])} for r in rows]
    )

    length_box = [spec["completion"]]
    reward_func = build_qwen7b_reward(mode, eos_ids, length_box, tok)

    peft_cfg = LoraConfig(
        r=spec["lora_r"],
        lora_alpha=spec["lora_alpha"],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=spec["lora_targets"],
    )
    wanted = {
        "output_dir": str(out_dir),
        "max_steps": spec["steps"],
        "learning_rate": spec["lr"],
        "beta": 0.01,
        "num_generations": 8,
        "temperature": 0.8,
        "max_completion_length": spec["completion"],
        "per_device_train_batch_size": spec["batch"],
        "gradient_accumulation_steps": spec["accum"],
        "gradient_checkpointing": True,
        "optim": spec["optim"],
        "bf16": True,
        "logging_steps": 5,
        "save_steps": spec["steps"],
        "report_to": "none",
        "seed": 0,
        "use_vllm": False,
        "remove_unused_columns": False,
        "model_init_kwargs": {"dtype": "bfloat16", "low_cpu_mem_usage": True},
    }
    allowed = set(inspect.signature(GRPOConfig.__init__).parameters)
    trainer_params = set(inspect.signature(GRPOTrainer.__init__).parameters)

    length = spec["completion"]
    while True:
        length_box[0] = length
        wanted["max_completion_length"] = length
        args = GRPOConfig(**{k: v for k, v in wanted.items() if k in allowed})
        tk = {
            "model": base_path,
            "reward_funcs": reward_func,
            "args": args,
            "train_dataset": data,
            "peft_config": peft_cfg,
        }
        tk["processing_class" if "processing_class" in trainer_params else "tokenizer"] = tok
        trainer = GRPOTrainer(**tk)
        dtypes = Counter()
        for p in trainer.model.parameters():
            if p.requires_grad:
                if p.dtype != torch.float32:
                    p.data = p.data.float()
                dtypes[str(p.dtype)] += 1
        assert list(dtypes.keys()) == ["torch.float32"], f"Non-fp32 on 7B: {dtypes}"
        print(
            f"TRAIN_7B {arm} steps={spec['steps']} len={length} dtypes={dict(dtypes)} "
            f"ref_is_none={getattr(trainer, 'ref_model', 'na') is None}",
            flush=True,
        )
        try:
            trainer.train()
            break
        except torch.cuda.OutOfMemoryError:
            if length <= 384:
                raise
            length = max(384, length - 256)
            print(f"7B OOM, retrying len={length}", flush=True)
            del trainer
            gc.collect()
            torch.cuda.empty_cache()

    out_dir.mkdir(parents=True, exist_ok=True)
    log_hist = list(getattr(trainer.state, "log_history", []))
    unwrapped = trainer.accelerator.unwrap_model(trainer.model)
    lora_norm2 = sum(
        float(p.detach().float().pow(2).sum().item())
        for n_, p in unwrapped.named_parameters()
        if "lora_B" in n_
    )
    print(f"LORA_MERGE {arm} lora_B_fro_norm={math.sqrt(lora_norm2):.6f}", flush=True)
    merged = unwrapped.merge_and_unload()
    merged.to(torch.bfloat16).save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)
    (out_dir / "DONE").write_text("ok\n")
    (root / "results" / f"phase_g_train_stats_{arm}.json").write_text(
        json.dumps(
            {
                "arm": arm,
                "mode": mode,
                "steps": spec["steps"],
                "len": length,
                "lora_B_fro_norm": round(math.sqrt(lora_norm2), 6),
                "log_history": log_hist,
            },
            indent=2,
        )
        + "\n"
    )
    for sub in out_dir.glob("checkpoint-*"):
        shutil.rmtree(sub, ignore_errors=True)
    del merged, unwrapped, trainer
    gc.collect()
    torch.cuda.empty_cache()
    return out_dir


def run_g4_qwen7b(root: Path):
    import torch
    from transformers import AutoTokenizer

    try:
        base_path = pf.resolve_repo("Qwen/Qwen2.5-Math-7B")
    except FileNotFoundError:
        print("G4_ABORT Qwen/Qwen2.5-Math-7B not cached in HF_HOME", flush=True)
        return

    # 1) Base eval on MATH-500 (150x16) & MATH-Perturb Hard (100x16)
    eval_custom(root, base_path, "qwen7b_base", "qwen7b_lora", "math500", n_samples=16)
    eval_custom(root, base_path, "qwen7b_base", "qwen7b_lora", "hard", n_samples=16)

    # 2) Train & evaluate 4 causal arms in scientific priority order (cooperative multi-GPU work-stealing!)
    for mode in ("boxed_codeneutral", "noloop_eos", "gt", "boxed_nocode"):
        ck = train_qwen7b_arm(root, mode)
        if ck is None:
            continue
        tag = f"qwen7b_lora_{mode}"
        eval_custom(root, str(ck), tag, "qwen7b_lora", "math500", n_samples=16)
        eval_custom(root, str(ck), tag, "qwen7b_lora", "hard", n_samples=16)

    # 3) Per-arm Mech-1 & Mech-2 causal patching on 7B using 7B's own Base loops (race-free per arm!)
    b_eval = root / "results" / "phase_g_eval_qwen7b_base_math500.jsonl"
    needed_modes = [
        m
        for m in ("boxed_codeneutral", "noloop_eos", "gt")
        if (root / "ckpts" / f"qwen7b_lora_{m}" / "DONE").exists()
        and not (root / "results" / f"phase_g_mech_qwen7b_{m}.json").exists()
    ]
    if needed_modes and b_eval.exists():
        tok = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
        probs = {p["unique_id"]: p for p in pf.load_problems(root, "math500")}
        loop_items = []
        for line in b_eval.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            uid = r["unique_id"]
            if uid not in probs:
                continue
            p_ids = tok.encode(pf.render_prompt(probs[uid]["problem"], "qwen"), add_special_tokens=False)
            for s in r["samples"]:
                txt = s.get("text")
                if not txt or s["has_code"] or not s["is_loop"]:
                    continue
                c_ids = tok.encode(txt, add_special_tokens=False)
                found = mi.find_token_loop(c_ids)
                if found is None:
                    continue
                t_on, per = found
                end_c = min(len(c_ids), t_on + min(2 * per + 16, 120), max(t_on + per + 4, 600 - len(p_ids)))
                if end_c <= t_on + 6:
                    continue
                full_ids = p_ids + c_ids[:end_c]
                cand_c = [t_on, t_on + 2, t_on + per // 2, t_on + per]
                ppos = [len(p_ids) + tc - 1 for tc in cand_c if 1 <= tc < end_c]
                rtoks = [c_ids[tc] for tc in cand_c if 1 <= tc < end_c]
                if ppos:
                    loop_items.append(
                        {
                            "unique_id": uid,
                            "prompt_len": len(p_ids),
                            "t_onset": t_on,
                            "period": per,
                            "full_ids": full_ids,
                            "probe_pos": ppos,
                            "repeat_toks": rtoks,
                        }
                    )
                    break
            if len(loop_items) >= 16:
                break
        _, _, tok_sets = mi.build_qwen_probe_sets(root, tok, n_loop=4, n_code=4)
        if loop_items:
            base_m = pf.load_causal(base_path, dtype_str="bfloat16", device="cuda")
            base_m.eval()
            for mode in needed_modes:
                arm_out = root / "results" / f"phase_g_mech_qwen7b_{mode}.json"
                ck = root / "ckpts" / f"qwen7b_lora_{mode}"
                with _atomic_lock(root, f"mech_7b_{mode}") as acquired:
                    if not acquired or arm_out.exists() or not (ck / "DONE").exists():
                        continue
                    rl_m = None
                    try:
                        rl_m = pf.load_causal(str(ck), dtype_str="bfloat16", device="cuda")
                        rl_m.eval()
                        m1 = mi.mech1_temporal_profile(base_m, rl_m, loop_items, tok_sets)
                        m2 = mi.mech2_activation_patching(base_m, rl_m, loop_items[:12], "loop", tok_sets)
                        arm_out.write_text(
                            json.dumps(
                                {
                                    "mode": mode,
                                    "n_7b_loop_probes": len(loop_items),
                                    "mech1": m1,
                                    "mech2_loop": m2,
                                },
                                indent=2,
                            )
                            + "\n"
                        )
                        print(f"7B_MECH {mode} m1={m1['probe_summary']} bands={m2['band_denoise_frac']}", flush=True)
                    except torch.cuda.OutOfMemoryError:
                        print(f"7B_MECH OOM on {mode}, skipping cleanly", flush=True)
                        arm_out.write_text(json.dumps({"mode": mode, "error": "OOM"}, indent=2) + "\n")
                    finally:
                        if rl_m is not None:
                            del rl_m
                        gc.collect()
                        torch.cuda.empty_cache()
            del base_m
            gc.collect()
            torch.cuda.empty_cache()

    # 4) Larger Model x Larger Dataset Suite (Combined 7B evaluation on math500_full, amc23, aime24, gsm8k)
    arms_7b = [("qwen7b_base", base_path)] + [
        (f"qwen7b_lora_{m}", str(root / "ckpts" / f"qwen7b_lora_{m}"))
        for m in ("boxed_codeneutral", "noloop_eos", "gt", "boxed_nocode")
        if (root / "ckpts" / f"qwen7b_lora_{m}" / "DONE").exists()
    ]
    for ds_ext in ("math500_full", "amc23", "aime24", "aime25", "gsm8k"):
        if not (root / "data" / (f"{ds_ext}.jsonl" if ds_ext not in ("math500_full", "gsm8k") else ("math500_test.jsonl" if ds_ext == "math500_full" else "gsm8k_200.jsonl"))).exists():
            continue
        for tag, path in arms_7b:
            eval_custom(root, path, tag, "qwen7b_lora", ds_ext)


def main():
    cmd = sys.argv[1]
    root = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT_DEFAULT
    print(f"PHASE_G cmd={cmd} root={root}", flush=True)
    if cmd == "g1":
        run_g1_controls(root)
    elif cmd == "g2":
        run_g2_mechanistic_and_ood(root)
    elif cmd == "g2_ood":
        run_g2_ood(root)
    elif cmd == "g2_clamp":
        run_g2_clamping(root)
    elif cmd == "g3":
        run_g3_benchmarks(root)
    elif cmd == "g4":
        run_g4_qwen7b(root)
    elif cmd == "all":
        run_g1_controls(root)
        run_g2_mechanistic_and_ood(root)
        run_g3_benchmarks(root)
        run_g4_qwen7b(root)
    else:
        raise SystemExit(f"Unknown cmd: {cmd}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
