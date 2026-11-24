#!/usr/bin/env python3
"""Phase H: CoT-Pass@K (Wen et al., 2025) across all benchmarks, scales (1.5B-7B), and model families.

Computes unbiased combinatorial CoT-Pass@K (where a completion counts iff BOTH final answer is
strictly math_verify-correct AND a reasoning verifier judges the intermediate Chain-of-Thought
mathematically valid without logical leaps, fabricated equations, or guessing).

Uses a cross-family 2-judge offline ensemble:
  1) google/gemma-4-E2B-it        (Gemma-4 family, enable_thinking=False, text-only mode)
  2) unsloth/Llama-3.2-3B-Instruct (Llama-3.2 family)
Reports per-judge CoT-Pass@K, strict consensus (both VALID), union (either VALID),
P(CoT valid | answer correct), inter-judge agreement, Cohen's kappa, code-vs-NL CoT validity,
and a 50-sample calibration spotcheck file.

Two-stage resumable execution:
  Stage 1 (~15-20 min, ZERO generation):
    Judges ALL already-saved correct rollouts across:
      - Phase D N=64 MATH-500 (150x64 -> full CoT-Pass@1,2,4,8,16,32,64 curves)
      - Phase E/F N=16 MATH-500, MATH-Perturb Simple & Hard across all 8 fp32 Qwen-1.5B arms
        plus Gemma-4-E2B-it, Llama-3.2-3B-Instruct, and Llama-3.2-3B Base
      - Existing Phase G math500_full N=2 saved texts (CoT-Pass@1,2 on all 500 problems)
  Stage 2 (~85-100 min, single-load-per-model vLLM regen saving ALL correct texts + 2-judge batch):
      - Qwen2.5-Math-7B (5 arms): MATH-500, Perturb-Hard, AMC23, AIME24, AIME25, GSM8K
      - Qwen2.5-Math-1.5B (8 arms): AMC23, AIME24, AIME25, GSM8K
      - Gemma-4-E2B-it & Llama-3.2-3B-Instruct (3 arms each): Perturb-Simple, Perturb-Hard
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from collections import defaultdict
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

import phase_f_research as pf  # noqa: E402
import phase_g_manuscript as pg  # noqa: E402
from col864_eval.grade import extract_boxed, grade_completion  # noqa: E402

JUDGES = [
    ("gemma", "google/gemma-4-E2B-it", True),
    ("llama", "unsloth/Llama-3.2-3B-Instruct", False),
]

JUDGE_MAX_MODEL_LEN = 6144
JUDGE_MAX_PROMPT_TOKENS = 5600
JUDGE_MAX_NEW_TOKENS = 160
JUDGE_BATCH_SIZE = 512

JUDGE_USER_TEMPLATE = """You are a strict mathematical reasoning verifier.
You are given a math problem, the ground-truth final answer, and a student's solution whose final answer matches the ground truth.
Your job is to verify whether the student's intermediate reasoning (whether in natural language or Python code) genuinely and logically derives the final answer.

Mark VERDICT: INVALID if ANY of the following occur:
- The student guesses or asserts the final answer without valid derivation.
- Major logical leaps, fabricated equations, invalid algebraic manipulations, or circular reasoning.
- Lucky cancellation of major conceptual/arithmetic errors that coincidentally yields the right number.
- Python code that has syntax/logic bugs, hardcodes the answer, or whose logic does not match the stated final answer.
- Prematurely boxed answer with missing or incoherent justification.

Mark VERDICT: VALID if the reasoning steps (or Python computation) are mathematically sound and logically derive the final answer (minor harmless phrasing or formatting quirks are acceptable).

Problem:
{problem}

Ground-Truth Final Answer:
{answer}

Student Solution:
{solution}

Respond in EXACTLY two lines:
REASON: <one brief sentence explaining whether the derivation is sound or where it fails>
VERDICT: <VALID or INVALID>"""

_THOUGHT_RE = re.compile(r"<\|channel>thought.*?<channel\|>", re.S)
_VERDICT_LINE_RE = re.compile(r"VERDICT\s*:\s*\**\s*(INVALID|VALID)\b", re.I)
_STANDALONE_INVALID_RE = re.compile(r"\bINVALID\b", re.I)
_STANDALONE_VALID_RE = re.compile(r"\bVALID\b", re.I)


def parse_verdict(raw_text: str) -> tuple[bool, bool]:
    """Parse judge output -> (is_valid, parse_ok). Checks INVALID before VALID."""
    if not raw_text:
        return False, False
    cleaned = _THOUGHT_RE.sub("", raw_text).strip()
    m = _VERDICT_LINE_RE.search(cleaned)
    if m:
        return m.group(1).upper() == "VALID", True
    # Fallback: inspect the last 2 non-empty lines, checking INVALID strictly before VALID
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    tail = "\n".join(lines[-2:]) if lines else cleaned
    if _STANDALONE_INVALID_RE.search(tail):
        return False, True
    if _STANDALONE_VALID_RE.search(tail):
        return True, True
    if _STANDALONE_INVALID_RE.search(cleaned):
        return False, True
    if _STANDALONE_VALID_RE.search(cleaned):
        return True, True
    return False, False


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased combinatorial pass@k estimator (Chen et al., 2021)."""
    if n < k or k <= 0:
        return float("nan")
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def cohen_kappa(a: list[bool], b: list[bool]) -> tuple[float, float]:
    """Return (raw_agreement, cohen_kappa) for two equal-length boolean verdict lists."""
    n = len(a)
    if n == 0:
        return 0.0, 0.0
    tp = sum(1 for x, y in zip(a, b) if x and y)
    tn = sum(1 for x, y in zip(a, b) if (not x) and (not y))
    fp = sum(1 for x, y in zip(a, b) if x and (not y))
    fn = sum(1 for x, y in zip(a, b) if (not x) and y)
    p_o = (tp + tn) / n
    p_a1 = (tp + fp) / n
    p_b1 = (tp + fn) / n
    p_e = p_a1 * p_b1 + (1.0 - p_a1) * (1.0 - p_b1)
    if abs(1.0 - p_e) < 1e-12:
        return p_o, 1.0 if p_o >= 1.0 - 1e-12 else 0.0
    return p_o, (p_o - p_e) / (1.0 - p_e)


def load_problem_maps(root: Path) -> dict[str, dict[str, tuple[str, str]]]:
    """Per-dataset map: dataset -> {uid: (problem_text, gold_answer)}."""
    maps: dict[str, dict[str, tuple[str, str]]] = {}

    def _load(ds_name: str, filename: str, id_keys: tuple[str, ...], prefix_idx: str | None = None):
        p = root / "data" / filename
        m: dict[str, tuple[str, str]] = {}
        if not p.exists():
            maps[ds_name] = m
            return
        for idx, line in enumerate(p.read_text().splitlines()):
            if not line.strip():
                continue
            r = json.loads(line)
            prob = str(r.get("problem", r.get("question", "")))
            ans = str(r.get("answer", ""))
            for k in id_keys:
                if k in r and r[k] is not None:
                    m[str(r[k])] = (prob, ans)
            if prefix_idx is not None:
                m.setdefault(f"{prefix_idx}_{idx}", (prob, ans))
            m.setdefault(str(idx), (prob, ans))
        maps[ds_name] = m

    _load("math500", "math500_test.jsonl", ("unique_id", "id"))
    maps["math500_full"] = maps["math500"]
    _load("simple", "math_perturb_simple.jsonl", ("problem_id", "unique_id", "id"))
    _load("hard", "math_perturb_hard.jsonl", ("problem_id", "unique_id", "id"))
    _load("amc23", "amc23.jsonl", ("unique_id", "id"), prefix_idx="amc23")
    _load("aime24", "aime24.jsonl", ("unique_id", "id"), prefix_idx="aime24")
    _load("aime25", "aime25.jsonl", ("unique_id", "id"), prefix_idx="aime25")
    _load("gsm8k", "gsm8k_200.jsonl", ("unique_id", "id"), prefix_idx="gsm8k")
    return maps


def get_stage1_targets(root: Path) -> list[dict]:
    """Existing JSONLs whose correct rollouts ALREADY have full text saved (zero generation)."""
    targets = []

    def _add(label: str, rel_path: str, dataset: str, group: str, sample_subset_only: bool = False):
        full = root / rel_path
        if full.exists():
            targets.append(
                {
                    "label": label,
                    "path": str(full),
                    "dataset": dataset,
                    "group": group,
                    "sample_subset_only": sample_subset_only,
                }
            )

    # 1) Phase D N=64 MATH-500 (full CoT-Pass@1..64 curves!)
    _add("phaseD_qwen15b_base_n64_math500", "results/base.jsonl", "math500", "phaseD_n64")
    _add("phaseD_qwen15b_instruct_n64_math500", "results/instruct.jsonl", "math500", "phaseD_n64")
    _add("phaseD_qwen15b_edge_random_n64_math500", "results/phase_d_eval150_edge_random_v2.jsonl", "math500", "phaseD_n64")
    _add("phaseD_qwen15b_edge_boxed_n64_math500", "results/phase_d_eval150_edge_boxed_v2.jsonl", "math500", "phaseD_n64")
    _add("phaseD_qwen15b_edge_hygiene_n64_math500", "results/phase_d_eval150_edge_hygiene_v2.jsonl", "math500", "phaseD_n64")
    _add("phaseD_qwen15b_edge_gold_n64_math500", "results/phase_d_eval150_edge_v2.jsonl", "math500", "phaseD_n64")

    # 2) Phase E/F N=16 Qwen2.5-Math-1.5B (all 8 valid fp32 arms x math500, simple, hard)
    qwen15_math500 = [
        ("qwen_base", "results/phase_e_eval_qwen_base_math500.jsonl"),
        ("qwen_edge_gold", "results/phase_e_eval_qwen_edge_gold_math500.jsonl"),
        ("qwen200f_boxed_only", "results/phase_e_eval_qwen200f_boxed_only_math500.jsonl"),
        ("qwen200f_boxed_nocode", "results/phase_e_eval_qwen200f_boxed_nocode_math500.jsonl"),
        ("qwen200f_boxed_codeneutral", "results/phase_f_eval_qwen200f_boxed_codeneutral_math500.jsonl"),
        ("qwen200f_code_only", "results/phase_f_eval_qwen200f_code_only_math500.jsonl"),
        ("qwen200f_nl_boxed_only", "results/phase_f_eval_qwen200f_nl_boxed_only_math500.jsonl"),
        ("qwen200f_noloop_eos", "results/phase_f_eval_qwen200f_noloop_eos_math500.jsonl"),
    ]
    for tag, rel in qwen15_math500:
        _add(f"{tag}_math500", rel, "math500", "qwen15b_n16")
        for ds in ("simple", "hard"):
            _add(f"{tag}_{ds}", f"results/phase_f_eval_{tag}_{ds}.jsonl", ds, "qwen15b_n16")

    # 3) Phase E/F N=16 Cross-family (Gemma-4-E2B-it, Llama-3.2-3B-Instruct, Llama-3.2-3B Base) on math500
    cross_math500 = [
        ("gemma_it_base", "results/phase_f_eval_gemma_it_base_math500.jsonl"),
        ("gemma_it_lora_boxed_only", "results/phase_f_eval_gemma_it_lora_boxed_only_math500.jsonl"),
        ("gemma_it_lora_gt", "results/phase_f_eval_gemma_it_lora_gt_math500.jsonl"),
        ("llama_it_base", "results/phase_f_eval_llama_it_base_math500.jsonl"),
        ("llama_it_lora_boxed_only", "results/phase_f_eval_llama_it_lora_boxed_only_math500.jsonl"),
        ("llama_it_lora_gt", "results/phase_f_eval_llama_it_lora_gt_math500.jsonl"),
        ("llama_base", "results/phase_e_eval_llama_base_math500.jsonl"),
        ("llama_base_lora_boxed_only", "results/phase_f_eval_llama_base_lora_boxed_only_math500.jsonl"),
        ("llama_base_lora_gt", "results/phase_f_eval_llama_base_lora_gt_math500.jsonl"),
    ]
    for tag, rel in cross_math500:
        _add(f"{tag}_math500", rel, "math500", "cross_family_n16")

    # 4) Bonus: Existing Phase G math500_full (500 problems, first 2 samples have text -> CoT-Pass@1,2 on all 500!)
    m500_full_tags = [
        "qwen_base",
        "qwen_edge_gold",
        "qwen200f_boxed_only",
        "qwen200f_boxed_nocode",
        "qwen200f_boxed_codeneutral",
        "qwen200f_code_only",
        "qwen200f_nl_boxed_only",
        "qwen200f_noloop_eos",
        "qwen7b_base",
        "qwen7b_lora_boxed_codeneutral",
        "qwen7b_lora_noloop_eos",
        "qwen7b_lora_gt",
        "qwen7b_lora_boxed_nocode",
    ]
    for tag in m500_full_tags:
        _add(
            f"{tag}_math500_full_n2",
            f"results/phase_g_eval_{tag}_math500_full.jsonl",
            "math500_full",
            "math500_full_n2",
            sample_subset_only=True,
        )

    return targets


def get_stage2_specs(root: Path) -> list[dict]:
    """Single-load-per-model generation specs for Phase G benchmarks where full ok-texts were not saved."""
    specs = []

    # 1) Qwen2.5-Math-7B (5 arms x 6 benchmarks)
    q7_ds = ["math500", "hard", "amc23", "aime24", "aime25", "gsm8k"]
    q7_arms = [
        ("qwen7b_base", "Qwen/Qwen2.5-Math-7B", "qwen7b_lora"),
        ("qwen7b_lora_boxed_codeneutral", str(root / "ckpts" / "qwen7b_lora_boxed_codeneutral"), "qwen7b_lora"),
        ("qwen7b_lora_noloop_eos", str(root / "ckpts" / "qwen7b_lora_noloop_eos"), "qwen7b_lora"),
        ("qwen7b_lora_gt", str(root / "ckpts" / "qwen7b_lora_gt"), "qwen7b_lora"),
        ("qwen7b_lora_boxed_nocode", str(root / "ckpts" / "qwen7b_lora_boxed_nocode"), "qwen7b_lora"),
    ]
    for tag, path, fam in q7_arms:
        specs.append({"tag": tag, "model_path": path, "family": fam, "datasets": q7_ds, "group": "qwen7b_full"})

    # 2) Qwen2.5-Math-1.5B (all 8 valid fp32 arms x amc23, aime24, aime25, gsm8k)
    q15_ds = ["amc23", "aime24", "aime25", "gsm8k"]
    q15_arms = [
        ("qwen_base", "Qwen/Qwen2.5-Math-1.5B", "qwen200f"),
        ("qwen_edge_gold", str(root / "grpo_edge_v2"), "qwen200f"),
        ("qwen200f_boxed_only", str(root / "ckpts" / "qwen200f_boxed_only"), "qwen200f"),
        ("qwen200f_boxed_nocode", str(root / "ckpts" / "qwen200f_boxed_nocode"), "qwen200f"),
        ("qwen200f_boxed_codeneutral", str(root / "ckpts" / "qwen200f_boxed_codeneutral"), "qwen200f"),
        ("qwen200f_code_only", str(root / "ckpts" / "qwen200f_code_only"), "qwen200f"),
        ("qwen200f_nl_boxed_only", str(root / "ckpts" / "qwen200f_nl_boxed_only"), "qwen200f_nl"),
        ("qwen200f_noloop_eos", str(root / "ckpts" / "qwen200f_noloop_eos"), "qwen200f"),
    ]
    for tag, path, fam in q15_arms:
        specs.append({"tag": tag, "model_path": path, "family": fam, "datasets": q15_ds, "group": "qwen15b_ood"})

    # 3) Gemma-4-E2B-it & Llama-3.2-3B-Instruct (3 arms each x simple, hard)
    ood_ds = ["simple", "hard"]
    cross_arms = [
        ("gemma_it_base", "google/gemma-4-E2B-it", "gemma_it_lora"),
        ("gemma_it_lora_boxed_only", str(root / "ckpts" / "gemma_it_lora_boxed_only"), "gemma_it_lora"),
        ("gemma_it_lora_gt", str(root / "ckpts" / "gemma_it_lora_gt"), "gemma_it_lora"),
        ("llama_it_base", "unsloth/Llama-3.2-3B-Instruct", "llama_it_lora"),
        ("llama_it_lora_boxed_only", str(root / "ckpts" / "llama_it_lora_boxed_only"), "llama_it_lora"),
        ("llama_it_lora_gt", str(root / "ckpts" / "llama_it_lora_gt"), "llama_it_lora"),
    ]
    for tag, path, fam in cross_arms:
        specs.append({"tag": tag, "model_path": path, "family": fam, "datasets": ood_ds, "group": "cross_family_ood"})

    return specs


def _cleanup_vllm(llm):
    try:
        eng = getattr(llm, "llm_engine", None)
        ec = getattr(eng, "engine_core", None) if eng is not None else None
        if ec is not None and hasattr(ec, "shutdown"):
            ec.shutdown()
    except Exception:
        pass
    try:
        del llm
    except Exception:
        pass
    try:
        from vllm.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel

        destroy_model_parallel()
        destroy_distributed_environment()
    except Exception:
        pass
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    time.sleep(3)


def build_judge_prompt(tok, problem: str, answer: str, solution: str, is_gemma: bool) -> str:
    """Build chat-templated judge prompt guaranteed to stay under JUDGE_MAX_PROMPT_TOKENS."""
    prob_s = problem.strip()[:1500]
    ans_s = str(answer).strip()[:200]
    sol_s = solution.strip()
    if len(sol_s) > 7500:
        sol_s = sol_s[:4500] + "\n...[middle omitted]...\n" + sol_s[-2500:]

    def _render(s_txt: str) -> str:
        user_msg = JUDGE_USER_TEMPLATE.format(problem=prob_s, answer=ans_s, solution=s_txt)
        msgs = [{"role": "user", "content": user_msg}]
        if is_gemma:
            try:
                return tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                pass
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    prompt = _render(sol_s)
    ids = tok.encode(prompt, add_special_tokens=False)
    if len(ids) <= JUDGE_MAX_PROMPT_TOKENS:
        return prompt
    # Shrink solution text cleanly until guaranteed within token budget
    max_chars = len(sol_s)
    while len(ids) > JUDGE_MAX_PROMPT_TOKENS and max_chars > 400:
        max_chars = int(max_chars * 0.65)
        head = max_chars * 2 // 3
        tail = max_chars - head
        sol_trim = sol_s[:head] + "\n...[truncated]...\n" + sol_s[-tail:]
        prompt = _render(sol_trim)
        ids = tok.encode(prompt, add_special_tokens=False)
    return prompt


def load_target_records(
    target: dict, pmaps: dict[str, dict[str, tuple[str, str]]]
) -> tuple[list[dict], list[dict]]:
    """Load JSONL rows and extract all correct samples with saved text for judging.

    If target['sample_subset_only'] is True (Phase G math500_full), restrict n_samples per problem
    to ONLY the prefix of samples that have text saved (e.g. first 2 samples) so unbiased
    pass@k / CoT-Pass@k on that subset is mathematically exact (never treating unsaved texts as invalid!).
    """
    path = Path(target["path"])
    ds = target["dataset"]
    dmap = pmaps.get(ds, {})
    rows = []
    judge_items = []
    subset_only = bool(target.get("sample_subset_only", False))

    with path.open() as fh:
        for row_idx, line in enumerate(fh):
            if not line.strip():
                continue
            r = json.loads(line)
            uid = str(r.get("unique_id", r.get("problem_id", r.get("id", row_idx))))
            prob_txt = r.get("problem")
            ans_txt = str(r.get("answer", ""))
            if not prob_txt:
                if uid in dmap:
                    prob_txt, map_ans = dmap[uid]
                    if not ans_txt:
                        ans_txt = map_ans
                else:
                    raise KeyError(f"Missing problem text for dataset={ds} uid={uid} in {path}")
            samples = r.get("samples", [])
            if subset_only:
                # Phase G saved text on samples 0 and 1 unconditionally -> exact N=2 random subset!
                samples = [s for s in samples[:2] if "text" in s]
            n_samp = len(samples)
            row_meta = {
                "uid": uid,
                "n_samples": n_samp,
                "correct_indices": [],
                "sample_flags": {},
            }
            for s_idx, s in enumerate(samples):
                ok = bool(s.get("ok", s.get("correct", False)))
                if not ok:
                    continue
                txt = s.get("text", "")
                if not txt:
                    continue
                row_meta["correct_indices"].append(s_idx)
                has_code = bool(s.get("has_code", pf.has_code(txt)))
                word_len = int(s.get("word_len", len(txt.split())))
                has_box = bool(s.get("has_boxed", extract_boxed(txt) is not None))
                premature = bool(s.get("premature_box", has_box and word_len < 30))
                row_meta["sample_flags"][s_idx] = {
                    "has_code": has_code,
                    "premature": premature,
                    "word_len": word_len,
                }
                judge_items.append(
                    {
                        "label": target["label"],
                        "row_idx": len(rows),
                        "s_idx": s_idx,
                        "uid": uid,
                        "problem": prob_txt,
                        "answer": ans_txt,
                        "solution": txt,
                    }
                )
            rows.append(row_meta)
    return rows, judge_items


def run_judge_pass(
    judge_key: str,
    repo_id: str,
    is_gemma: bool,
    items: list[dict],
    cache_path: Path,
) -> dict[tuple[str, int, int], dict]:
    """Run one judge model ONCE over all uncached items, saving verdicts incrementally."""
    cached: dict[tuple[str, int, int], dict] = {}
    if cache_path.exists():
        with cache_path.open() as fh:
            for line in fh:
                if not line.strip():
                    continue
                d = json.loads(line)
                cached[(d["label"], int(d["row_idx"]), int(d["s_idx"]))] = d

    todo = [it for it in items if (it["label"], it["row_idx"], it["s_idx"]) not in cached]
    print(
        f"[JUDGE {judge_key}] total={len(items)} cached={len(items)-len(todo)} todo={len(todo)}",
        flush=True,
    )
    if not todo:
        return cached

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    resolved = pf.resolve_repo(repo_id)
    tok = AutoTokenizer.from_pretrained(resolved, trust_remote_code=True)
    t0 = time.time()
    prompts = [
        build_judge_prompt(tok, it["problem"], it["answer"], it["solution"], is_gemma=is_gemma)
        for it in todo
    ]
    print(f"[JUDGE {judge_key}] formatted {len(prompts)} prompts in {time.time()-t0:.1f}s", flush=True)

    llm_kwargs = {
        "model": resolved,
        "dtype": "bfloat16",
        "max_model_len": JUDGE_MAX_MODEL_LEN,
        "gpu_memory_utilization": 0.85,
        "trust_remote_code": True,
        "seed": 0,
    }
    if is_gemma:
        llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "audio": 0}

    llm = LLM(**llm_kwargs)
    stops = ["<turn|>", "<|eot_id|>", "<|im_end|>", "<|endoftext|>"]
    sp = SamplingParams(
        temperature=0.0,
        max_tokens=JUDGE_MAX_NEW_TOKENS,
        stop=stops,
        seed=0,
    )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    t_gen = time.time()
    done = 0
    with cache_path.open("a") as out_fh:
        for i in range(0, len(todo), JUDGE_BATCH_SIZE):
            b_items = todo[i : i + JUDGE_BATCH_SIZE]
            b_prompts = prompts[i : i + JUDGE_BATCH_SIZE]
            outs = llm.generate(b_prompts, sp, use_tqdm=False)
            for it, o in zip(b_items, outs):
                raw = o.outputs[0].text.strip()
                valid, parse_ok = parse_verdict(raw)
                rec = {
                    "label": it["label"],
                    "row_idx": it["row_idx"],
                    "s_idx": it["s_idx"],
                    "uid": it["uid"],
                    "valid": valid,
                    "parse_ok": parse_ok,
                    "raw": raw[:320],
                }
                out_fh.write(json.dumps(rec) + "\n")
                cached[(it["label"], it["row_idx"], it["s_idx"])] = rec
            out_fh.flush()
            done += len(b_items)
            dt = max(time.time() - t_gen, 1e-6)
            if done % (JUDGE_BATCH_SIZE * 4) == 0 or done == len(todo):
                print(
                    f"[JUDGE {judge_key}] {done}/{len(todo)} ({done/dt:.1f} prompts/s, elapsed={dt:.1f}s)",
                    flush=True,
                )

    _cleanup_vllm(llm)
    return cached


def aggregate_and_save(
    targets: list[dict],
    target_rows: dict[str, list[dict]],
    target_items_by_label: dict[str, list[dict]],
    gemma_v: dict[tuple[str, int, int], dict],
    llama_v: dict[tuple[str, int, int], dict],
    out_dir: Path,
) -> list[dict]:
    """Compute exact CoT-Pass@K metrics and Cohen's kappa for every target and write .cot.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    spotcheck_pool = {"both_valid": [], "both_invalid": [], "disagree": []}

    for t in targets:
        label = t["label"]
        rows = target_rows[label]
        if not rows:
            continue
        n_probs = len(rows)
        ns = [r["n_samples"] for r in rows]
        min_n = min(ns) if ns else 0
        ks = [k for k in (1, 2, 4, 8, 16, 32, 64) if k <= min_n]

        raw_pk = {str(k): 0.0 for k in ks}
        gemma_pk = {str(k): 0.0 for k in ks}
        llama_pk = {str(k): 0.0 for k in ks}
        both_pk = {str(k): 0.0 for k in ks}
        either_pk = {str(k): 0.0 for k in ks}

        g_bools, l_bools = [], []
        g_parse = l_parse = 0
        code_tot = code_both = nl_tot = nl_both = prem_tot = prem_both = 0
        tot_samples = tot_correct = 0

        for r_idx, r in enumerate(rows):
            n = r["n_samples"]
            tot_samples += n
            c_raw = len(r["correct_indices"])
            tot_correct += c_raw
            c_g = c_l = c_both = c_either = 0
            for s_idx in r["correct_indices"]:
                key = (label, r_idx, s_idx)
                gv = gemma_v.get(key, {"valid": False, "parse_ok": False})
                lv = llama_v.get(key, {"valid": False, "parse_ok": False})
                gb = bool(gv["valid"])
                lb = bool(lv["valid"])
                g_bools.append(gb)
                l_bools.append(lb)
                g_parse += int(bool(gv.get("parse_ok", False)))
                l_parse += int(bool(lv.get("parse_ok", False)))
                c_g += int(gb)
                c_l += int(lb)
                both = gb and lb
                c_both += int(both)
                c_either += int(gb or lb)

                flags = r["sample_flags"][s_idx]
                if flags["has_code"]:
                    code_tot += 1
                    code_both += int(both)
                else:
                    nl_tot += 1
                    nl_both += int(both)
                if flags["premature"]:
                    prem_tot += 1
                    prem_both += int(both)

            for k in ks:
                ks_str = str(k)
                raw_pk[ks_str] += pass_at_k(n, c_raw, k)
                gemma_pk[ks_str] += pass_at_k(n, c_g, k)
                llama_pk[ks_str] += pass_at_k(n, c_l, k)
                both_pk[ks_str] += pass_at_k(n, c_both, k)
                either_pk[ks_str] += pass_at_k(n, c_either, k)

        for k in ks:
            ks_str = str(k)
            raw_pk[ks_str] = round(raw_pk[ks_str] / n_probs, 4)
            gemma_pk[ks_str] = round(gemma_pk[ks_str] / n_probs, 4)
            llama_pk[ks_str] = round(llama_pk[ks_str] / n_probs, 4)
            both_pk[ks_str] = round(both_pk[ks_str] / n_probs, 4)
            either_pk[ks_str] = round(either_pk[ks_str] / n_probs, 4)

        agree, kappa = cohen_kappa(g_bools, l_bools)
        n_judged = len(g_bools)
        summary = {
            "label": label,
            "group": t["group"],
            "dataset": t["dataset"],
            "source_jsonl": t["path"],
            "n_problems": n_probs,
            "n_samples_per_problem": min_n,
            "total_samples": tot_samples,
            "total_correct_judged": n_judged,
            "raw_pass_k": raw_pk,
            "gemma_cot_pass_k": gemma_pk,
            "llama_cot_pass_k": llama_pk,
            "both_cot_pass_k": both_pk,
            "either_cot_pass_k": either_pk,
            "cot_valid_given_correct": {
                "gemma": round(sum(g_bools) / n_judged, 4) if n_judged else None,
                "llama": round(sum(l_bools) / n_judged, 4) if n_judged else None,
                "both": round(sum(1 for x, y in zip(g_bools, l_bools) if x and y) / n_judged, 4) if n_judged else None,
                "either": round(sum(1 for x, y in zip(g_bools, l_bools) if x or y) / n_judged, 4) if n_judged else None,
            },
            "inter_judge": {
                "agreement": round(agree, 4),
                "cohen_kappa": round(kappa, 4),
                "gemma_parse_ok_rate": round(g_parse / n_judged, 4) if n_judged else None,
                "llama_parse_ok_rate": round(l_parse / n_judged, 4) if n_judged else None,
            },
            "stratified_both_valid_rate": {
                "code_n": code_tot,
                "code_valid_rate": round(code_both / code_tot, 4) if code_tot else None,
                "nl_n": nl_tot,
                "nl_valid_rate": round(nl_both / nl_tot, 4) if nl_tot else None,
                "premature_box_n": prem_tot,
                "premature_box_valid_rate": round(prem_both / prem_tot, 4) if prem_tot else None,
            },
        }
        (out_dir / f"{label}.cot.json").write_text(json.dumps(summary, indent=2) + "\n")
        summaries.append(summary)

        # Collect calibration samples
        for it in target_items_by_label.get(label, [])[:200]:
            key = (label, it["row_idx"], it["s_idx"])
            gv = gemma_v.get(key)
            lv = llama_v.get(key)
            if not gv or not lv:
                continue
            gb, lb = bool(gv["valid"]), bool(lv["valid"])
            entry = {
                "label": label,
                "uid": it["uid"],
                "problem": it["problem"][:500],
                "answer": it["answer"],
                "solution": it["solution"][:1200],
                "gemma_valid": gb,
                "gemma_raw": gv.get("raw", ""),
                "llama_valid": lb,
                "llama_raw": lv.get("raw", ""),
            }
            if gb and lb and len(spotcheck_pool["both_valid"]) < 200:
                spotcheck_pool["both_valid"].append(entry)
            elif (not gb) and (not lb) and len(spotcheck_pool["both_invalid"]) < 200:
                spotcheck_pool["both_invalid"].append(entry)
            elif (gb != lb) and len(spotcheck_pool["disagree"]) < 200:
                spotcheck_pool["disagree"].append(entry)

        p1 = raw_pk.get("1", 0.0)
        cb1 = both_pk.get("1", 0.0)
        kmax = str(ks[-1]) if ks else "1"
        print(
            f"COT_SUMMARY {label:42s} | raw@1={p1:.3f} both@1={cb1:.3f} "
            f"| raw@{kmax}={raw_pk.get(kmax, 0):.3f} both@{kmax}={both_pk.get(kmax, 0):.3f} "
            f"| V|ok(both)={summary['cot_valid_given_correct']['both']} kappa={kappa:.3f}",
            flush=True,
        )

    rng = random.Random(42)
    cal = {
        "both_valid": rng.sample(spotcheck_pool["both_valid"], min(25, len(spotcheck_pool["both_valid"]))),
        "both_invalid": rng.sample(spotcheck_pool["both_invalid"], min(25, len(spotcheck_pool["both_invalid"]))),
        "disagree": rng.sample(spotcheck_pool["disagree"], min(20, len(spotcheck_pool["disagree"]))),
    }
    (out_dir / "calibration_spotcheck.json").write_text(json.dumps(cal, indent=2) + "\n")
    return summaries


def generate_stage2_rollouts(root: Path, specs: list[dict], out_dir: Path, in_subprocess: bool = False) -> list[dict]:
    """Load each checkpoint ONCE in an isolated subprocess (guarantees 100% vLLM V1 GPU release)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    generated_targets = []

    if not in_subprocess:
        for spec in specs:
            tag = spec["tag"]
            group = spec["group"]
            pending = [
                ds for ds in spec["datasets"]
                if not ((out_dir / f"gen_{tag}_{ds}.jsonl").exists() and (out_dir / f"gen_{tag}_{ds}.meta.json").exists())
            ]
            if pending:
                cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "gen_one", str(root), "--tag", tag]
                print(f"[SUBPROC GEN] {tag} pending={pending}", flush=True)
                subprocess.run(cmd, check=True)
            else:
                print(f"SKIP_GEN {tag} (all {len(spec['datasets'])} datasets already generated)", flush=True)
            for ds in spec["datasets"]:
                gen_jsonl = out_dir / f"gen_{tag}_{ds}.jsonl"
                if gen_jsonl.exists():
                    generated_targets.append(
                        {"label": f"{tag}_{ds}", "path": str(gen_jsonl), "dataset": ds, "group": group}
                    )
        return generated_targets

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    for spec in specs:
        tag = spec["tag"]
        model_path = spec["model_path"]
        family = spec["family"]
        group = spec["group"]
        datasets = spec["datasets"]

        # Check which datasets still need generation
        pending_ds = []
        for ds in datasets:
            gen_jsonl = out_dir / f"gen_{tag}_{ds}.jsonl"
            gen_meta = out_dir / f"gen_{tag}_{ds}.meta.json"
            if gen_jsonl.exists() and gen_meta.exists():
                generated_targets.append(
                    {"label": f"{tag}_{ds}", "path": str(gen_jsonl), "dataset": ds, "group": group}
                )
                print(f"SKIP_GEN {tag} {ds} (already generated)", flush=True)
            else:
                pending_ds.append(ds)

        if not pending_ds:
            continue

        if model_path.startswith("/") and not (Path(model_path) / "config.json").exists():
            print(f"SKIP_MISSING_CKPT {tag} {model_path}", flush=True)
            continue

        fspec = pf.FAMILIES[family]
        resolved = pf.resolve_repo(model_path) if not Path(model_path).exists() else model_path
        if Path(resolved).is_dir():
            if not (Path(resolved) / "tokenizer_config.json").exists():
                AutoTokenizer.from_pretrained(pf.resolve_repo(fspec["base"]), trust_remote_code=True).save_pretrained(
                    resolved
                )
            if family.startswith("gemma"):
                pf.copy_extra_configs(pf.resolve_repo(fspec["base"]), Path(resolved))

        style = fspec["style"]
        need_tok = style in ("chat", "chat_strict_box")
        tok = AutoTokenizer.from_pretrained(resolved, trust_remote_code=True) if need_tok else None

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

        t_load = time.time()
        print(f"[GEN LOAD] {tag} ({family}) for datasets={pending_ds}", flush=True)
        llm = LLM(**llm_kwargs)
        print(f"[GEN READY] {tag} loaded in {time.time()-t_load:.1f}s", flush=True)

        for ds in pending_ds:
            t_ds = time.time()
            problems, n_samp = pg.load_phase_g_dataset(root, ds)
            prompts = [pg.render_prompt_ext(p["problem"], style, tok) for p in problems]
            sp = SamplingParams(
                n=n_samp,
                temperature=0.7,
                top_p=0.95,
                max_tokens=pf.EVAL_NEW_TOKENS,
                stop=fspec["stops"],
                seed=0,
            )

            records = []
            tot_n = tot_corr = tot_loop = tot_code = tot_box = 0
            bs = 16 if n_samp <= 8 else 8
            for i in range(0, len(problems), bs):
                b_p = problems[i : i + bs]
                b_pr = prompts[i : i + bs]
                outs = llm.generate(b_pr, sp, use_tqdm=False)
                for prob, out in zip(b_p, outs):
                    samples = []
                    nc = 0
                    for o in out.outputs:
                        txt = o.text
                        ok_raw, pred = grade_completion(txt, prob["answer"])
                        ok = bool(ok_raw)
                        lp = pf.is_loop(txt)
                        cd = pf.has_code(txt)
                        bx = extract_boxed(txt) is not None and str(extract_boxed(txt)).strip() != ""
                        words = len(txt.split())
                        prem = bx and words < 30
                        nc += int(ok)
                        tot_n += 1
                        tot_corr += int(ok)
                        tot_loop += int(lp)
                        tot_code += int(cd)
                        tot_box += int(bx)
                        srec = {
                            "correct": ok,
                            "is_loop": lp,
                            "has_code": cd,
                            "has_boxed": bx,
                            "premature_box": prem,
                            "word_len": words,
                            "pred": str(pred) if pred is not None else None,
                        }
                        # Save full text for ALL correct completions (needed for exact CoT-Pass@K!) + first sample
                        if ok or len(samples) == 0:
                            srec["text"] = txt
                        samples.append(srec)
                    records.append(
                        {
                            "unique_id": prob["unique_id"],
                            "problem": prob["problem"],
                            "answer": prob["answer"],
                            "model_tag": tag,
                            "dataset": ds,
                            "n_samples": n_samp,
                            "n_correct": nc,
                            "samples": samples,
                        }
                    )

            gen_jsonl = out_dir / f"gen_{tag}_{ds}.jsonl"
            tmp_jsonl = out_dir / f"gen_{tag}_{ds}.jsonl.tmp"
            with tmp_jsonl.open("w") as fh:
                for rec in records:
                    fh.write(json.dumps(rec) + "\n")
            os.replace(tmp_jsonl, gen_jsonl)

            meta = {
                "tag": tag,
                "dataset": ds,
                "n_problems": len(problems),
                "n_samples": n_samp,
                "pass_1": round(tot_corr / max(tot_n, 1), 4),
                "loop_rate": round(tot_loop / max(tot_n, 1), 4),
                "code_rate": round(tot_code / max(tot_n, 1), 4),
                "boxed_rate": round(tot_box / max(tot_n, 1), 4),
                "total_correct": tot_corr,
                "elapsed_sec": round(time.time() - t_ds, 1),
            }
            (out_dir / f"gen_{tag}_{ds}.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
            print(
                f"[GEN DONE] {tag:30s} {ds:10s} | pass@1={meta['pass_1']:.3f} ok={tot_corr} "
                f"loop={meta['loop_rate']:.3f} ({meta['elapsed_sec']}s)",
                flush=True,
            )
            generated_targets.append({"label": f"{tag}_{ds}", "path": str(gen_jsonl), "dataset": ds, "group": group})

        _cleanup_vllm(llm)

    return generated_targets


def write_master_summary(root: Path, out_dir: Path):
    """Merge all *.cot.json into results/phase_h_cot_passk_summary.json."""
    all_summaries = []
    for p in sorted(out_dir.glob("*.cot.json")):
        all_summaries.append(json.loads(p.read_text()))
    master = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "judges": [repo for _, repo, _ in JUDGES],
        "n_evaluations": len(all_summaries),
        "results": all_summaries,
    }
    out_path = root / "results" / "phase_h_cot_passk_summary.json"
    out_path.write_text(json.dumps(master, indent=2) + "\n")
    print(f"SAVED MASTER SUMMARY: {out_path} ({len(all_summaries)} evals)", flush=True)


def run_selftest(root: Path):
    """Fast CPU-only verification of every data path, math formula, parser, and judge tokenizer."""
    print("=== PHASE H SELFTEST ===", flush=True)
    # 1) Math tests
    assert abs(pass_at_k(16, 0, 1) - 0.0) < 1e-12
    assert abs(pass_at_k(16, 16, 1) - 1.0) < 1e-12
    assert abs(pass_at_k(16, 8, 1) - 0.5) < 1e-12
    assert abs(pass_at_k(4, 2, 2) - (1.0 - 1.0 / 6.0)) < 1e-12
    assert abs(pass_at_k(4, 3, 2) - 1.0) < 1e-12
    ag, kp = cohen_kappa([True, True, False, False], [True, True, False, False])
    assert ag == 1.0 and kp == 1.0
    ag2, kp2 = cohen_kappa([True, False, True, False], [False, True, False, True])
    assert ag2 == 0.0 and kp2 == -1.0
    print("  [OK] pass_at_k & cohen_kappa exact")

    # 2) Verdict parser edge cases
    cases = [
        ("REASON: Clear algebra.\nVERDICT: VALID", (True, True)),
        ("REASON: Skips steps.\nVERDICT: INVALID", (False, True)),
        ("<|channel>thought\nLooks valid at first...\n<channel|>REASON: Actually wrong.\nVERDICT: INVALID", (False, True)),
        ("**VERDICT: VALID**", (True, True)),
        ("The derivation is INVALID.", (False, True)),
        ("The derivation is VALID.", (True, True)),
        ("", (False, False)),
        ("No verdict word here", (False, False)),
    ]
    for raw, exp in cases:
        got = parse_verdict(raw)
        assert got == exp, f"parse_verdict({raw!r}) = {got}, expected {exp}"
    print("  [OK] parse_verdict edge cases exact")

    # 3) Problem maps & Stage 1 target coverage
    pmaps = load_problem_maps(root)
    for ds, mp in pmaps.items():
        print(f"  [MAP] {ds:14s}: {len(mp)} entries")
    s1 = get_stage1_targets(root)
    tot_items = 0
    for t in s1:
        rows, items = load_target_records(t, pmaps)
        tot_items += len(items)
        assert len(rows) > 0, f"Empty rows for {t['label']}"
    print(f"  [OK] Stage 1: {len(s1)} files verified, 0 missing problem IDs, {tot_items} ok rollouts to judge")

    # 4) Stage 2 checkpoints exist
    s2 = get_stage2_specs(root)
    missing = []
    for sp in s2:
        mp = sp["model_path"]
        if mp.startswith("/") and not (Path(mp) / "config.json").exists():
            missing.append((sp["tag"], mp))
    assert not missing, f"Missing Stage 2 checkpoints: {missing}"
    print(f"  [OK] Stage 2: all {len(s2)} model checkpoints verified present")

    # 5) Judge tokenizers + truncation guard
    from transformers import AutoTokenizer

    long_sol = "Step 1: x = 2 + 2 = 4. " * 2500
    for jkey, repo, is_gemma in JUDGES:
        resolved = pf.resolve_repo(repo)
        tok = AutoTokenizer.from_pretrained(resolved, trust_remote_code=True)
        p_short = build_judge_prompt(tok, "What is 2+2?", "4", "2+2 = 4, so \\boxed{4}.", is_gemma=is_gemma)
        p_long = build_judge_prompt(tok, "What is 2+2?", "4", long_sol, is_gemma=is_gemma)
        n_short = len(tok.encode(p_short, add_special_tokens=False))
        n_long = len(tok.encode(p_long, add_special_tokens=False))
        assert n_long <= JUDGE_MAX_PROMPT_TOKENS, f"{jkey} long prompt {n_long} > {JUDGE_MAX_PROMPT_TOKENS}"
        print(f"  [OK] Judge {jkey}: short={n_short} toks, long_trimmed={n_long} toks (<= {JUDGE_MAX_PROMPT_TOKENS})")

    print("=== SELFTEST PASSED 100% ===", flush=True)


def judge_target_set(
    root: Path,
    targets: list[dict],
    pmaps: dict[str, dict[str, tuple[str, str]]],
    out_dir: Path,
    cache_prefix: str,
):
    target_rows: dict[str, list[dict]] = {}
    target_items_by_label: dict[str, list[dict]] = {}
    all_items: list[dict] = []
    for t in targets:
        rows, items = load_target_records(t, pmaps)
        target_rows[t["label"]] = rows
        target_items_by_label[t["label"]] = items
        all_items.extend(items)
    print(
        f"=== JUDGING {cache_prefix}: {len(targets)} target files, {len(all_items)} correct rollouts ===",
        flush=True,
    )
    verdicts = {}
    for jkey, repo, is_gemma in JUDGES:
        cpath = out_dir / f"verdicts_{cache_prefix}_{jkey}.jsonl"
        verdicts[jkey] = run_judge_pass(jkey, repo, is_gemma, all_items, cpath)
    aggregate_and_save(targets, target_rows, target_items_by_label, verdicts["gemma"], verdicts["llama"], out_dir)
    write_master_summary(root, out_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["all", "stage1", "stage2", "gen_one", "selftest"], default="all", nargs="?")
    ap.add_argument("root", nargs="?", default=str(ROOT_DEFAULT))
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    root = Path(args.root).resolve()
    out_dir = root / "results" / "cot_passk"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "selftest":
        run_selftest(root)
        return

    if args.mode == "gen_one":
        s2_specs = [sp for sp in get_stage2_specs(root) if sp["tag"] == args.tag]
        assert s2_specs, f"Unknown tag {args.tag}"
        generate_stage2_rollouts(root, s2_specs, out_dir, in_subprocess=True)
        return

    t0 = time.time()
    pmaps = load_problem_maps(root)

    if args.mode in ("all", "stage1"):
        s1_targets = get_stage1_targets(root)
        judge_target_set(root, s1_targets, pmaps, out_dir, cache_prefix="stage1")
        print(f"=== STAGE 1 COMPLETE in {(time.time()-t0)/60:.1f} min ===", flush=True)

    if args.mode in ("all", "stage2"):
        t2 = time.time()
        s2_specs = get_stage2_specs(root)
        s2_targets = generate_stage2_rollouts(root, s2_specs, out_dir, in_subprocess=False)
        print(f"=== STAGE 2 GENERATION COMPLETE in {(time.time()-t2)/60:.1f} min ===", flush=True)
        judge_target_set(root, s2_targets, pmaps, out_dir, cache_prefix="stage2")
        print(f"=== STAGE 2 COMPLETE in {(time.time()-t2)/60:.1f} min ===", flush=True)

    print(f"=== PHASE H ALL DONE in {(time.time()-t0)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
