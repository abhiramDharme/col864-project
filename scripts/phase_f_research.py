#!/usr/bin/env python3
"""Phase F: Deconfounding format-reward RLVR across mechanisms and model families.

Part 1 — Causal deconfounding on Qwen2.5-Math-1.5B (all fp32 master weights, 200 steps, len=1024):
  - boxed_codeneutral: exact A_i = 0 for code rollouts; pure NL boxed closure
  - code_only:         R = I[has_code]; pure Shao code-switching ceiling
  - prompt_nl_boxed:   NL-only prompt (no code prior) + boxed_only
  - noloop_eos:        R = I[terminated & !is_loop]; no \\boxed{} in reward

Part 2 — OOD generalization (MATH-Perturb Simple & Hard) across Qwen arms.

Part 3 — Cross-family fp32-LoRA GRPO (bf16 frozen base + fp32 LoRA adapters, ref via disable_adapter):
  - Gemma-4-E2B-it (Regime 2: 0% code, 0% loops, 83% unboxed -> extraction unmasking)
  - Llama-3.2-3B-Instruct (Regime 3: 1.6% code, 1% loops, 72% boxed -> true RLVR separation)
  - Llama-3.2-3B base (Regime 4: clean fp32-LoRA verification of no-competence null)

Part 4 — Mechanistic MLP-only vs Attention-only grafting across regimes.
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
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT_DEFAULT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DEFAULT))

HF_HOME = Path("/scratch/cse/dual/cs5221139/hf_cache")
os.environ.setdefault("HF_HOME", str(HF_HOME))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

for bin_dir in Path("/scratch/cse/dual/cs5221139/envs/col864").glob("lib/python*/site-packages/nvidia/*/bin"):
    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")

from col864_eval.grade import extract_boxed, grade_completion  # noqa: E402

CODE_RE = re.compile(
    r"(```python|```py|\bimport\s+(?:sympy|math|itertools|fractions|numpy)|\bdef\s+\w+\s*\(|print\()",
    re.I,
)
ANSWER_RE = re.compile(
    r"(?:final answer is|the answer is|therefore,?\s+[^.\n]{0,25}\s+is|=\s*)([^\n.]{1,40})[\.\s]*$",
    re.I,
)
LENIENT_V2_PATTERNS = [
    re.compile(r"(?:final answer|the answer|answer)\s*(?:is|=|:)\s*\$?([^\n.$]{1,60})\$?", re.I),
    re.compile(r"(?:therefore|thus|hence|so),?[^\n.]{0,60}?\bis\s+\$?([^\n.$]{1,60})\$?[\.\s]*$", re.I),
    re.compile(r"\bis\s+\$([^$\n]{1,50})\$[\.\s]*$", re.I),
    re.compile(r"\*\*([^\n*]{1,40})\*\*[\.\s]*$"),
    re.compile(r"\$\$([^$]{1,60})\$\$[\s\.]*$"),
    re.compile(r"\$([^$\n]{1,50})\$[\s\.]*$"),
]

FAMILIES = {
    "qwen200f": {
        "base": "Qwen/Qwen2.5-Math-1.5B",
        "style": "qwen",
        "stops": ["<|im_end|>", "<|endoftext|>"],
        "batch": 4,
        "accum": 2,
        "optim": "adamw_bnb_8bit",
        "lr": 1e-6,
        "completion": 1024,
        "steps": 200,
        "lora": False,
        "master_dtype": "float32",
    },
    "qwen200f_nl": {
        "base": "Qwen/Qwen2.5-Math-1.5B",
        "style": "qwen_nl",
        "stops": ["<|im_end|>", "<|endoftext|>"],
        "batch": 4,
        "accum": 2,
        "optim": "adamw_bnb_8bit",
        "lr": 1e-6,
        "completion": 1024,
        "steps": 200,
        "lora": False,
        "master_dtype": "float32",
    },
    "gemma_it_lora": {
        "base": "google/gemma-4-E2B-it",
        "style": "chat",
        "stops": ["<end_of_turn>", "<eos>"],
        "batch": 1,
        "accum": 8,
        "optim": "adamw_bnb_8bit",
        "lr": 2e-5,
        "completion": 1024,
        "steps": 150,
        "lora": True,
        "lora_r": 32,
        "lora_alpha": 64,
        "lora_targets": r".*language_model\.layers\.\d+\.(self_attn|mlp)\.(q|k|v|o|gate|up|down)_proj",
        "master_dtype": "bfloat16",
    },
    "llama_it_lora": {
        "base": "unsloth/Llama-3.2-3B-Instruct",
        "style": "chat",
        "stops": ["<|eot_id|>", "<|end_of_text|>"],
        "batch": 1,
        "accum": 8,
        "optim": "adamw_bnb_8bit",
        "lr": 2e-5,
        "completion": 1024,
        "steps": 150,
        "lora": True,
        "lora_r": 32,
        "lora_alpha": 64,
        "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "master_dtype": "bfloat16",
    },
    "llama_base_lora": {
        "base": "unsloth/Llama-3.2-3B",
        "style": "base",
        "stops": ["\nProblem:", "\n\nProblem:", "<|end_of_text|>", "<|eot_id|>"],
        "batch": 1,
        "accum": 8,
        "optim": "adamw_bnb_8bit",
        "lr": 2e-5,
        "completion": 768,
        "steps": 120,
        "lora": True,
        "lora_r": 32,
        "lora_alpha": 64,
        "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "master_dtype": "bfloat16",
    },
}

N_EVAL = 16
EVAL_NEW_TOKENS = 1536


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


def render_prompt(problem: str, style: str, tok=None) -> str:
    if style == "qwen":
        return (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\n{problem}\n"
            "Please reason step by step, and put your final answer within \\boxed{}."
            "<|im_end|>\n<|im_start|>assistant\n"
        )
    if style == "qwen_nl":
        return (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\n{problem}\n"
            "Please reason step by step in plain mathematical text without writing any Python code, "
            "and put your final answer within \\boxed{}."
            "<|im_end|>\n<|im_start|>assistant\n"
        )
    if style == "chat" and tok is not None:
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
    return (
        f"Problem: {problem}\n"
        "Please reason step by step, and put your final answer within \\boxed{}.\n\n"
        "Solution:\n"
    )


def lenient_ok(text: str, gold: str, strict: bool) -> bool:
    if strict:
        return True
    if not text:
        return False
    tail = text[-350:]
    match = ANSWER_RE.search(tail)
    if match:
        ok, _ = grade_completion("\\boxed{" + match.group(1).strip() + "}", gold)
        if ok:
            return True
    return False


def lenient_v2_ok(text: str, gold: str, strict: bool, soft1: bool) -> bool:
    if strict or soft1:
        return True
    if not text:
        return False
    tail = text[-500:].strip()
    lines = [l.strip() for l in tail.splitlines() if l.strip()]
    blk = "\n".join(lines[-3:]) if lines else tail
    for pat in LENIENT_V2_PATTERNS:
        ms = list(pat.finditer(blk))
        if ms:
            cand = ms[-1].group(1).strip().rstrip(".,;:")
            for c in (cand, cand.split("=")[-1].strip()):
                if not c:
                    continue
                ok, _ = grade_completion("\\boxed{" + c + "}", gold)
                if ok:
                    return True
    return False


def _pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def resolve_repo(repo_or_path: str) -> str:
    path = Path(repo_or_path)
    if path.exists():
        return str(path)
    slug = "models--" + repo_or_path.replace("/", "--")
    snaps = sorted((HF_HOME / "hub" / slug / "snapshots").glob("*"))
    snaps = [p for p in snaps if (p / "config.json").exists()]
    if not snaps:
        raise FileNotFoundError(f"no local snapshot for {repo_or_path}")
    return str(snaps[-1])


def eval_ids(root: Path) -> list[str]:
    ref = root / "results" / "phase_d_eval150_edge_v2.jsonl"
    if not ref.exists():
        ref = root / "results" / "base.jsonl"
    return [json.loads(l)["unique_id"] for l in ref.read_text().splitlines() if l.strip()]


def load_problems(root: Path, dataset: str) -> list[dict]:
    if dataset == "math500":
        rows = []
        for line in (root / "data" / "math500_test.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            row["unique_id"] = str(row.get("unique_id", row.get("id", len(rows))))
            row["answer"] = str(row["answer"])
            rows.append(row)
        wanted = set(eval_ids(root))
        return [r for r in rows if r["unique_id"] in wanted] or rows[:150]
    path = root / "data" / f"math_perturb_{dataset}.jsonl"
    rows = []
    for i, line in enumerate(path.read_text().splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        row["unique_id"] = str(row.get("problem_id", row.get("id", i)))
        row["answer"] = str(row["answer"])
        rows.append(row)
    rng = random.Random(0)
    rng.shuffle(rows)
    return rows[:100]


def text_decoder(model):
    inner = getattr(model, "model", None)
    for cand in (
        getattr(inner, "language_model", None) if inner is not None else None,
        getattr(model, "language_model", None),
        inner,
    ):
        if cand is not None and hasattr(cand, "layers"):
            return cand
    raise AttributeError(f"no decoder layers on {type(model)}")


def load_causal(path: str, dtype_str: str = "bfloat16", device: str = "cpu", attn_impl: str | None = None):
    import torch
    from transformers import AutoModelForCausalLM

    dt = torch.float32 if dtype_str == "float32" else torch.bfloat16
    extra = {"attn_implementation": attn_impl} if attn_impl else {}
    return AutoModelForCausalLM.from_pretrained(
        path,
        dtype=dt,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        **extra,
    ).to(device)


def copy_extra_configs(base_path: str, out_dir: Path) -> None:
    for extra_cfg in ("processor_config.json", "preprocessor_config.json", "chat_template.jinja"):
        src_cfg = Path(base_path) / extra_cfg
        dst_cfg = out_dir / extra_cfg
        if src_cfg.exists() and not dst_cfg.exists():
            shutil.copy2(src_cfg, dst_cfg)


def curate_prompts(root: Path, family: str) -> Path:
    if family.startswith("qwen"):
        return root / "results" / "edge_train_v2.jsonl"
    out_path = root / "results" / f"phase_f_train_{family}_filtered.jsonl"
    if out_path.exists() and sum(1 for l in out_path.read_text().splitlines() if l.strip()) >= 80:
        print(f"CURATE_SKIP {family} -> {out_path}", flush=True)
        return out_path
    # Reuse existing Phase E curation for gemma_it / llama_base if present
    if family == "gemma_it_lora":
        prev = root / "results" / "phase_e_train_gemma_it_filtered.jsonl"
        if prev.exists() and sum(1 for l in prev.read_text().splitlines() if l.strip()) >= 80:
            # Supplement to 160 from math_train_pool so boxed_only has plenty of unboxed examples too
            kept = [json.loads(l) for l in prev.read_text().splitlines() if l.strip()]
            seen = {r["problem"] for r in kept}
            pool = [json.loads(l) for l in (root / "results" / "math_train_pool.jsonl").read_text().splitlines() if l.strip()]
            rng = random.Random(123)
            rng.shuffle(pool)
            for r in pool:
                if r["problem"] not in seen:
                    kept.append(r)
                    seen.add(r["problem"])
                if len(kept) >= 160:
                    break
            out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept))
            print(f"CURATE_REUSE_SUPP {family} kept={len(kept)} -> {out_path}", flush=True)
            return out_path
    if family == "llama_base_lora":
        prev = root / "results" / "phase_e_train_llama_filtered.jsonl"
        if prev.exists() and sum(1 for l in prev.read_text().splitlines() if l.strip()) >= 80:
            shutil.copy2(prev, out_path)
            print(f"CURATE_REUSE {family} -> {out_path}", flush=True)
            return out_path

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    spec = FAMILIES[family]
    base_path = resolve_repo(spec["base"])
    tok = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True) if spec["style"] == "chat" else None
    pool = [json.loads(l) for l in (root / "results" / "math_train_pool.jsonl").read_text().splitlines() if l.strip()]
    rng = random.Random(42)
    rng.shuffle(pool)
    pool = pool[:500]
    kwargs = {"limit_mm_per_prompt": {"image": 0, "audio": 0}} if family.startswith("gemma") else {}
    print(f"CURATE {family} scoring {len(pool)} pool prompts at N=8", flush=True)
    llm = LLM(
        model=base_path,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.85,
        trust_remote_code=True,
        seed=0,
        **kwargs,
    )
    params = SamplingParams(
        n=8,
        temperature=0.8,
        top_p=0.95,
        max_tokens=spec["completion"],
        stop=spec["stops"],
        seed=0,
    )
    kept = []
    for start in range(0, len(pool), 32):
        batch = pool[start : start + 32]
        prompts = [render_prompt(r["problem"], spec["style"], tok) for r in batch]
        outs = llm.generate(prompts, params)
        for row, out in zip(batch, outs):
            c = sum(int(bool(grade_completion(ch.text, str(row["answer"]))[0])) for ch in out.outputs)
            if 1 <= c <= 7:
                item = dict(row)
                item["n_correct_filter"] = c
                kept.append(item)
        if len(kept) >= 221:
            kept = kept[:221]
            break
    del llm
    gc.collect()
    if len(kept) < 80:
        fallback = [json.loads(l) for l in (root / "results" / "edge_train_v2.jsonl").read_text().splitlines() if l.strip()]
        seen = {r["problem"] for r in kept}
        for r in fallback:
            if r["problem"] not in seen:
                kept.append(r)
            if len(kept) >= 221:
                break
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept))
    print(f"CURATE_DONE {family} kept={len(kept)} -> {out_path}", flush=True)
    return out_path


def _extract_text(comp) -> str:
    if isinstance(comp, str):
        return comp
    return "\n".join((m.get("content") or "") if isinstance(m, dict) else str(m) for m in comp)


def train_arm(root: Path, family: str, mode: str, steps_override: int | None = None) -> None:
    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    spec = FAMILIES[family]
    base_path = resolve_repo(spec["base"])
    steps = steps_override if steps_override is not None else spec["steps"]
    arm = f"{family}_{mode}" if steps_override is None else f"{family}_{mode}_smoke"
    out_dir = root / "ckpts" / arm
    if steps_override is None and (out_dir / "config.json").exists() and (out_dir / "DONE").exists():
        print(f"TRAIN_SKIP {arm}", flush=True)
        return

    train_path = curate_prompts(root, family)
    rows = [json.loads(l) for l in train_path.read_text().splitlines() if l.strip()]
    tok = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    eos_ids = set()
    if tok.eos_token_id is not None:
        if isinstance(tok.eos_token_id, list):
            eos_ids.update(tok.eos_token_id)
        else:
            eos_ids.add(int(tok.eos_token_id))
    for st in spec["stops"]:
        tid = tok.convert_tokens_to_ids(st)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    data = Dataset.from_list(
        [{"prompt": render_prompt(r["problem"], spec["style"], tok), "answer": str(r["answer"])} for r in rows]
    )

    length_box = [spec["completion"]]
    diag = {"calls": 0, "n": 0, "code": 0, "nl": 0, "nl_box": 0, "nl_loop": 0, "box": 0, "term": 0, "gt": 0}

    def reward_func(completions, prompts=None, answer=None, completion_ids=None, **kwargs):
        texts = [_extract_text(c) for c in completions]
        n = len(texts)
        answers = answer if answer is not None else [""] * n
        code_flags = [has_code(t) for t in texts]
        box_flags = [(extract_boxed(t) is not None and str(extract_boxed(t)).strip() != "") for t in texts]
        loop_flags = [is_loop(t) for t in texts]
        cur_len = length_box[0]
        if completion_ids is not None:
            term_flags = [(len(cids) < cur_len) or (len(cids) > 0 and cids[-1] in eos_ids) for cids in completion_ids]
        else:
            term_flags = [len(tok.encode(t, add_special_tokens=False)) < cur_len for t in texts]

        diag["calls"] += 1
        diag["n"] += n
        for cf, bf, lf, tf in zip(code_flags, box_flags, loop_flags, term_flags):
            diag["code"] += int(cf)
            diag["box"] += int(bf)
            diag["term"] += int(tf)
            if not cf:
                diag["nl"] += 1
                diag["nl_box"] += int(bf)
                diag["nl_loop"] += int(lf)

        if mode == "gt":
            rewards = []
            for t, g in zip(texts, answers):
                ok, _ = grade_completion(t, g)
                diag["gt"] += int(bool(ok))
                rewards.append(1.0 if ok else 0.0)
        elif mode == "boxed_only":
            rewards = [1.0 if bf else 0.0 for bf in box_flags]
        elif mode == "code_only":
            rewards = [1.0 if cf else 0.0 for cf in code_flags]
        elif mode == "noloop_eos":
            rewards = [1.0 if (tf and not lf) else 0.0 for tf, lf in zip(term_flags, loop_flags)]
        elif mode == "boxed_codeneutral":
            # Exact orthogonalized reward: within each prompt group, NL rollouts get 1/0 for boxed,
            # and every code rollout gets mean(NL rewards in that group) so its GRPO advantage A_i == 0.
            groups: dict[str, list[int]] = defaultdict(list)
            p_list = prompts if prompts is not None else ["_all"] * n
            for idx, p in enumerate(p_list):
                p_key = p if isinstance(p, str) else json.dumps(p, sort_keys=True)
                groups[p_key].append(idx)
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
        else:
            raise ValueError(f"unknown mode {mode}")

        if diag["calls"] % 20 == 0:
            tot = max(1, diag["n"])
            nl_tot = max(1, diag["nl"])
            print(
                f"REWARD_DIAG {arm} calls={diag['calls']} code={diag['code']/tot:.3f} "
                f"box={diag['box']/tot:.3f} term={diag['term']/tot:.3f} "
                f"nl_box={diag['nl_box']/nl_tot:.3f} nl_loop={diag['nl_loop']/nl_tot:.3f}",
                flush=True,
            )
        return rewards

    is_gemma = family.startswith("gemma")
    use_lora = bool(spec.get("lora", False))
    peft_cfg = None
    if use_lora:
        from peft import LoraConfig

        peft_cfg = LoraConfig(
            r=spec["lora_r"],
            lora_alpha=spec["lora_alpha"],
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=spec["lora_targets"],
        )

    init_kwargs: dict[str, object] = {
        "dtype": spec["master_dtype"],
        "low_cpu_mem_usage": True,
    }
    if is_gemma:
        init_kwargs["attn_implementation"] = "eager"

    wanted = {
        "output_dir": str(out_dir),
        "max_steps": steps,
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
        "save_steps": steps,
        "report_to": "none",
        "seed": 0,
        "use_vllm": False,
        "remove_unused_columns": False,
        "model_init_kwargs": init_kwargs if not is_gemma else None,
    }
    allowed = set(inspect.signature(GRPOConfig.__init__).parameters)
    trainer_params = set(inspect.signature(GRPOTrainer.__init__).parameters)
    print(
        f"TRAIN {arm} steps={steps} lora={use_lora} lr={spec['lr']} len={spec['completion']} master={spec['master_dtype']}",
        flush=True,
    )

    length = spec["completion"]
    while True:
        length_box[0] = length
        model_arg: object = base_path
        if is_gemma:
            model_arg = load_causal(base_path, dtype_str=spec["master_dtype"], attn_impl="eager")
        wanted["max_completion_length"] = length
        args = GRPOConfig(**{k: v for k, v in wanted.items() if k in allowed and v is not None})
        trainer_kwargs = {
            "model": model_arg,
            "reward_funcs": reward_func,
            "args": args,
            "train_dataset": data,
        }
        if peft_cfg is not None:
            trainer_kwargs["peft_config"] = peft_cfg
        if "processing_class" in trainer_params:
            trainer_kwargs["processing_class"] = tok
        elif "tokenizer" in trainer_params:
            trainer_kwargs["tokenizer"] = tok

        trainer = GRPOTrainer(**trainer_kwargs)
        # Hard guard against the bf16 master-weight bug: guarantee ALL trainable params are float32!
        cast_n = 0
        train_dtypes = Counter()
        n_train = 0
        for p in trainer.model.parameters():
            if p.requires_grad:
                if p.dtype != torch.float32:
                    p.data = p.data.float()
                    cast_n += 1
                train_dtypes[str(p.dtype)] += 1
                n_train += p.numel()
        print(
            f"TRAINABLE_CHECK {arm} params={n_train:,} dtypes={dict(train_dtypes)} cast_to_fp32={cast_n} "
            f"ref_is_none={getattr(trainer, 'ref_model', 'na') is None}",
            flush=True,
        )
        assert list(train_dtypes.keys()) == ["torch.float32"], f"Non-fp32 trainable params: {train_dtypes}"

        try:
            trainer.train()
            break
        except torch.cuda.OutOfMemoryError:
            if length <= 256:
                raise
            length //= 2
            print(f"GRPO OOM, retrying max_completion_length={length}", flush=True)
            del trainer, model_arg
            gc.collect()
            torch.cuda.empty_cache()

    out_dir.mkdir(parents=True, exist_ok=True)
    log_hist = list(getattr(trainer.state, "log_history", []))
    if use_lora:
        unwrapped = trainer.accelerator.unwrap_model(trainer.model)
        # Compute LoRA delta norm diagnostic before merging
        lora_norm2 = sum(float(p.detach().float().pow(2).sum().item()) for n_, p in unwrapped.named_parameters() if "lora_B" in n_)
        print(f"LORA_MERGE {arm} lora_B_fro_norm={math.sqrt(lora_norm2):.6f}", flush=True)
        merged = unwrapped.merge_and_unload()
        merged.save_pretrained(str(out_dir), safe_serialization=True)
        del merged
    else:
        trainer.save_model(str(out_dir))
    tok.save_pretrained(out_dir)
    copy_extra_configs(base_path, out_dir)
    (out_dir / "DONE").write_text("ok\n")
    stats_path = root / "results" / f"phase_f_train_stats_{arm}.json"
    stats_path.write_text(json.dumps({"arm": arm, "family": family, "mode": mode, "steps": steps, "len": length, "diag": diag, "log_history": log_hist}, indent=2) + "\n")
    del trainer
    gc.collect()
    torch.cuda.empty_cache()
    print(f"TRAIN_DONE {arm}", flush=True)


def eval_model(
    root: Path,
    model: str,
    tag: str,
    family: str,
    dataset: str = "math500",
    use_chat_template: bool = False,
) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    spec = FAMILIES[family]
    if Path(model).is_dir() and not (Path(model) / "config.json").exists():
        print(f"EVAL_SKIP missing checkpoint {model}", flush=True)
        return
    model_path = resolve_repo(model) if not Path(model).exists() else model
    if Path(model_path).is_dir():
        if not (Path(model_path) / "tokenizer_config.json").exists():
            AutoTokenizer.from_pretrained(resolve_repo(spec["base"]), trust_remote_code=True).save_pretrained(model_path)
        if family.startswith("gemma"):
            copy_extra_configs(resolve_repo(spec["base"]), Path(model_path))

    use_chat = use_chat_template or spec["style"] == "chat"
    chat_tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True) if use_chat else None
    rows = load_problems(root, dataset)
    out_path = root / "results" / f"phase_f_eval_{tag}_{dataset}.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["unique_id"])
    pending = [r for r in rows if r["unique_id"] not in done]
    print(f"EVAL {tag} {dataset} pending={len(pending)}/{len(rows)}", flush=True)
    if not pending:
        summarize_eval(out_path)
        return

    kwargs = {"limit_mm_per_prompt": {"image": 0, "audio": 0}} if family.startswith("gemma") else {}
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.85,
        trust_remote_code=True,
        seed=0,
        **kwargs,
    )
    params = SamplingParams(
        n=N_EVAL,
        temperature=0.7,
        top_p=0.95,
        max_tokens=EVAL_NEW_TOKENS,
        stop=spec["stops"],
        seed=0,
    )
    for start in range(0, len(pending), 8):
        batch = pending[start : start + 8]
        prompts = [render_prompt(r["problem"], "chat" if use_chat else spec["style"], chat_tok) for r in batch]
        outputs = llm.generate(prompts, params)
        for row, out in zip(batch, outputs):
            samples = []
            n_ok = n_len = n_len2 = n_loop = n_code = n_box = n_pre = 0
            for i, ch in enumerate(out.outputs):
                text = ch.text
                ok, pred = grade_completion(text, row["answer"])
                soft = lenient_ok(text, row["answer"], bool(ok))
                soft2 = lenient_v2_ok(text, row["answer"], bool(ok), soft)
                loop = is_loop(text)
                code = has_code(text)
                boxed = extract_boxed(text)
                has_box = boxed is not None and str(boxed).strip() != ""
                words = len(text.split())
                premature = has_box and words < 30
                n_ok += int(bool(ok))
                n_len += int(soft)
                n_len2 += int(soft2)
                n_loop += int(loop)
                n_code += int(code)
                n_box += int(has_box)
                n_pre += int(premature)
                rec = {
                    "correct": bool(ok),
                    "lenient": soft,
                    "lenient_v2": soft2,
                    "is_loop": loop,
                    "has_code": code,
                    "has_boxed": has_box,
                    "premature_box": premature,
                    "word_len": words,
                    "pred": pred,
                }
                if i < 2 or ok:
                    rec["text"] = text[:3000]
                samples.append(rec)
            record = {
                "unique_id": row["unique_id"],
                "answer": row["answer"],
                "model_tag": tag,
                "dataset": dataset,
                "n_samples": N_EVAL,
                "n_correct": n_ok,
                "n_lenient": n_len,
                "n_lenient_v2": n_len2,
                "n_loop": n_loop,
                "n_code": n_code,
                "n_boxed": n_box,
                "n_premature": n_pre,
                "samples": samples,
            }
            with out_path.open("a") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[{min(start + 8, len(pending))}/{len(pending)}] {tag} {dataset}", flush=True)
    del llm
    gc.collect()
    summarize_eval(out_path)


def summarize_eval(path: Path) -> None:
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    if not rows:
        return
    n = len(rows)
    n_s = rows[0]["n_samples"]

    def mean_pass(key: str, k: int) -> float:
        return sum(_pass_at_k(n_s, r.get(key, r["n_correct"]), k) for r in rows) / n

    total = n * n_s
    summary = {
        "tag": rows[0]["model_tag"],
        "dataset": rows[0]["dataset"],
        "n_problems": n,
        "n_samples": n_s,
        "pass_1": round(mean_pass("n_correct", 1), 4),
        "pass_16": round(mean_pass("n_correct", min(16, n_s)), 4),
        "lenient_pass_1": round(mean_pass("n_lenient", 1), 4),
        "lenient_v2_pass_1": round(mean_pass("n_lenient_v2", 1), 4),
        "lenient_v2_pass_16": round(mean_pass("n_lenient_v2", min(16, n_s)), 4),
        "loop_rate": round(sum(r["n_loop"] for r in rows) / total, 4),
        "code_rate": round(sum(r["n_code"] for r in rows) / total, 4),
        "boxed_rate": round(sum(r["n_boxed"] for r in rows) / total, 4),
        "premature_box_rate": round(sum(r["n_premature"] for r in rows) / total, 4),
    }
    code_ok = nl_ok = code_n = nl_n = nl_loop = code_loop = nl_noloop_ok = nl_noloop_n = 0
    for row in rows:
        for sample in row["samples"]:
            if sample["has_code"]:
                code_n += 1
                code_ok += int(sample["correct"])
                code_loop += int(sample["is_loop"])
            else:
                nl_n += 1
                nl_ok += int(sample["correct"])
                nl_loop += int(sample["is_loop"])
                if not sample["is_loop"]:
                    nl_noloop_n += 1
                    nl_noloop_ok += int(sample["correct"])
    summary["code_acc"] = round(code_ok / max(1, code_n), 4)
    summary["code_loop_rate"] = round(code_loop / max(1, code_n), 4)
    summary["nl_acc"] = round(nl_ok / max(1, nl_n), 4)
    summary["nl_loop_rate"] = round(nl_loop / max(1, nl_n), 4)
    summary["nl_noloop_acc"] = round(nl_noloop_ok / max(1, nl_noloop_n), 4)
    dest = path.with_suffix(".summary.json")
    dest.write_text(json.dumps(summary, indent=2) + "\n")
    print("SUMMARY " + json.dumps(summary), flush=True)


def stage_graft_mlp_attn(root: Path, rl_ckpt: str, tag_prefix: str, family: str) -> None:
    """Evaluate base + delta_MLP and base + delta_Attn on MATH-500."""
    import torch
    from transformers import AutoTokenizer

    if not (Path(rl_ckpt) / "config.json").exists():
        print(f"GRAFT_SKIP missing {rl_ckpt}", flush=True)
        return
    spec = FAMILIES[family]
    base_path = resolve_repo(spec["base"])
    attn_impl = "eager" if family.startswith("gemma") else None
    for part in ("mlp", "attn"):
        tag = f"{tag_prefix}_graft_{part}"
        summary_file = root / "results" / f"phase_f_eval_{tag}_math500.summary.json"
        if summary_file.exists():
            print(f"GRAFT_SKIP_DONE {tag}", flush=True)
            continue
        base_m = load_causal(base_path, dtype_str="bfloat16", attn_impl=attn_impl)
        rl_m = load_causal(rl_ckpt, dtype_str="bfloat16", attn_impl=attn_impl)
        b_layers = text_decoder(base_m).layers
        r_layers = text_decoder(rl_m).layers
        with torch.no_grad():
            for bl, rl in zip(b_layers, r_layers):
                src_mod = rl.mlp if part == "mlp" else rl.self_attn
                dst_mod = bl.mlp if part == "mlp" else bl.self_attn
                for (n1, p1), (n2, p2) in zip(dst_mod.named_parameters(), src_mod.named_parameters()):
                    assert n1 == n2
                    p1.copy_(p2)
        tmp = Path(f"/tmp/col864_{tag}")
        if tmp.exists():
            shutil.rmtree(tmp)
        base_m.save_pretrained(tmp, safe_serialization=True)
        AutoTokenizer.from_pretrained(base_path, trust_remote_code=True).save_pretrained(tmp)
        if family.startswith("gemma"):
            copy_extra_configs(base_path, tmp)
        del base_m, rl_m
        gc.collect()
        eval_model(root, str(tmp), tag, family, dataset="math500")
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    root = Path(sys.argv[1])
    cmd = sys.argv[2]
    print(f"PHASE_F root={root} cmd={cmd}", flush=True)
    if cmd == "train":
        steps_ovr = int(sys.argv[5]) if len(sys.argv) > 5 else None
        train_arm(root, sys.argv[3], sys.argv[4], steps_override=steps_ovr)
    elif cmd == "eval":
        dataset = sys.argv[6] if len(sys.argv) > 6 else "math500"
        eval_model(root, sys.argv[3], sys.argv[4], sys.argv[5], dataset=dataset)
    elif cmd == "graft":
        stage_graft_mlp_attn(root, sys.argv[3], sys.argv[4], sys.argv[5])
    else:
        raise SystemExit(f"unknown cmd {cmd}")


if __name__ == "__main__":
    main()
