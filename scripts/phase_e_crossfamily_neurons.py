#!/usr/bin/env python3
"""Cross-family closure experiment on one A100-40GB.

Families
  qwen   Qwen2.5-Math-1.5B     matched to the existing GRPO runs
  llama  Llama-3.2-3B          newest Meta Llama that fits this GPU
  gemma  google/gemma-4-E2B    current Gemma 4 effective-2B

Llama 4 Scout/Maverick are 109B/402B and do not fit a 40GB card.

Stages (each is its own process so the GPU is released between them):
  neurons-existing   weight + logit-lens map of the saved Qwen edge/random deltas
  train              one GRPO arm
  eval               N-sample MATH-500 eval with strict, lenient, loop, code stats
  intervene          transplant / knockout / Yan L18-20 reset, then eval
  family             curate is skipped; same edge prompts; train 3 arms + eval + neurons
  all                the sequence that fits the open 30h allocation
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
from collections import Counter
from pathlib import Path

ROOT_DEFAULT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DEFAULT))

HF_HOME = Path("/scratch/cse/dual/cs5221139/hf_cache")
os.environ.setdefault("HF_HOME", str(HF_HOME))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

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

FAMILIES = {
    "qwen": {
        "base": "Qwen/Qwen2.5-Math-1.5B",
        "instruct": "Qwen/Qwen2.5-Math-1.5B-Instruct",
        "style": "qwen",
        "stops": ["<|im_end|>", "<|endoftext|>"],
        "batch": 4,
        "accum": 2,
        "optim": "adamw_bnb_8bit",
        "vllm": False,
        "vllm_mem": 0.0,
        "completion": 768,
        "steps": 100,
    },
    "llama": {
        "base": "unsloth/Llama-3.2-3B",
        "instruct": "unsloth/Llama-3.2-3B-Instruct",
        "style": "base",
        "stops": ["\nProblem:", "\n\nProblem:", "<|end_of_text|>", "<|eot_id|>"],
        "batch": 1,
        "accum": 8,
        "optim": "adamw_bnb_8bit",
        "vllm": False,
        "vllm_mem": 0.0,
        "completion": 512,
        "steps": 80,
    },
    "gemma": {
        "base": "google/gemma-4-E2B",
        "instruct": "google/gemma-4-E2B-it",
        "style": "base",
        "stops": ["\nProblem:", "\n\nProblem:", "<end_of_turn>", "<eos>"],
        "batch": 1,
        "accum": 8,
        "optim": "paged_adamw_8bit",
        "vllm": False,
        "vllm_mem": 0.0,
        "completion": 512,
        "steps": 60,
    },
    "qwen200": {
        "base": "Qwen/Qwen2.5-Math-1.5B",
        "instruct": "Qwen/Qwen2.5-Math-1.5B-Instruct",
        "style": "qwen",
        "stops": ["<|im_end|>", "<|endoftext|>"],
        "batch": 4,
        "accum": 2,
        "optim": "adamw_bnb_8bit",
        "vllm": False,
        "vllm_mem": 0.0,
        "completion": 1024,
        "steps": 200,
    },
    "qwen200f": {
        "base": "Qwen/Qwen2.5-Math-1.5B",
        "instruct": "Qwen/Qwen2.5-Math-1.5B-Instruct",
        "style": "qwen",
        "stops": ["<|im_end|>", "<|endoftext|>"],
        "batch": 4,
        "accum": 2,
        "optim": "adamw_bnb_8bit",
        "vllm": False,
        "vllm_mem": 0.0,
        "completion": 1024,
        "steps": 200,
        "master_dtype": "float32",
    },
    "gemma_it": {
        "base": "google/gemma-4-E2B-it",
        "instruct": "google/gemma-4-E2B-it",
        "style": "chat",
        "stops": ["<end_of_turn>", "<eos>"],
        "batch": 1,
        "accum": 8,
        "optim": "paged_adamw_8bit",
        "vllm": False,
        "vllm_mem": 0.0,
        "completion": 768,
        "steps": 100,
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


def render_prompt(problem: str, style: str) -> str:
    if style == "qwen":
        return (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\n{problem}\n"
            "Please reason step by step, and put your final answer within \\boxed{}."
            "<|im_end|>\n<|im_start|>assistant\n"
        )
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
    ids = []
    for line in ref.read_text().splitlines():
        if line.strip():
            ids.append(json.loads(line)["unique_id"])
    return ids


def load_problems(root: Path, ids: list[str] | None) -> list[dict]:
    rows = []
    for line in (root / "data" / "math500_test.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        row["unique_id"] = str(row.get("unique_id", row.get("id", len(rows))))
        row["answer"] = str(row["answer"])
        rows.append(row)
    if not ids:
        return rows
    wanted = set(ids)
    chosen = [r for r in rows if r["unique_id"] in wanted]
    return chosen or rows[:150]


def text_decoder(model):
    inner = getattr(model, "model", None)
    candidates = [
        getattr(inner, "language_model", None) if inner is not None else None,
        getattr(model, "language_model", None),
        inner,
    ]
    for cand in candidates:
        if cand is not None and hasattr(cand, "layers"):
            return cand
    raise AttributeError(f"no decoder layers on {type(model)}")


def load_causal(path: str, device: str = "cpu", attn_impl: str | None = None):
    import torch
    from transformers import AutoModelForCausalLM

    extra = {"attn_implementation": attn_impl} if attn_impl else {}
    return AutoModelForCausalLM.from_pretrained(
        path,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        **extra,
    ).to(device)


def neuron_scores(base_model, rl_model) -> dict[int, "object"]:
    import torch

    scores = {}
    base_layers = {i: layer.mlp for i, layer in enumerate(text_decoder(base_model).layers)}
    for i, layer in enumerate(text_decoder(rl_model).layers):
        mlp = layer.mlp
        src = base_layers[i]
        down_b = src.down_proj.weight.detach().float()
        down_r = mlp.down_proj.weight.detach().float()
        gate_b = src.gate_proj.weight.detach().float()
        gate_r = mlp.gate_proj.weight.detach().float()
        up_b = src.up_proj.weight.detach().float()
        up_r = mlp.up_proj.weight.detach().float()
        d_down = down_r - down_b
        score = d_down.norm(dim=0) * (gate_b.norm(dim=1) + up_b.norm(dim=1))
        score = score + down_b.norm(dim=0) * ((gate_r - gate_b).norm(dim=1) + (up_r - up_b).norm(dim=1))
        scores[i] = score.cpu()
        del down_b, down_r, gate_b, gate_r, up_b, up_r, d_down
    return scores


def top_neurons(scores: dict[int, "object"], k: int) -> dict[int, list[int]]:
    import torch

    flat = []
    for layer, score in scores.items():
        for neuron, value in enumerate(score.tolist()):
            flat.append((value, layer, neuron))
    flat.sort(reverse=True)
    chosen: dict[int, list[int]] = {}
    for _, layer, neuron in flat[:k]:
        chosen.setdefault(layer, []).append(neuron)
    return chosen


def logit_lens(base_model, rl_model, chosen: dict[int, list[int]], tok, n_tokens: int = 8) -> list[dict]:
    import torch

    head = rl_model.get_output_embeddings()
    if head is None:
        head = text_decoder(rl_model).embed_tokens
    lm = head.weight.detach().float()
    decoder = text_decoder(rl_model)
    norm_mod = getattr(decoder, "norm", None)
    model_type = str(getattr(rl_model.config, "model_type", ""))
    unit_offset_gemma = model_type.startswith(("gemma2", "gemma3", "gemma_2", "gemma_3")) or model_type == "gemma"
    if norm_mod is not None and hasattr(norm_mod, "weight"):
        norm = norm_mod.weight.detach().float()
        scale = (1.0 + norm) if unit_offset_gemma else norm
    else:
        scale = 1.0
    base_layers = {i: layer.mlp for i, layer in enumerate(text_decoder(base_model).layers)}
    rows = []
    for layer, neurons in chosen.items():
        mlp = decoder.layers[layer].mlp
        src = base_layers[layer]
        delta = (mlp.down_proj.weight.detach().float() - src.down_proj.weight.detach().float())
        for neuron in neurons[:12]:
            direction = delta[:, neuron] * scale
            logits = lm @ direction
            top = torch.topk(logits, n_tokens)
            bot = torch.topk(-logits, n_tokens)
            rows.append(
                {
                    "layer": layer,
                    "neuron": neuron,
                    "score": float(delta[:, neuron].norm()),
                    "promotes": [tok.decode([int(i)]) for i in top.indices],
                    "suppresses": [tok.decode([int(i)]) for i in bot.indices],
                }
            )
        del delta
    return rows


def stage_neurons_existing(root: Path) -> None:
    from transformers import AutoTokenizer

    base_path = resolve_repo(FAMILIES["qwen"]["base"])
    pairs = {
        "edge_gold": root / "grpo_edge_v2",
        "edge_random": root / "grpo_edge_random_v2",
    }
    out = {"family": "qwen", "pairs": {}}
    base = load_causal(base_path)
    tok = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
    for name, path in pairs.items():
        if not (path / "config.json").exists():
            print(f"SKIP missing {path}", flush=True)
            continue
        print(f"NEURONS {name}", flush=True)
        rl = load_causal(str(path))
        scores = neuron_scores(base, rl)
        chosen = top_neurons(scores, 256)
        lens = logit_lens(base, rl, {k: v[:8] for k, v in list(chosen.items())[:8]}, tok)
        layer_mass = {str(i): float(s.sum()) for i, s in scores.items()}
        out["pairs"][name] = {
            "top256_layers": {str(k): v for k, v in chosen.items()},
            "layer_score_mass": layer_mass,
            "logit_lens_sample": lens[:40],
        }
        del rl, scores
        gc.collect()
    del base
    dest = root / "results" / "phase_e_qwen_neurons_existing.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(f"WROTE {dest}", flush=True)


def copy_neurons(dst, src, chosen: dict[int, list[int]]) -> None:
    import torch

    src_layers = {i: layer.mlp for i, layer in enumerate(text_decoder(src).layers)}
    with torch.no_grad():
        for i, layer in enumerate(text_decoder(dst).layers):
            neurons = chosen.get(i)
            if not neurons:
                continue
            idx = torch.tensor(neurons, device=layer.mlp.down_proj.weight.device)
            src_mlp = src_layers[i]
            layer.mlp.down_proj.weight[:, idx] = src_mlp.down_proj.weight[:, idx]
            layer.mlp.gate_proj.weight[idx, :] = src_mlp.gate_proj.weight[idx, :]
            layer.mlp.up_proj.weight[idx, :] = src_mlp.up_proj.weight[idx, :]


def stage_intervene(root: Path, kind: str, k: int = 1024) -> None:
    base_path = resolve_repo(FAMILIES["qwen"]["base"])
    edge_path = root / "grpo_edge_v2"
    print(f"INTERVENE {kind} k={k}", flush=True)
    base = load_causal(base_path)
    edge = load_causal(str(edge_path))
    scores = neuron_scores(base, edge)
    if kind == "yan_l18_20":
        width = int(scores[18].shape[0])
        chosen = {layer: list(range(width)) for layer in (18, 19, 20)}
        dst, src = edge, base
        tag = "qwen_knockout_yan_l18_20"
    elif kind == "random":
        rng = random.Random(0)
        chosen = {}
        width = int(next(iter(scores.values())).shape[0])
        n_layers = len(scores)
        picks = rng.sample(range(n_layers * width), k)
        for flat in picks:
            chosen.setdefault(flat // width, []).append(flat % width)
        dst, src = edge, base
        tag = f"qwen_knockout_rand{k}"
    elif kind == "knockout":
        chosen = top_neurons(scores, k)
        dst, src = edge, base
        tag = f"qwen_knockout_top{k}"
    elif kind == "transplant":
        chosen = top_neurons(scores, k)
        dst, src = base, edge
        tag = f"qwen_transplant_top{k}"
    else:
        raise ValueError(kind)
    copy_neurons(dst, src, chosen)
    tmp = Path(f"/tmp/col864_{tag}")
    if tmp.exists():
        shutil.rmtree(tmp)
    dst.save_pretrained(tmp, safe_serialization=True)
    from transformers import AutoTokenizer

    AutoTokenizer.from_pretrained(base_path, trust_remote_code=True).save_pretrained(tmp)
    del base, edge, dst, src
    gc.collect()
    eval_model(root, str(tmp), tag, "qwen")
    shutil.rmtree(tmp, ignore_errors=True)


def reward_of(mode: str, text: str, gold: str, rng: random.Random) -> float:
    ok, _ = grade_completion(text, gold)
    boxed = extract_boxed(text)
    has_box = boxed is not None and str(boxed).strip() != ""
    loop = is_loop(text)
    code = has_code(text)
    words = len(text.split())
    if mode == "gt":
        return 1.0 if ok else 0.0
    if mode == "random":
        return 1.0 if rng.random() < 0.5 else 0.0
    if mode == "boxed_only":
        return 1.0 if has_box else 0.0
    if mode == "boxed_nocode":
        return 1.0 if has_box and not code else 0.0
    if mode == "boxed_guarded":
        box_at = text.rfind("\\boxed")
        late = box_at >= 0 and box_at >= int(0.45 * max(1, len(text)))
        return 1.0 if has_box and (not loop) and words >= 40 and late else 0.0
    raise ValueError(mode)


def curate_family_prompts(root: Path, family: str) -> Path:
    """Curate ~220 sibling-free prompts where the target family scores 1 <= c <= 7 out of 8."""
    if family.startswith("qwen"):
        return root / "results" / "edge_train_v2.jsonl"
    out_path = root / "results" / f"phase_e_train_{family}_filtered.jsonl"
    if out_path.exists() and sum(1 for l in out_path.read_text().splitlines() if l.strip()) >= 80:
        print(f"CURATE_SKIP {family} -> {out_path}", flush=True)
        return out_path
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    spec = FAMILIES[family]
    base_path = resolve_repo(spec["base"])
    chat_tok = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True) if spec["style"] == "chat" else None
    pool_path = root / "results" / "math_train_pool.jsonl"
    pool = [json.loads(l) for l in pool_path.read_text().splitlines() if l.strip()]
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
        prompts = [
            render_instruct_prompt(r["problem"], chat_tok) if chat_tok is not None else render_prompt(r["problem"], spec["style"])
            for r in batch
        ]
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
    if len(kept) < 64:
        print(f"CURATE_LOW {family} kept={len(kept)}, supplementing from edge_train_v2", flush=True)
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


def train_arm(root: Path, family: str, mode: str) -> None:
    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    spec = FAMILIES[family]
    base_path = resolve_repo(spec["base"])
    arm = f"{family}_{mode}"
    out_dir = root / "ckpts" / arm
    if (out_dir / "config.json").exists() and (out_dir / "DONE").exists():
        print(f"TRAIN_SKIP {arm}", flush=True)
        return
    train_path = curate_family_prompts(root, family)
    rows = [json.loads(l) for l in train_path.read_text().splitlines() if l.strip()]
    rng = random.Random(0)
    tok = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    data = Dataset.from_list(
        [
            {
                "prompt": render_instruct_prompt(r["problem"], tok) if spec["style"] == "chat" else render_prompt(r["problem"], spec["style"]),
                "answer": str(r["answer"]),
            }
            for r in rows
        ]
    )

    def reward_func(completions, answer, **kwargs):
        rewards = []
        for comp, gold in zip(completions, answer):
            text = comp if isinstance(comp, str) else "\n".join(
                (m.get("content") or "") if isinstance(m, dict) else str(m) for m in comp
            )
            rewards.append(reward_of(mode, text, gold, rng))
        return rewards

    is_gemma = family.startswith("gemma")
    # bf16 master weights round lr=1e-6 Adam steps to zero; Phase D trained fp32 masters.
    init_kwargs: dict[str, object] = {"dtype": spec.get("master_dtype", "bfloat16"), "low_cpu_mem_usage": True}
    if is_gemma:
        init_kwargs["attn_implementation"] = "eager"
    wanted = {
        "output_dir": str(out_dir),
        "max_steps": spec["steps"],
        "learning_rate": 1e-6,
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
        "use_vllm": spec["vllm"],
        "vllm_mode": "colocate",
        "vllm_gpu_memory_utilization": spec["vllm_mem"] or 0.3,
        "vllm_enable_sleep_mode": True,
        "vllm_max_model_length": 4096,
        "remove_unused_columns": False,
        "model_init_kwargs": init_kwargs if not is_gemma else None,
    }
    allowed = set(inspect.signature(GRPOConfig.__init__).parameters)
    trainer_params = set(inspect.signature(GRPOTrainer.__init__).parameters)
    print(
        f"TRAIN {arm} steps={spec['steps']} vllm={spec['vllm']} optim={spec['optim']} "
        f"len={spec['completion']} master={init_kwargs['dtype']}",
        flush=True,
    )
    length = spec["completion"]
    while True:
        model_arg: object = base_path
        if is_gemma:
            model_arg = load_causal(base_path, attn_impl="eager")
            for name in ("vision_tower", "audio_tower"):
                tower = getattr(getattr(model_arg, "model", model_arg), name, None)
                if tower is None:
                    tower = getattr(model_arg, name, None)
                if tower is not None:
                    for param in tower.parameters():
                        param.requires_grad = False
                    print(f"FROZE {name}", flush=True)
            ple = getattr(text_decoder(model_arg), "embed_tokens_per_layer", None)
            if ple is not None:
                for param in ple.parameters():
                    param.requires_grad = False
                print("FROZE embed_tokens_per_layer", flush=True)
        wanted["max_completion_length"] = length
        args = GRPOConfig(**{k: v for k, v in wanted.items() if k in allowed and v is not None})
        trainer_kwargs = {
            "model": model_arg,
            "reward_funcs": reward_func,
            "args": args,
            "train_dataset": data,
        }
        if "processing_class" in trainer_params:
            trainer_kwargs["processing_class"] = tok
        elif "tokenizer" in trainer_params:
            trainer_kwargs["tokenizer"] = tok
        trainer = GRPOTrainer(**trainer_kwargs)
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
    trainer.save_model(str(out_dir))
    tok.save_pretrained(out_dir)
    for extra_cfg in ("processor_config.json", "preprocessor_config.json", "chat_template.jinja"):
        src_cfg = Path(base_path) / extra_cfg
        dst_cfg = out_dir / extra_cfg
        if src_cfg.exists() and not dst_cfg.exists():
            shutil.copy2(src_cfg, dst_cfg)
    (out_dir / "DONE").write_text("ok\n")
    del trainer
    gc.collect()
    torch.cuda.empty_cache()
    print(f"TRAIN_DONE {arm}", flush=True)


def render_instruct_prompt(problem: str, tok) -> str:
    msg = [{"role": "user", "content": f"{problem}\nPlease reason step by step, and put your final answer within \\boxed{{}}."}]
    try:
        return tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    except Exception:
        return render_prompt(problem, "base")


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
    if Path(model_path).is_dir() and not (Path(model_path) / "tokenizer_config.json").exists():
        AutoTokenizer.from_pretrained(resolve_repo(spec["base"]), trust_remote_code=True).save_pretrained(model_path)
    if family.startswith("gemma") and Path(model_path).is_dir():
        base_snap = Path(resolve_repo(spec["base"]))
        for extra_cfg in ("processor_config.json", "preprocessor_config.json", "chat_template.jinja"):
            src_cfg = base_snap / extra_cfg
            dst_cfg = Path(model_path) / extra_cfg
            if src_cfg.exists() and not dst_cfg.exists():
                shutil.copy2(src_cfg, dst_cfg)
    use_chat = use_chat_template or spec["style"] == "chat"
    chat_tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True) if use_chat else None
    if dataset == "math500":
        rows = load_problems(root, eval_ids(root))
    else:
        path = root / "data" / f"math_perturb_{dataset}.jsonl"
        rows = []
        for i, line in enumerate(path.read_text().splitlines()):
            if not line.strip():
                continue
            row = json.loads(line)
            row["unique_id"] = str(row.get("problem_id", i))
            row["answer"] = str(row["answer"])
            rows.append(row)
        rng = random.Random(0)
        rng.shuffle(rows)
        rows = rows[:100]
    out_path = root / "results" / f"phase_e_eval_{tag}_{dataset}.jsonl"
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
    kwargs = {}
    if family.startswith("gemma"):
        kwargs["limit_mm_per_prompt"] = {"image": 0, "audio": 0}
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
        prompts = [
            render_instruct_prompt(r["problem"], chat_tok) if chat_tok is not None else render_prompt(r["problem"], spec["style"])
            for r in batch
        ]
        outputs = llm.generate(prompts, params)
        for row, out in zip(batch, outputs):
            samples = []
            n_ok = n_len = n_loop = n_code = n_box = n_pre = 0
            for i, ch in enumerate(out.outputs):
                text = ch.text
                ok, pred = grade_completion(text, row["answer"])
                soft = lenient_ok(text, row["answer"], bool(ok))
                loop = is_loop(text)
                code = has_code(text)
                boxed = extract_boxed(text)
                has_box = boxed is not None and str(boxed).strip() != ""
                words = len(text.split())
                premature = has_box and words < 30
                n_ok += int(bool(ok))
                n_len += int(soft)
                n_loop += int(loop)
                n_code += int(code)
                n_box += int(has_box)
                n_pre += int(premature)
                rec = {
                    "correct": bool(ok),
                    "lenient": soft,
                    "is_loop": loop,
                    "has_code": code,
                    "has_boxed": has_box,
                    "premature_box": premature,
                    "word_len": words,
                    "pred": pred,
                }
                if i < 1 or ok:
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
        return sum(_pass_at_k(n_s, r[key], k) for r in rows) / n

    total = n * n_s
    summary = {
        "tag": rows[0]["model_tag"],
        "dataset": rows[0]["dataset"],
        "n_problems": n,
        "n_samples": n_s,
        "pass_1": round(mean_pass("n_correct", 1), 4),
        "pass_16": round(mean_pass("n_correct", min(16, n_s)), 4),
        "lenient_pass_1": round(mean_pass("n_lenient", 1), 4),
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


def stage_family_neurons(root: Path, family: str) -> None:
    from transformers import AutoTokenizer

    spec = FAMILIES[family]
    base = resolve_repo(spec["base"])
    attn_impl = "eager" if family.startswith("gemma") else None
    base_m = load_causal(base, attn_impl=attn_impl)
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    pairs = {}
    for mode in ("boxed_only", "boxed_guarded", "gt"):
        rl_path = root / "ckpts" / f"{family}_{mode}"
        if not (rl_path / "config.json").exists():
            continue
        rl = load_causal(str(rl_path), attn_impl=attn_impl)
        scores = neuron_scores(base_m, rl)
        chosen = top_neurons(scores, 256)
        lens = logit_lens(base_m, rl, {k: v[:6] for k, v in list(chosen.items())[:6]}, tok)
        pairs[mode] = {
            "top256_layers": {str(k): v for k, v in chosen.items()},
            "layer_score_mass": {str(i): float(s.sum()) for i, s in scores.items()},
            "logit_lens_sample": lens[:30],
        }
        del rl, scores
        gc.collect()
    if pairs:
        dest = root / "results" / f"phase_e_{family}_neurons.json"
        dest.write_text(
            json.dumps({"family": family, "model": spec["base"], "pairs": pairs}, indent=2) + "\n"
        )
        print(f"WROTE {dest}", flush=True)
    del base_m
    gc.collect()


def stage_family(root: Path, family: str) -> None:
    spec = FAMILIES[family]
    base = resolve_repo(spec["base"])
    instruct = resolve_repo(spec["instruct"])
    eval_model(root, base, f"{family}_base", family)
    if spec["instruct"] != spec["base"]:
        eval_model(root, instruct, f"{family}_instruct", family, use_chat_template=True)
    for mode in ("boxed_only", "boxed_guarded", "gt"):
        train_arm(root, family, mode)
        eval_model(root, str(root / "ckpts" / f"{family}_{mode}"), f"{family}_{mode}", family)
    if not family.startswith("qwen"):
        stage_family_neurons(root, family)


def stage_qwen_neurons_trained(root: Path, arm_prefix: str = "qwen") -> None:
    from transformers import AutoTokenizer

    base_path = resolve_repo(FAMILIES["qwen"]["base"])
    candidates = {
        "edge_gold": root / "grpo_edge_v2",
        "edge_random": root / "grpo_edge_random_v2",
        "boxed_only": root / "ckpts" / f"{arm_prefix}_boxed_only",
        "boxed_nocode": root / "ckpts" / f"{arm_prefix}_boxed_nocode",
    }
    base = load_causal(base_path)
    tok = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
    pairs = {}
    sets = {}
    for name, path in candidates.items():
        if not (path / "config.json").exists():
            continue
        rl = load_causal(str(path))
        scores = neuron_scores(base, rl)
        chosen = top_neurons(scores, 256)
        sets[name] = {(k, n) for k, v in chosen.items() for n in v}
        lens = logit_lens(base, rl, {k: v[:6] for k, v in list(chosen.items())[:8]}, tok)
        pairs[name] = {
            "top256_layers": {str(k): v for k, v in chosen.items()},
            "layer_score_mass": {str(i): float(s.sum()) for i, s in scores.items()},
            "logit_lens_sample": lens[:36],
        }
        del rl, scores
        gc.collect()
    overlaps = {}
    names = sorted(sets)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            overlaps[f"{a}__vs__{b}"] = len(sets[a] & sets[b])
    dest = root / "results" / f"phase_e_{arm_prefix}_neurons_all4.json"
    dest.write_text(json.dumps({"family": arm_prefix, "overlaps_top256": overlaps, "pairs": pairs}, indent=2) + "\n")
    print(f"WROTE {dest} overlaps={overlaps}", flush=True)
    del base
    gc.collect()


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else ROOT_DEFAULT)
    cmd = sys.argv[2] if len(sys.argv) > 2 else "all"
    print(f"PHASE_E root={root} cmd={cmd}", flush=True)
    if cmd == "neurons-existing":
        stage_neurons_existing(root)
    elif cmd == "neurons-qwen-all":
        stage_qwen_neurons_trained(root, sys.argv[3] if len(sys.argv) > 3 else "qwen")
    elif cmd == "neurons-family":
        stage_family_neurons(root, sys.argv[3])
    elif cmd == "train":
        train_arm(root, sys.argv[3], sys.argv[4])
    elif cmd == "eval":
        eval_model(root, sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6] if len(sys.argv) > 6 else "math500")
    elif cmd == "intervene":
        stage_intervene(root, sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 1024)
    elif cmd == "family":
        stage_family(root, sys.argv[3])
    elif cmd == "all":
        stage_neurons_existing(root)
        for mode in ("boxed_only", "boxed_nocode"):
            train_arm(root, "qwen", mode)
            eval_model(root, str(root / "ckpts" / f"qwen_{mode}"), f"qwen_{mode}", "qwen")
        eval_model(root, str(root / "grpo_edge_v2"), "qwen_edge_gold", "qwen")
        for kind, k in (("transplant", 1024), ("knockout", 1024), ("yan_l18_20", 0)):
            stage_intervene(root, kind, k or 1024)
        stage_family(root, "llama")
        stage_family(root, "gemma")
        print("PHASE_E_ALL_DONE", flush=True)
    else:
        raise SystemExit(f"unknown cmd {cmd}")


if __name__ == "__main__":
    main()
