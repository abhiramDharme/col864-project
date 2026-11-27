"""Sample N completions per problem and grade them.

vLLM is the proposal backend. A transformers path exists so a single problem
can be smoke-tested where vLLM is not installed. Full N=64 MATH-500 runs belong
on a CUDA machine: Qwen2.5-Math-1.5B has a 4096-token context, so the default
generation cap is 3072 new tokens.
"""

from __future__ import annotations

import os

import json
from pathlib import Path

from col864_eval.grade import grade_completion
from col864_eval.prompts import render_prompt

STOP_TOKENS = ["<|im_end|>", "<|endoftext|>"]


def load_done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done = set()
    with path.open() as handle:
        for line in handle:
            if line.strip():
                done.add(json.loads(line)["unique_id"])
    return done


def append_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def grade_samples(completions: list[str], gold: str) -> list[dict]:
    graded = []
    for text in completions:
        correct, pred = grade_completion(text, gold)
        graded.append({"text": text, "pred": pred, "correct": correct})
    return graded


def cuda_dtype_name() -> str:
    """bfloat16 needs compute capability 8+. Free Colab is a T4 (7.5) and rejects it."""
    import os
    import torch

    if os.environ.get("COL864_DTYPE"):  # opt-in override, e.g. float32 (Amendment 2, R2)
        return os.environ["COL864_DTYPE"]
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return "bfloat16"
    return "float16"


def load_vllm(model: str, seed: int, gpu_memory_utilization: float = 0.85):
    from vllm import LLM

    return LLM(
        model=model,
        seed=seed,
        trust_remote_code=True,
        dtype=cuda_dtype_name(),
        max_model_len=4096,  # Qwen2.5-Math max_position_embeddings
        gpu_memory_utilization=gpu_memory_utilization,
    )


def vllm_params(n: int, temperature: float, top_p: float, max_new_tokens: int, seed: int):
    from vllm import SamplingParams

    return SamplingParams(
        n=n,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_new_tokens,
        stop=STOP_TOKENS,
        seed=seed,
    )


def generate_vllm_one(llm, prompt: str, params) -> list[str]:
    outputs = llm.generate([prompt], params)
    return [choice.text for choice in outputs[0].outputs]


def generate_transformers(
    prompts: list[str],
    model: str,
    n: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    seed: int,
) -> list[list[str]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = getattr(torch, cuda_dtype_name()) if device == "cuda" else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    lm = AutoModelForCausalLM.from_pretrained(model, torch_dtype=dtype, trust_remote_code=True).to(device)
    lm.eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    grouped: list[list[str]] = []
    for prompt in prompts:
        encoded = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            generated = lm.generate(
                **encoded,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
                num_return_sequences=n,
                pad_token_id=tokenizer.pad_token_id,
            )
        prompt_len = encoded["input_ids"].shape[-1]
        texts = [tokenizer.decode(seq[prompt_len:], skip_special_tokens=True) for seq in generated]
        grouped.append(texts)
    return grouped


def run_eval(
    rows: list[dict],
    model: str,
    model_tag: str,
    out_path: Path,
    n_samples: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    seed: int,
    template: str,
    backend: str,
    gpu_memory_utilization: float = 0.85,
) -> None:
    done = load_done_ids(out_path)
    pending = [row for row in rows if row["unique_id"] not in done]
    if not pending:
        return
    prompts = [render_prompt(row["problem"], template) for row in pending]
    if backend == "vllm":
        llm = load_vllm(model, seed, gpu_memory_utilization=gpu_memory_utilization)
        params = vllm_params(n_samples, temperature, top_p, max_new_tokens, seed)
        completions = (generate_vllm_one(llm, prompt, params) for prompt in prompts)
    elif backend == "transformers":
        completions = generate_transformers(prompts, model, n_samples, temperature, top_p, max_new_tokens, seed)
    else:
        raise ValueError(f"unknown backend {backend!r}")
    # One jsonl row per problem, written as soon as that problem finishes, so a
    # dropped runtime can resume from the last completed id.
    for index, (row, samples) in enumerate(zip(pending, completions), start=1):
        graded = grade_samples(samples, row["answer"])
        append_record(
            out_path,
            {
                "unique_id": row["unique_id"],
                "level": row["level"],
                "subject": row["subject"],
                "problem": row["problem"],
                "answer": row["answer"],
                "model": model,
                "model_tag": model_tag,
                "template": template,
                "temperature": temperature,
                "top_p": top_p,
                "n_samples": n_samples,
                "seed": seed,
                "n_correct": sum(s["correct"] for s in graded),
                "samples": graded,
            },
        )
        print(f"[{index}/{len(pending)}] {row['unique_id']} correct={sum(s['correct'] for s in graded)}/{n_samples}", flush=True)
