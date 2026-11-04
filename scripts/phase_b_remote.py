#!/usr/bin/env python3
"""Phase B on one Colab A100. Run from the VM, with the project at ROOT.

Stages, each in its own process so the GPU is released between them:
  train-edge, train-uniform, boundary, probe, drift, all

Checkpoints are copied to /content/drive/MyDrive/col864 when Drive is mounted.
Boundary eval writes only counts plus one correct completion, not all 1024 texts.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT_DEFAULT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DEFAULT))
BASE = "Qwen/Qwen2.5-Math-1.5B"
INSTRUCT = "Qwen/Qwen2.5-Math-1.5B-Instruct"
DRIVE_ROOT = Path("/content/drive/MyDrive/col864")
N_BOUNDARY = 1024
CHUNK = 64


def _root() -> Path:
    return Path(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else ROOT_DEFAULT


def _mark(root: Path, name: str) -> Path:
    path = root / "results" / "stages" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _tar_model(src: Path, dest: Path, name: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest, "w") as archive:
        for path in src.rglob("*"):
            relative = path.relative_to(src)
            if any(part.startswith("checkpoint-") for part in relative.parts) or relative.parts[:1] == ("runs",):
                continue
            if path.is_file():
                archive.add(path, arcname=str(Path(name) / relative))
    print(f"TARBALL_OK {dest} bytes={dest.stat().st_size}", flush=True)


def persist_checkpoint(src: Path, name: str) -> None:
    if Path("/content/drive/MyDrive").is_dir():
        dest = DRIVE_ROOT / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src, dest)
        print(f"DRIVE_OK {dest}", flush=True)
        return
    print("DRIVE_MISSING", flush=True)
    _tar_model(src, src.parent / "results" / f"{name}.tar", name)


def _train(root: Path, data: Path, ckpt: Path) -> None:
    cmd = [sys.executable, str(root / "scripts" / "run_grpo.py"), str(root), "train", str(data), str(ckpt), "grpo"]
    subprocess.check_call(cmd)


def stage_train_edge(root: Path) -> None:
    ckpt = root / "grpo_edge_v2"
    _train(root, root / "results" / "edge_train_v2.jsonl", ckpt)
    persist_checkpoint(ckpt, "grpo_edge_v2")
    print("STAGE_EDGE_TRAIN_DONE", flush=True)


def stage_train_uniform(root: Path) -> None:
    ckpt = root / "grpo_uniform_v2"
    _train(root, root / "results" / "uniform_train_v2.jsonl", ckpt)
    persist_checkpoint(ckpt, "grpo_uniform_v2")
    print("STAGE_UNIFORM_TRAIN_DONE", flush=True)


def _load_boundary_rows(root: Path) -> list[dict]:
    from col864_eval.data import load_math500

    wanted = set(json.loads((root / "results" / "boundary_ids.json").read_text()))
    rows = [row for row in load_math500(root / "data" / "math500_test.jsonl") if row["unique_id"] in wanted]
    missing = wanted - {row["unique_id"] for row in rows}
    if missing:
        raise RuntimeError(f"boundary ids missing from MATH-500: {sorted(missing)[:5]}")
    return rows


def stage_boundary(root: Path, model: str, tag: str, out_name: str) -> None:
    """N=1024 in chunks of 64. Seeds differ per chunk so the draws are not copies."""
    import gc

    import torch
    from vllm import SamplingParams

    from col864_eval.generate import STOP_TOKENS, append_record, load_done_ids, load_vllm
    from col864_eval.grade import grade_completion
    from col864_eval.prompts import render_prompt

    rows = _load_boundary_rows(root)
    out_path = root / "results" / out_name
    done = load_done_ids(out_path)
    pending = [row for row in rows if row["unique_id"] not in done]
    print(f"BOUNDARY {tag} pending={len(pending)}/{len(rows)}", flush=True)
    if not pending:
        print(f"BOUNDARY_DONE {tag}", flush=True)
        return
    llm = load_vllm(model, seed=0, gpu_memory_utilization=0.90)
    n_chunks = N_BOUNDARY // CHUNK
    for index, row in enumerate(pending, start=1):
        prompt = render_prompt(row["problem"])
        correct = 0
        first = None
        for chunk in range(n_chunks):
            params = SamplingParams(
                n=CHUNK,
                temperature=0.7,
                top_p=0.95,
                max_tokens=3072,
                seed=chunk,
                stop=STOP_TOKENS,
            )
            outputs = llm.generate([prompt], params)
            for choice in outputs[0].outputs:
                ok, _pred = grade_completion(choice.text, row["answer"])
                correct += int(ok)
                if ok and first is None:
                    first = choice.text[:4000]
        append_record(
            out_path,
            {
                "unique_id": row["unique_id"],
                "model_tag": tag,
                "n_samples": N_BOUNDARY,
                "n_correct": correct,
                "first_correct": first,
            },
        )
        print(f"[{index}/{len(pending)}] {tag} {row['unique_id']} correct={correct}/{N_BOUNDARY}", flush=True)
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    print(f"BOUNDARY_DONE {tag}", flush=True)


def _rouge_l(hypothesis: str, reference: str) -> float:
    hyp = hypothesis.split()
    ref = reference.split()
    if not hyp or not ref:
        return 0.0
    hyp = hyp[:400]
    ref = ref[:400]
    prev = [0] * (len(ref) + 1)
    for token in hyp:
        curr = [0]
        for j, ref_token in enumerate(ref, start=1):
            if token == ref_token:
                curr.append(prev[j - 1] + 1)
            else:
                curr.append(max(prev[j], curr[-1]))
        prev = curr
    return prev[-1] / len(ref)


def _norm_text(text: str) -> str:
    return " ".join(text.split())


def stage_probe(root: Path) -> None:
    """Base model, greedy. Continuation of the raw problem, then an answer attempt."""
    import gc

    import torch
    from vllm import SamplingParams

    from col864_eval.data import load_math500
    from col864_eval.generate import STOP_TOKENS, load_vllm
    from col864_eval.grade import grade_completion
    from col864_eval.prompts import render_prompt

    rows = load_math500(root / "data" / "math500_test.jsonl")
    out_path = root / "results" / "contamination_probe.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["unique_id"])
    pending = [row for row in rows if row["unique_id"] not in done]
    print(f"PROBE pending={len(pending)}/{len(rows)}", flush=True)
    if not pending:
        print("PROBE_DONE", flush=True)
        return
    llm = load_vllm(BASE, seed=0, gpu_memory_utilization=0.90)
    greedy = SamplingParams(n=1, temperature=0.0, top_p=1.0, max_tokens=256, seed=0, stop=STOP_TOKENS)
    answer_params = SamplingParams(n=1, temperature=0.0, top_p=1.0, max_tokens=1024, seed=0, stop=STOP_TOKENS)
    fractions = (0.4, 0.6, 0.8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(pending), 16):
        chunk = pending[start : start + 16]
        records = []
        for row in chunk:
            problem = row["problem"]
            record = {"unique_id": row["unique_id"], "answer": row["answer"]}
            for fraction in fractions:
                cut = max(1, int(len(problem) * fraction))
                prefix, tail = problem[:cut], problem[cut:]
                record[f"p{int(fraction * 100)}"] = {"prefix_chars": cut, "tail_chars": len(tail)}
            records.append(record)
        for fraction in fractions:
            key = f"p{int(fraction * 100)}"
            prefixes = []
            answer_prompts = []
            for row in chunk:
                cut = max(1, int(len(row["problem"]) * fraction))
                prefixes.append(row["problem"][:cut])
                answer_prompts.append(render_prompt(row["problem"][:cut]))
            continuations = llm.generate(prefixes, greedy)
            answers = llm.generate(answer_prompts, answer_params)
            for record, row, cont, ans in zip(records, chunk, continuations, answers):
                cut = max(1, int(len(row["problem"]) * fraction))
                tail = row["problem"][cut:]
                text = cont.outputs[0].text
                answer_text = ans.outputs[0].text
                ok, pred = grade_completion(answer_text, row["answer"])
                record[key].update(
                    {
                        "rouge_l": _rouge_l(text, tail),
                        "exact": _norm_text(text) == _norm_text(tail) and bool(tail),
                        "answer_correct": ok,
                        "answer_pred": pred,
                    }
                )
        with out_path.open("a") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"probe {min(start + 16, len(pending))}/{len(pending)}", flush=True)
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    print("PROBE_DONE", flush=True)


def stage_drift(root: Path) -> None:
    import torch
    from transformers import AutoModelForCausalLM

    rows = []
    for tag, ckpt in (("edge", root / "grpo_edge_v2"), ("uniform", root / "grpo_uniform_v2")):
        if not ckpt.exists():
            print(f"DRIFT_SKIP {tag} missing checkpoint", flush=True)
            continue
        base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
        tuned = AutoModelForCausalLM.from_pretrained(str(ckpt), torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
        base_sd = base.state_dict()
        tuned_sd = tuned.state_dict()
        diff2 = torch.zeros((), dtype=torch.float64)
        base2 = torch.zeros((), dtype=torch.float64)
        layers: dict[str, list[torch.Tensor]] = {}
        for key, base_weight in base_sd.items():
            tuned_weight = tuned_sd.get(key)
            if tuned_weight is None or tuned_weight.shape != base_weight.shape:
                continue
            base_f = base_weight.detach().float().cpu()
            tuned_f = tuned_weight.detach().float().cpu()
            this_diff = (tuned_f - base_f).pow(2).sum()
            this_base = base_f.pow(2).sum()
            diff2 += this_diff
            base2 += this_base
            layer = "other"
            for part in key.split("."):
                if part.isdigit():
                    layer = part
                    break
            bucket = layers.setdefault(layer, [torch.zeros((), dtype=torch.float64), torch.zeros((), dtype=torch.float64)])
            bucket[0] += this_diff
            bucket[1] += this_base
        relative = float(torch.sqrt(diff2 / base2)) if float(base2) > 0 else None
        layer_rows = []
        for layer, (d2, b2) in layers.items():
            layer_rows.append({"layer": layer, "relative_l2": float(torch.sqrt(d2 / b2)) if float(b2) > 0 else None})
        layer_rows.sort(key=lambda item: int(item["layer"]) if str(item["layer"]).isdigit() else 10**9)
        rows.append({"tag": tag, "relative_l2": relative, "layers": layer_rows})
        print(f"DRIFT {tag} relative_l2={relative}", flush=True)
        del base, tuned, base_sd, tuned_sd
    out = root / "results" / "weight_drift.json"
    out.write_text(json.dumps(rows, indent=2))
    print("DRIFT_DONE", flush=True)


def _run_child(root: Path, stage: str, extra: list[str]) -> None:
    marker = _mark(root, stage)
    if marker.exists():
        print(f"SKIP {stage}", flush=True)
        return
    cmd = [sys.executable, str(Path(__file__).resolve()), str(root), stage, *extra]
    subprocess.check_call(cmd)
    marker.write_text("ok\n")


def stage_all(root: Path) -> None:
    _run_child(root, "train-edge", [])
    _run_child(root, "train-uniform", [])
    jobs = [
        ("boundary-base", [BASE, "base", "boundary_base.jsonl"]),
        ("boundary-instruct", [INSTRUCT, "instruct", "boundary_instruct.jsonl"]),
        ("boundary-edge", [str(root / "grpo_edge_v2"), "edge", "boundary_edge.jsonl"]),
        ("boundary-uniform", [str(root / "grpo_uniform_v2"), "uniform", "boundary_uniform.jsonl"]),
    ]
    for name, extra in jobs:
        _run_child(root, name, extra)
    _run_child(root, "probe", [])
    _run_child(root, "drift", [])
    print("PHASE_B_DONE", flush=True)


def main() -> None:
    root = Path(sys.argv[1])
    stage = sys.argv[2] if len(sys.argv) > 2 else "all"
    try:
        if stage == "all":
            stage_all(root)
        elif stage == "train-edge":
            stage_train_edge(root)
        elif stage == "train-uniform":
            stage_train_uniform(root)
        elif stage.startswith("boundary"):
            stage_boundary(root, sys.argv[3], sys.argv[4], sys.argv[5])
        elif stage == "probe":
            stage_probe(root)
        elif stage == "drift":
            stage_drift(root)
        else:
            raise RuntimeError(f"unknown stage {stage}")
    except Exception:
        import traceback

        text = traceback.format_exc()
        print(text, flush=True)
        error = root / "results" / "phase_b_error.txt"
        error.parent.mkdir(parents=True, exist_ok=True)
        error.write_text(text)
        raise


if __name__ == "__main__":
    main()
