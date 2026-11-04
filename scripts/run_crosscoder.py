#!/usr/bin/env python3
"""Layer-14 sparse crosscoder for Base vs Instruct on the saved MATH-500 rollouts.

Runs on the Colab GPU. Selects the frontier and collapsed problems from the
two jsonl files, caches Layer-14 residual-stream pairs, and trains a TopK
crosscoder. Writes a small summary next to the jsonl files.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from col864_eval.partition import count_reflection_markers

LAYER = 14
D_MODEL = 1536
N_LATENTS = 16384
TOPK = 32
MAX_TOKENS = 400_000
MAX_LEN = 2048
STEPS = 1500
BATCH = 8192
LR = 1e-3
REFLECTION_CAP = 400
# Lindsey et al. 2024, section 2: reconstruction is the squared error summed
# over the residual stream, plus f_j times the sum of the two decoder norms.
# The note writes that second term with coefficient 1. A coefficient of 1e-3
# on an element-wise mean left a synthetic exclusive/shared pair unsplit.
L1_COEFF = 1.0


def delta_norm(dec_base: torch.Tensor, dec_rl: torch.Tensor) -> torch.Tensor:
    """Relative decoder norm in [0, 1]. 1 means the latent is Instruct-only."""
    base = dec_base.norm(dim=1)
    rl = dec_rl.norm(dim=1)
    return rl / (rl + base).clamp_min(1e-8)


@torch.no_grad()
def normalize_crosscoder_decoders(
    dec_base: torch.Tensor, dec_rl: torch.Tensor, eps: float = 1e-8
) -> None:
    """Joint unit norm: ||W_base||^2 + ||W_inst||^2 = 1 for each latent.

    Normalizing each decoder on its own forces both norms to 1, so
    delta_norm is 0.5 for every latent.
    """
    joint = torch.sqrt(
        dec_base.pow(2).sum(dim=1, keepdim=True)
        + dec_rl.pow(2).sum(dim=1, keepdim=True)
        + eps
    )
    dec_base.div_(joint)
    dec_rl.div_(joint)


def select_texts(base_path: Path, instruct_path: Path) -> list[dict]:
    base = _load(base_path)
    instruct = _load(instruct_path)
    frontier = []
    collapsed = []
    for uid, row in base.items():
        other = instruct[uid]
        if row["n_correct"] == 0 and other["n_correct"] > 0:
            frontier.append(uid)
        elif row["n_correct"] > 0 and other["n_correct"] == 0:
            collapsed.append(uid)
    chosen = set(frontier + collapsed)
    records = []
    for uid in frontier + collapsed:
        for source, store, role in (
            ("base", base, "frontier" if uid in frontier else "collapsed"),
            ("instruct", instruct, "frontier" if uid in frontier else "collapsed"),
        ):
            for sample in store[uid]["samples"]:
                records.append({"text": sample["text"], "source": source, "role": role, "unique_id": uid})
    extra = 0
    for uid, row in base.items():
        if uid in chosen or extra >= REFLECTION_CAP // 2:
            continue
        for sample in row["samples"]:
            if count_reflection_markers(sample["text"])["any"]:
                records.append({"text": sample["text"], "source": "base", "role": "reflection", "unique_id": uid})
                extra += 1
                break
    extra = 0
    for uid, row in instruct.items():
        if uid in chosen or extra >= REFLECTION_CAP // 2:
            continue
        for sample in row["samples"]:
            if count_reflection_markers(sample["text"])["any"]:
                records.append({"text": sample["text"], "source": "instruct", "role": "reflection", "unique_id": uid})
                extra += 1
                break
    print(
        f"sequences={len(records)} frontier={len(frontier)} collapsed={len(collapsed)}",
        flush=True,
    )
    return records


def _load(path: Path) -> dict:
    rows = {}
    with path.open() as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[row["unique_id"]] = row
    return rows


def cache_layer(model_name: str, texts: list[str], device: str) -> list[torch.Tensor]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(device)
    model.eval()
    kept = []
    kept_count = 0
    per_text = max(1, MAX_TOKENS // max(len(texts), 1))
    with torch.inference_mode():
        for text in texts:
            encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LEN)
            encoded = {key: value.to(device) for key, value in encoded.items()}
            hidden = model(**encoded, output_hidden_states=True).hidden_states
            # hidden_states[0] is the embedding; index LAYER + 1 is the output of that block.
            layer = hidden[LAYER + 1][0].float().cpu()
            if layer.shape[-1] != D_MODEL:
                raise RuntimeError(f"expected d_model {D_MODEL}, got {layer.shape[-1]}")
            take = min(per_text, layer.shape[0], MAX_TOKENS - kept_count)
            if take <= 0:
                break
            kept.append(layer[:take].contiguous())
            kept_count += take
            if len(kept) % 50 == 0:
                print(f"cache {model_name} texts={len(kept)} tokens={kept_count}", flush=True)
    del model
    torch.cuda.empty_cache()
    print(f"cached {model_name} texts={len(kept)} tokens={kept_count}", flush=True)
    return kept


def train(base_acts: torch.Tensor, rl_acts: torch.Tensor, device: str) -> dict:
    base_mean, base_std = base_acts.mean(0), base_acts.std(0).clamp_min(1e-4)
    rl_mean, rl_std = rl_acts.mean(0), rl_acts.std(0).clamp_min(1e-4)
    count = min(base_acts.shape[0], rl_acts.shape[0], MAX_TOKENS)
    base_acts = ((base_acts[:count] - base_mean) / base_std).to(device)
    rl_acts = ((rl_acts[:count] - rl_mean) / rl_std).to(device)

    dec_base = torch.nn.Parameter(torch.randn(N_LATENTS, D_MODEL, device=device) * 0.01)
    dec_rl = torch.nn.Parameter(torch.randn(N_LATENTS, D_MODEL, device=device) * 0.01)
    enc_base = torch.nn.Parameter(dec_base.detach().clone())
    enc_rl = torch.nn.Parameter(dec_rl.detach().clone())
    bias = torch.nn.Parameter(torch.zeros(N_LATENTS, device=device))
    opt = torch.optim.Adam((dec_base, dec_rl, enc_base, enc_rl, bias), lr=LR)
    normalize_crosscoder_decoders(dec_base, dec_rl)
    losses = []
    for step in range(STEPS):
        pick = torch.randint(0, count, (BATCH,), device=device)
        b = base_acts[pick]
        r = rl_acts[pick]
        pre = b @ enc_base.T + r @ enc_rl.T + bias
        values, index = torch.topk(pre, TOPK, dim=-1)
        features = torch.zeros_like(pre)
        features.scatter_(1, index, values.clamp_min(0))
        recon_b = features @ dec_base
        recon_r = features @ dec_rl
        mse = (recon_b - b).pow(2).sum(dim=-1).mean() + (recon_r - r).pow(2).sum(dim=-1).mean()
        dec_norm_b = dec_base.norm(dim=1)
        dec_norm_r = dec_rl.norm(dim=1)
        penalty = (features * (dec_norm_b + dec_norm_r)).sum(dim=-1).mean()
        loss = mse + L1_COEFF * penalty
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        normalize_crosscoder_decoders(dec_base, dec_rl)
        if step % 100 == 0 or step + 1 == STEPS:
            print(
                f"crosscoder step={step} loss={loss.item():.5f} "
                f"mse={mse.item():.5f} penalty={penalty.item():.5f}",
                flush=True,
            )
            losses.append(loss.item())
    with torch.no_grad():
        scores = delta_norm(dec_base, dec_rl).detach().float().cpu()
        fired = torch.zeros(N_LATENTS, device=device)
        for start in range(0, count, BATCH):
            b = base_acts[start : start + BATCH]
            r = rl_acts[start : start + BATCH]
            pre = b @ enc_base.T + r @ enc_rl.T + bias
            _, index = torch.topk(pre, min(TOPK, N_LATENTS), dim=-1)
            fired.scatter_add_(
                0, index.reshape(-1), torch.ones(index.numel(), device=device)
            )
    return {
        "scores": scores,
        "final_loss": losses[-1],
        "tokens": count,
        "alive": int((fired > 0).sum().item()),
        "alive_scores": scores[fired.cpu() > 0],
    }


def summarize(scores: torch.Tensor) -> dict:
    bins = torch.linspace(0, 1, 21)
    if scores.numel() == 0:
        return {
            "layer": LAYER,
            "n_latents": N_LATENTS,
            "topk": TOPK,
            "steps": STEPS,
            "final_loss": None,
            "tokens": None,
            "mean_delta": None,
            "frac_base_only": 0.0,
            "frac_shared": 0.0,
            "frac_instruct_only": 0.0,
            "histogram_edges": [float(x) for x in bins],
            "histogram_counts": [0] * 20,
            "decoder_norm": "joint",
            "l1_coeff": L1_COEFF,
        }
    hist = torch.histogram(scores, bins=bins)
    return {
        "layer": LAYER,
        "n_latents": N_LATENTS,
        "topk": TOPK,
        "steps": STEPS,
        "final_loss": None,
        "tokens": None,
        "mean_delta": float(scores.mean()),
        "frac_base_only": float((scores < 0.2).float().mean()),
        "frac_shared": float(((scores >= 0.4) & (scores <= 0.6)).float().mean()),
        "frac_instruct_only": float((scores > 0.8).float().mean()),
        "histogram_edges": [float(x) for x in bins],
        "histogram_counts": [int(x) for x in hist.hist],
        "decoder_norm": "joint",
        "l1_coeff": L1_COEFF,
    }


def _paired_acts(texts: list[str], device: str, cache_path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    if cache_path.exists():
        blob = torch.load(cache_path, map_location="cpu")
        print(f"loaded activation cache {cache_path}", flush=True)
        return blob["base"], blob["rl"]
    base_list = cache_layer("Qwen/Qwen2.5-Math-1.5B", texts, device)
    rl_list = cache_layer("Qwen/Qwen2.5-Math-1.5B-Instruct", texts, device)
    paired_base, paired_rl = [], []
    for base, rl in zip(base_list, rl_list):
        count = min(base.shape[0], rl.shape[0])
        if count == 0:
            continue
        paired_base.append(base[:count])
        paired_rl.append(rl[:count])
    base_acts = torch.cat(paired_base, dim=0)
    rl_acts = torch.cat(paired_rl, dim=0)
    try:
        torch.save({"base": base_acts, "rl": rl_acts}, cache_path)
        print(f"saved activation cache tokens={base_acts.shape[0]}", flush=True)
    except Exception as exc:
        print(f"activation cache not saved: {exc}", flush=True)
    return base_acts, rl_acts


def main() -> None:
    base_path = Path(sys.argv[1])
    instruct_path = Path(sys.argv[2])
    out_path = Path(sys.argv[3])
    try:
        _main(base_path, instruct_path, out_path)
    except Exception:
        import traceback

        text = traceback.format_exc()
        print(text, flush=True)
        error_path = out_path.with_name("crosscoder_error.txt")
        error_path.parent.mkdir(parents=True, exist_ok=True)
        error_path.write_text(text)
        raise


def _main(base_path: Path, instruct_path: Path, out_path: Path) -> None:
    device = "cuda"
    records = select_texts(base_path, instruct_path)
    texts = [record["text"] for record in records]
    base_acts, rl_acts = _paired_acts(texts, device, out_path.with_name("layer14_acts.pt"))
    trained = train(base_acts, rl_acts, device)
    summary = summarize(trained["scores"])
    alive_summary = summarize(trained["alive_scores"])
    summary["final_loss"] = trained["final_loss"]
    summary["tokens"] = trained["tokens"]
    summary["n_sequences"] = len(records)
    summary["n_alive"] = trained["alive"]
    summary["alive_mean_delta"] = alive_summary["mean_delta"]
    summary["alive_frac_base_only"] = alive_summary["frac_base_only"]
    summary["alive_frac_shared"] = alive_summary["frac_shared"]
    summary["alive_frac_instruct_only"] = alive_summary["frac_instruct_only"]
    summary["alive_histogram_counts"] = alive_summary["histogram_counts"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    trained["scores"].numpy().tofile(out_path.with_suffix(".f32"))
    print("CROSSCODER_OK", flush=True)


if __name__ == "__main__":
    main()
