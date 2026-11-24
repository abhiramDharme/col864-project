#!/usr/bin/env python3
"""Phase F Mechanistic Interpretability Suite.

Causally localizes what triggers loop-closure vs. code-switching vs. format-unmasking
at the token, attention-head, layer-component, neuron, and activation-vector levels.

Subcommands:
  qwen-core <root>                 Run Mech-1..5 on Base vs Edge-gold / boxed_only / boxed_nocode (~35 min)
  qwen-arm  <root> <ckpt> <tag>    Run Mech-1,2,4 comparison for a newly trained Qwen arm (~5 min)
  gemma-it  <root> <ckpt> <tag>    Run Mech-2,4 format-unmasking circuit analysis on Gemma-4-E2B-it (~8 min)
"""
from __future__ import annotations

import gc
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
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

for bin_dir in Path("/scratch/cse/dual/cs5221139/envs/col864").glob("lib/python*/site-packages/nvidia/*/bin"):
    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")

import torch
import torch.nn.functional as F

from col864_eval.grade import extract_boxed, grade_completion  # noqa: E402
from scripts.phase_f_research import (  # noqa: E402
    eval_model,
    has_code,
    is_loop,
    load_causal,
    load_problems,
    render_prompt,
    resolve_repo,
    text_decoder,
)


def find_token_loop(comp_ids: list[int], min_p: int = 8, max_p: int = 96) -> tuple[int, int] | None:
    """Return (t_onset, period) where comp_ids[t_onset:t_onset+period] repeats comp_ids[t_onset-period:t_onset]."""
    n = len(comp_ids)
    # 1) Exact periodic repeat scan (earliest onset)
    best = None
    for t in range(min_p, min(n - min_p, 700)):
        for p in range(min_p, min(max_p, t + 1, n - t + 1)):
            if comp_ids[t : t + p] == comp_ids[t - p : t]:
                # Require at least half of another repeat to avoid accidental short matches
                extra = min(p // 2, n - (t + p))
                if extra >= 4 and comp_ids[t + p : t + p + extra] == comp_ids[t : t + extra]:
                    best = (t, p)
                    break
        if best is not None:
            return best
    # 2) Fallback: earliest 8-token n-gram that repeats >= 3 times
    span = 8
    seen: dict[tuple[int, ...], list[int]] = {}
    for i in range(0, min(n - span, 750)):
        key = tuple(comp_ids[i : i + span])
        seen.setdefault(key, []).append(i)
        if len(seen[key]) >= 3:
            t0, t1 = seen[key][0], seen[key][1]
            p = t1 - t0
            if p >= 6:
                return (t1, p)
    return None


def build_qwen_probe_sets(root: Path, tok, n_loop: int = 32, n_code: int = 40):
    """Build exact loop-onset sequences and token-0 code-trigger prompts from existing Base eval."""
    prob_map = {r["unique_id"]: r for r in load_problems(root, "math500")}
    base_rows = [
        json.loads(l)
        for l in (root / "results" / "phase_e_eval_qwen_base_math500.jsonl").read_text().splitlines()
        if l.strip()
    ]
    # Also scan base.jsonl if we want extra looping sequences
    loop_items = []
    seen_uids = set()
    for r in base_rows:
        uid = r["unique_id"]
        if uid not in prob_map:
            continue
        prompt = render_prompt(prob_map[uid]["problem"], "qwen")
        p_ids = tok.encode(prompt, add_special_tokens=False)
        for s in r["samples"]:
            if not s.get("is_loop") or "text" not in s or s.get("has_code"):
                continue
            c_ids = tok.encode(s["text"], add_special_tokens=False)
            found = find_token_loop(c_ids)
            if found is None:
                continue
            t_onset, period = found
            # Keep through 2.5 periods past onset (capped at 768 total tokens for speed/VRAM)
            end_c = min(len(c_ids), t_onset + min(2 * period + 16, 160))
            max_c = max(t_onset + period + 4, 768 - len(p_ids))
            end_c = min(end_c, max_c)
            if end_c <= t_onset + 6:
                continue
            full_ids = p_ids + c_ids[:end_c]
            # Pick 4 exact repeat probe positions (predicting token at pos+1 from logits[pos])
            # Specifically: loop_onset, loop_onset+2, loop_onset+period, loop_onset+period+2
            cand_c = [t_onset, t_onset + 2, t_onset + period // 2, t_onset + period]
            probe_pos = []
            repeat_toks = []
            for tc in cand_c:
                if 1 <= tc < end_c:
                    probe_pos.append(len(p_ids) + tc - 1)  # logits at pos predict full_ids[pos+1]
                    repeat_toks.append(c_ids[tc])
            if not probe_pos:
                continue
            loop_items.append(
                {
                    "unique_id": uid,
                    "prompt_len": len(p_ids),
                    "t_onset": t_onset,
                    "period": period,
                    "full_ids": full_ids,
                    "probe_pos": probe_pos,
                    "repeat_toks": repeat_toks,
                }
            )
            seen_uids.add(uid)
            break
        if len(loop_items) >= n_loop:
            break

    # Supplement from Phase A base.jsonl if < n_loop
    p_base_full = root / "results" / "base.jsonl"
    if len(loop_items) < n_loop and p_base_full.exists():
        for line in p_base_full.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            uid = str(r["unique_id"])
            if uid in seen_uids or uid not in prob_map:
                continue
            prompt = render_prompt(prob_map[uid]["problem"], "qwen")
            p_ids = tok.encode(prompt, add_special_tokens=False)
            for s in r.get("samples", []):
                txt = s.get("text", "")
                if not txt or has_code(txt) or not is_loop(txt):
                    continue
                c_ids = tok.encode(txt, add_special_tokens=False)
                found = find_token_loop(c_ids)
                if found is None:
                    continue
                t_onset, period = found
                end_c = min(len(c_ids), t_onset + min(2 * period + 16, 160), max(t_onset + period + 4, 768 - len(p_ids)))
                if end_c <= t_onset + 6:
                    continue
                full_ids = p_ids + c_ids[:end_c]
                cand_c = [t_onset, t_onset + 2, t_onset + period // 2, t_onset + period]
                probe_pos = [len(p_ids) + tc - 1 for tc in cand_c if 1 <= tc < end_c]
                repeat_toks = [c_ids[tc] for tc in cand_c if 1 <= tc < end_c]
                if not probe_pos:
                    continue
                loop_items.append(
                    {
                        "unique_id": uid,
                        "prompt_len": len(p_ids),
                        "t_onset": t_onset,
                        "period": period,
                        "full_ids": full_ids,
                        "probe_pos": probe_pos,
                        "repeat_toks": repeat_toks,
                    }
                )
                seen_uids.add(uid)
                break
            if len(loop_items) >= n_loop:
                break

    # Code-trigger probes: real Base code trajectories sliced right BEFORE the first ``` fence token!
    # Qwen2.5-Math writes NL setup (~100-300 tokens) and then decides whether to open ```python (tok 73594).
    code_items = []
    fence_toks = Counter()
    seen_code_uids = set()
    for r in base_rows:
        uid = r["unique_id"]
        if uid not in prob_map or uid in seen_code_uids:
            continue
        prompt = render_prompt(prob_map[uid]["problem"], "qwen")
        p_ids = tok.encode(prompt, add_special_tokens=False)
        for s in r["samples"]:
            txt = s.get("text")
            if not txt or not s.get("has_code"):
                continue
            fidx = txt.find("```")
            if fidx < 0:
                continue
            pre_ids = tok.encode(txt[:fidx], add_special_tokens=False)
            post_ids = tok.encode(txt[fidx : fidx + 12], add_special_tokens=False)
            if not post_ids:
                continue
            # Keep prefix bounded for fast patching
            if len(p_ids) + len(pre_ids) > 768:
                continue
            fence_toks[post_ids[0]] += 1
            full_ids = p_ids + pre_ids
            code_items.append({"unique_id": uid, "full_ids": full_ids, "probe_pos": [len(full_ids) - 1]})
            seen_code_uids.add(uid)
            break
        if len(code_items) >= n_code:
            break

    code_tok0 = [t for t, _ in fence_toks.most_common(4)]
    for s_f in ("```", "```python", "\n```"):
        ids = tok.encode(s_f, add_special_tokens=False)
        if ids and ids[0] not in code_tok0:
            code_tok0.append(ids[0])
    nl_tok0 = []
    for s_nl in ("We", "Now", "Thus", "Therefore", "Next", "Since", "The", "Let", "To", "So", "First", "Here"):
        ids = tok.encode(s_nl, add_special_tokens=False)
        if ids and ids[0] not in code_tok0 and ids[0] not in nl_tok0:
            nl_tok0.append(ids[0])

    # Exit token IDs: EOS + im_end + boxed tokens
    exit_ids = set()
    if tok.eos_token_id is not None:
        exit_ids.add(int(tok.eos_token_id))
    for s_tok in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(s_tok)
        if isinstance(tid, int) and tid >= 0:
            exit_ids.add(tid)
    eos_only_ids = sorted(exit_ids)
    box_ids = set()
    for s_box in ("\\boxed", "boxed", "\\boxed{", " \\boxed"):
        ids = tok.encode(s_box, add_special_tokens=False)
        for tid in ids:
            dec = tok.decode([tid])
            if "box" in dec.lower():
                box_ids.add(tid)
    exit_all_ids = sorted(exit_ids | box_ids)
    print(
        f"PROBES n_loop={len(loop_items)} n_code={len(code_items)} "
        f"eos={eos_only_ids} box={sorted(box_ids)} code0={code_tok0} nl0={nl_tok0[:6]}",
        flush=True,
    )
    return loop_items, code_items, {
        "eos_ids": eos_only_ids,
        "box_ids": sorted(box_ids),
        "exit_ids": exit_all_ids,
        "code_tok0": code_tok0,
        "nl_tok0": nl_tok0,
    }


def compute_margin_loop(logits_row: torch.Tensor, exit_ids: list[int], rep_tok: int) -> torch.Tensor:
    exit_lse = torch.logsumexp(logits_row[exit_ids], dim=-1)
    return exit_lse - logits_row[rep_tok]


def compute_margin_code(logits_row: torch.Tensor, code_ids: list[int], nl_ids: list[int]) -> torch.Tensor:
    return torch.logsumexp(logits_row[code_ids], dim=-1) - torch.logsumexp(logits_row[nl_ids], dim=-1)


@torch.no_grad()
def mech1_temporal_profile(base_m, rl_m, loop_items, tok_sets, device="cuda"):
    """Token-by-token KL, repeat-suppression, and exit-promotion across behavioral phases."""
    eos_ids = tok_sets["eos_ids"]
    box_ids = tok_sets["box_ids"]
    exit_ids = tok_sets["exit_ids"]
    phases = {k: {"kl": [], "d_logp_rep": [], "d_logp_eos": [], "d_logp_box": [], "d_margin": []}
              for k in ("tok_0_3", "pre_loop", "loop_boundary", "loop_rep1", "loop_rep2_plus")}
    probe_margins_base = []
    probe_margins_rl = []
    probe_d_logp_rep = []
    probe_d_logp_exit = []
    probe_d_logp_eos = []
    probe_d_logp_box = []

    for it in loop_items:
        ids = torch.tensor([it["full_ids"]], device=device)
        lb = base_m(input_ids=ids).logits[0].float()
        lr = rl_m(input_ids=ids).logits[0].float()
        lpb = F.log_softmax(lb, dim=-1)
        lpr = F.log_softmax(lr, dim=-1)
        pr = lpr.exp()
        kl_t = (pr * (lpr - lpb)).sum(dim=-1)  # [T]

        plen = it["prompt_len"]
        ton = it["t_onset"]
        per = it["period"]
        T = ids.shape[1]

        for tc in range(0, T - plen):
            pos = plen + tc - 1
            if pos < 0 or pos >= T - 1:
                continue
            nxt = it["full_ids"][pos + 1]
            if tc < 4:
                ph = "tok_0_3"
            elif tc < ton:
                ph = "pre_loop"
            elif tc < ton + 5:
                ph = "loop_boundary"
            elif tc < ton + per:
                ph = "loop_rep1"
            else:
                ph = "loop_rep2_plus"
            phases[ph]["kl"].append(float(kl_t[pos]))
            phases[ph]["d_logp_rep"].append(float(lpr[pos, nxt] - lpb[pos, nxt]))
            lp_eos_b = float(torch.logsumexp(lpb[pos, eos_ids], dim=-1))
            lp_eos_r = float(torch.logsumexp(lpr[pos, eos_ids], dim=-1))
            phases[ph]["d_logp_eos"].append(lp_eos_r - lp_eos_b)
            if box_ids:
                lp_box_b = float(torch.logsumexp(lpb[pos, box_ids], dim=-1))
                lp_box_r = float(torch.logsumexp(lpr[pos, box_ids], dim=-1))
                phases[ph]["d_logp_box"].append(lp_box_r - lp_box_b)
            mb = float(compute_margin_loop(lb[pos], exit_ids, nxt))
            mr = float(compute_margin_loop(lr[pos], exit_ids, nxt))
            phases[ph]["d_margin"].append(mr - mb)

        for pos, rep in zip(it["probe_pos"], it["repeat_toks"]):
            mb = float(compute_margin_loop(lb[pos], exit_ids, rep))
            mr = float(compute_margin_loop(lr[pos], exit_ids, rep))
            probe_margins_base.append(mb)
            probe_margins_rl.append(mr)
            probe_d_logp_rep.append(float(lpr[pos, rep] - lpb[pos, rep]))
            probe_d_logp_exit.append(
                float(torch.logsumexp(lpr[pos, exit_ids], dim=-1) - torch.logsumexp(lpb[pos, exit_ids], dim=-1))
            )
            probe_d_logp_eos.append(
                float(torch.logsumexp(lpr[pos, eos_ids], dim=-1) - torch.logsumexp(lpb[pos, eos_ids], dim=-1))
            )
            if box_ids:
                probe_d_logp_box.append(
                    float(torch.logsumexp(lpr[pos, box_ids], dim=-1) - torch.logsumexp(lpb[pos, box_ids], dim=-1))
                )

    mean = lambda xs: round(sum(xs) / max(1, len(xs)), 5)
    summary = {
        "phases": {ph: {k: mean(v) for k, v in d.items()} for ph, d in phases.items()},
        "probe_summary": {
            "n_probes": len(probe_margins_base),
            "margin_base": mean(probe_margins_base),
            "margin_rl": mean(probe_margins_rl),
            "delta_margin": mean([r - b for r, b in zip(probe_margins_rl, probe_margins_base)]),
            "delta_logp_repeat_tok": mean(probe_d_logp_rep),
            "delta_logp_exit_all": mean(probe_d_logp_exit),
            "delta_logp_eos": mean(probe_d_logp_eos),
            "delta_logp_box": mean(probe_d_logp_box),
        },
    }
    return summary


@torch.no_grad()
def mech2_activation_patching(base_m, rl_m, items, task: str, tok_sets, device="cuda"):
    """Exact Layer x Component (MLP vs Attn) Denoising & Noising activation patching."""
    b_layers = text_decoder(base_m).layers
    r_layers = text_decoder(rl_m).layers
    n_layers = len(b_layers)

    def score_item(logits, it):
        vals = []
        if task == "loop":
            for pos, rep in zip(it["probe_pos"], it["repeat_toks"]):
                vals.append(compute_margin_loop(logits[0, pos].float(), tok_sets["exit_ids"], rep))
        else:
            pos = it["probe_pos"][0]
            vals.append(compute_margin_code(logits[0, pos].float(), tok_sets["code_tok0"], tok_sets["nl_tok0"]))
        return float(torch.stack(vals).mean())

    # Cache Base and RL per-layer Attn and MLP outputs per item (on CPU to keep VRAM tiny)
    base_scores = []
    rl_scores = []
    denoise = {"mlp": [0.0] * n_layers, "attn": [0.0] * n_layers}
    noise = {"mlp": [0.0] * n_layers, "attn": [0.0] * n_layers}
    band_defs = {
        "L0_3": list(range(0, min(4, n_layers))),
        "L4_11": list(range(4, min(12, n_layers))),
        "L12_17": list(range(12, min(18, n_layers))),
        "L18_20_yan": [l for l in (18, 19, 20) if l < n_layers],
        "L21_end": list(range(21, n_layers)),
        "all_part": list(range(n_layers)),
    }
    band_denoise = {part: {b: 0.0 for b in band_defs} for part in ("mlp", "attn")}

    for it in items:
        ids = torch.tensor([it["full_ids"]], device=device)
        b_cache = {"mlp": {}, "attn": {}}
        r_cache = {"mlp": {}, "attn": {}}

        def make_saver(store, key, layer_idx):
            def hook(mod, inp, out):
                t = out[0] if isinstance(out, tuple) else out
                store[key][layer_idx] = t.detach().cpu()
            return hook

        hooks = []
        for l in range(n_layers):
            hooks.append(b_layers[l].mlp.register_forward_hook(make_saver(b_cache, "mlp", l)))
            hooks.append(b_layers[l].self_attn.register_forward_hook(make_saver(b_cache, "attn", l)))
        b_logits = base_m(input_ids=ids).logits
        for h in hooks:
            h.remove()
        bs = score_item(b_logits, it)
        base_scores.append(bs)

        hooks = []
        for l in range(n_layers):
            hooks.append(r_layers[l].mlp.register_forward_hook(make_saver(r_cache, "mlp", l)))
            hooks.append(r_layers[l].self_attn.register_forward_hook(make_saver(r_cache, "attn", l)))
        r_logits = rl_m(input_ids=ids).logits
        for h in hooks:
            h.remove()
        rs = score_item(r_logits, it)
        rl_scores.append(rs)

        def make_patcher(src_tensor):
            def hook(mod, inp, out):
                if isinstance(out, tuple):
                    t = out[0]
                    return (src_tensor.to(device=t.device, dtype=t.dtype),) + out[1:]
                return src_tensor.to(device=out.device, dtype=out.dtype)
            return hook

        # Single-layer denoising (patch RL -> Base) & noising (patch Base -> RL)
        for l in range(n_layers):
            for part in ("mlp", "attn"):
                mod_b = b_layers[l].mlp if part == "mlp" else b_layers[l].self_attn
                hb = mod_b.register_forward_hook(make_patcher(r_cache[part][l]))
                s_den = score_item(base_m(input_ids=ids).logits, it)
                hb.remove()
                denoise[part][l] += (s_den - bs)

                mod_r = r_layers[l].mlp if part == "mlp" else r_layers[l].self_attn
                hr = mod_r.register_forward_hook(make_patcher(b_cache[part][l]))
                s_noi = score_item(rl_m(input_ids=ids).logits, it)
                hr.remove()
                noise[part][l] += (rs - s_noi)

        # Band denoising
        for part in ("mlp", "attn"):
            for bname, blayers in band_defs.items():
                hs = []
                for l in blayers:
                    mod_b = b_layers[l].mlp if part == "mlp" else b_layers[l].self_attn
                    hs.append(mod_b.register_forward_hook(make_patcher(r_cache[part][l])))
                s_den = score_item(base_m(input_ids=ids).logits, it)
                for h in hs:
                    h.remove()
                band_denoise[part][bname] += (s_den - bs)

        del b_cache, r_cache

    n = max(1, len(items))
    mean_b = sum(base_scores) / n
    mean_r = sum(rl_scores) / n
    gap = mean_r - mean_b
    denom = gap if abs(gap) > 1e-6 else 1.0
    return {
        "task": task,
        "n_items": n,
        "mean_base": round(mean_b, 5),
        "mean_rl": round(mean_r, 5),
        "total_gap": round(gap, 5),
        "denoise_raw": {p: [round(x / n, 5) for x in v] for p, v in denoise.items()},
        "denoise_frac": {p: [round((x / n) / denom, 4) for x in v] for p, v in denoise.items()},
        "noise_raw": {p: [round(x / n, 5) for x in v] for p, v in noise.items()},
        "noise_frac": {p: [round((x / n) / denom, 4) for x in v] for p, v in noise.items()},
        "band_denoise_frac": {
            p: {b: round((val / n) / denom, 4) for b, val in d.items()} for p, d in band_denoise.items()
        },
    }


@torch.no_grad()
def mech3_induction_heads(base_path: str, rl_paths: dict[str, str], loop_items, device="cuda"):
    """Measure exact copy (t -> t-P) and induction (t -> t-P+1) attention across all layers x heads."""
    subset = loop_items[:20]

    def measure(path: str):
        m = load_causal(path, dtype_str="bfloat16", device=device, attn_impl="eager")
        m.eval()
        copy_sum = None
        ind_sum = None
        cnt = 0
        for it in subset:
            ids = torch.tensor([it["full_ids"]], device=device)
            out = m(input_ids=ids, output_attentions=True)
            attns = out.attentions  # tuple of L tensors [1, H, T, T]
            L = len(attns)
            H = attns[0].shape[1]
            if copy_sum is None:
                copy_sum = torch.zeros(L, H)
                ind_sum = torch.zeros(L, H)
            plen = it["prompt_len"]
            ton = it["t_onset"]
            per = it["period"]
            T = ids.shape[1]
            q_positions = list(range(plen + ton, min(T, plen + ton + 2 * per)))
            if not q_positions:
                continue
            for l in range(L):
                a = attns[l][0].float().cpu()  # [H, T, T]
                c_vals = []
                i_vals = []
                for q in q_positions:
                    if q - per >= 0:
                        c_vals.append(a[:, q, q - per])
                    if q - per + 1 >= 0 and q - per + 1 < q:
                        i_vals.append(a[:, q, q - per + 1])
                if c_vals:
                    copy_sum[l] += torch.stack(c_vals, dim=0).mean(dim=0)
                if i_vals:
                    ind_sum[l] += torch.stack(i_vals, dim=0).mean(dim=0)
            cnt += 1
        del m
        gc.collect()
        torch.cuda.empty_cache()
        return (copy_sum / max(1, cnt)), (ind_sum / max(1, cnt))

    base_copy, base_ind = measure(base_path)
    # Identify top-15 induction and top-15 copy heads in Base
    L, H = base_ind.shape
    flat_ind = sorted([(float(base_ind[l, h]), l, h) for l in range(L) for h in range(H)], reverse=True)[:15]
    flat_copy = sorted([(float(base_copy[l, h]), l, h) for l in range(L) for h in range(H)], reverse=True)[:15]

    res = {
        "n_seqs": len(subset),
        "n_layers": L,
        "n_heads": H,
        "base_mean_all_heads_ind": round(float(base_ind.mean()), 5),
        "base_mean_all_heads_copy": round(float(base_copy.mean()), 5),
        "top15_ind_heads": [{"layer": l, "head": h, "base": round(v, 5)} for v, l, h in flat_ind],
        "top15_copy_heads": [{"layer": l, "head": h, "base": round(v, 5)} for v, l, h in flat_copy],
        "arms": {},
    }
    for name, path in rl_paths.items():
        if not Path(path).exists():
            continue
        rc, ri = measure(path)
        ind_top_base = sum(float(base_ind[l, h]) for _, l, h in flat_ind) / len(flat_ind)
        ind_top_rl = sum(float(ri[l, h]) for _, l, h in flat_ind) / len(flat_ind)
        copy_top_base = sum(float(base_copy[l, h]) for _, l, h in flat_copy) / len(flat_copy)
        copy_top_rl = sum(float(rc[l, h]) for _, l, h in flat_copy) / len(flat_copy)
        res["arms"][name] = {
            "mean_all_ind": round(float(ri.mean()), 5),
            "mean_all_copy": round(float(rc.mean()), 5),
            "top15_ind_base": round(ind_top_base, 5),
            "top15_ind_rl": round(ind_top_rl, 5),
            "top15_ind_delta": round(ind_top_rl - ind_top_base, 5),
            "top15_copy_base": round(copy_top_base, 5),
            "top15_copy_rl": round(copy_top_rl, 5),
            "top15_copy_delta": round(copy_top_rl - copy_top_base, 5),
            "per_head_ind_top15": [
                {"layer": l, "head": h, "base": round(float(base_ind[l, h]), 5), "rl": round(float(ri[l, h]), 5)}
                for _, l, h in flat_ind
            ],
        }
    return res


def mech4_neuron_attribution(base_m, rl_m, items, task: str, tok, tok_sets, device="cuda"):
    """Exact 250k-neuron Gradient Attribution Patching + Direct Logit Attribution (Input vs Output)."""
    b_dec = text_decoder(base_m)
    r_dec = text_decoder(rl_m)
    b_layers = b_dec.layers
    r_layers = r_dec.layers
    n_layers = len(b_layers)
    widths = [int(b_layers[l].mlp.down_proj.in_features) for l in range(n_layers)]

    # Output unembedding + final norm
    head = base_m.get_output_embeddings()
    if head is None:
        head = b_dec.embed_tokens
    W_U = head.weight.detach().float()  # [V, d]
    norm_mod = getattr(b_dec, "norm", None)
    model_type = str(getattr(base_m.config, "model_type", ""))
    unit_offset = model_type.startswith(("gemma2", "gemma3", "gemma_2", "gemma_3")) or model_type == "gemma"
    norm_w = norm_mod.weight.detach().float() if (norm_mod is not None and hasattr(norm_mod, "weight")) else None
    norm_scale = (1.0 + norm_w) if (norm_w is not None and unit_offset) else (norm_w if norm_w is not None else 1.0)
    eps = float(getattr(norm_mod, "eps", getattr(norm_mod, "variance_epsilon", 1e-6))) if norm_mod is not None else 1e-6

    attr_sum = [torch.zeros(w, dtype=torch.float64) for w in widths]
    dla_in_sum = [torch.zeros(w, dtype=torch.float64) for w in widths]
    dla_out_sum = [torch.zeros(w, dtype=torch.float64) for w in widths]
    dla_cross_sum = [torch.zeros(w, dtype=torch.float64) for w in widths]
    dh_sum = [torch.zeros(w, dtype=torch.float64) for w in widths]
    h_base_sum = [torch.zeros(w, dtype=torch.float64) for w in widths]
    # Also accumulate mean MLP residual shift vectors (for Mech-5 activation steering!)
    d_model = b_layers[0].mlp.down_proj.out_features
    mlp_shift_sum = torch.zeros(n_layers, d_model, dtype=torch.float64)
    n_probes = 0

    # Freeze base_m params so backward() computes exact activation gradients with zero param-grad VRAM
    for p in base_m.parameters():
        p.requires_grad_(False)

    for it in items:
        ids = torch.tensor([it["full_ids"]], device=device)
        positions = it["probe_pos"]

        # 1) Cache RL hidden post-activations h_rl[l] and MLP outputs m_rl[l] at probe positions
        h_rl: dict[int, torch.Tensor] = {}
        m_rl: dict[int, torch.Tensor] = {}
        hooks = []
        for l in range(n_layers):
            def make_r_hook(li):
                def pre(mod, inp):
                    h_rl[li] = inp[0][0, positions].detach().float()  # [P, width]
                return pre
            def make_rm_hook(li):
                def post(mod, inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    m_rl[li] = t[0, positions].detach().float()  # [P, d_model]
                return post
            hooks.append(r_layers[l].mlp.down_proj.register_forward_pre_hook(make_r_hook(l)))
            hooks.append(r_layers[l].mlp.register_forward_hook(make_rm_hook(l)))
        with torch.no_grad():
            _ = rl_m(input_ids=ids)
        for h in hooks:
            h.remove()

        # 2) Run Base WITH grad enabled from embed_tokens so every layer's h_base[l] gets exact dM/dh
        h_base_full: dict[int, torch.Tensor] = {}
        m_base: dict[int, torch.Tensor] = {}
        final_pre_norm = {}
        hooks = []
        emb_mod = b_dec.embed_tokens
        hooks.append(emb_mod.register_forward_hook(lambda mod, inp, out: out.detach().requires_grad_(True)))
        for l in range(n_layers):
            def make_b_pre(li):
                def pre(mod, inp):
                    x = inp[0]
                    if not x.requires_grad:
                        x = x.requires_grad_(True)
                    x.retain_grad()
                    h_base_full[li] = x
                    return (x,) + inp[1:]
                return pre
            def make_bm_post(li):
                def post(mod, inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    m_base[li] = t[0, positions].detach().float()
                return post
            hooks.append(b_layers[l].mlp.down_proj.register_forward_pre_hook(make_b_pre(l)))
            hooks.append(b_layers[l].mlp.register_forward_hook(make_bm_post(l)))
        if norm_mod is not None:
            # Pre-hooks that return a value REPLACE the module input. Capture only.
            def capture_prenorm(mod, inp, _positions=positions, _store=final_pre_norm):
                _store["x"] = inp[0][0, _positions].detach().float()

            hooks.append(norm_mod.register_forward_pre_hook(capture_prenorm))

        logits = base_m(input_ids=ids).logits[0]  # [T, V]
        for h in hooks:
            h.remove()

        # Scalar objective summed over probe positions
        objs = []
        u_vecs = []
        for k_idx, pos in enumerate(positions):
            if task == "loop":
                rep = it["repeat_toks"][k_idx]
                objs.append(compute_margin_loop(logits[pos].float(), tok_sets["exit_ids"], rep))
                # Gradient of margin w.r.t. logits[pos]: softmax over exit_ids minus e_rep
                w_exit = F.softmax(logits[pos, tok_sets["exit_ids"]].detach().float(), dim=-1)
                u_logit = (w_exit[:, None] * W_U[tok_sets["exit_ids"]]).sum(dim=0) - W_U[rep]
            else:
                objs.append(compute_margin_code(logits[pos].float(), tok_sets["code_tok0"], tok_sets["nl_tok0"]))
                w_c = F.softmax(logits[pos, tok_sets["code_tok0"]].detach().float(), dim=-1)
                w_n = F.softmax(logits[pos, tok_sets["nl_tok0"]].detach().float(), dim=-1)
                u_logit = (w_c[:, None] * W_U[tok_sets["code_tok0"]]).sum(dim=0) - (w_n[:, None] * W_U[tok_sets["nl_tok0"]]).sum(dim=0)
            # Apply local RMSNorm Jacobian scale (diagonal approximation: norm_scale / rms)
            if "x" in final_pre_norm:
                xf = final_pre_norm["x"][k_idx]
                rms = torch.sqrt(xf.pow(2).mean() + eps)
                u_eff = u_logit * (norm_scale / rms)
            else:
                u_eff = u_logit
            u_vecs.append(u_eff)

        loss_obj = torch.stack(objs).sum()
        loss_obj.backward()
        U_mat = torch.stack(u_vecs, dim=0)  # [P, d_model]

        with torch.no_grad():
            for l in range(n_layers):
                hb = h_base_full[l][0, positions].detach().float()  # [P, width]
                gb = h_base_full[l].grad[0, positions].detach().float()  # [P, width]
                hr = h_rl[l]
                dh = hr - hb  # [P, width]

                # Gradient attribution patching
                attr_sum[l] += (dh * gb).sum(dim=0).double().cpu()
                dh_sum[l] += dh.sum(dim=0).double().cpu()
                h_base_sum[l] += hb.sum(dim=0).double().cpu()
                mlp_shift_sum[l] += (m_rl[l] - m_base[l]).sum(dim=0).double().cpu()

                # Direct Logit Attribution decomposed into Input (firing) vs Output (down_proj weight diff)
                wd_b = b_layers[l].mlp.down_proj.weight.detach().float()  # [d_model, width]
                wd_r = r_layers[l].mlp.down_proj.weight.detach().float()
                d_wd = wd_r - wd_b
                proj_b = U_mat @ wd_b     # [P, width]
                proj_dw = U_mat @ d_wd    # [P, width]
                dla_in_sum[l] += (dh * proj_b).sum(dim=0).double().cpu()
                dla_out_sum[l] += (hb * proj_dw).sum(dim=0).double().cpu()
                dla_cross_sum[l] += (dh * proj_dw).sum(dim=0).double().cpu()

        n_probes += len(positions)
        del h_base_full, h_rl, m_base, m_rl, logits
        base_m.zero_grad(set_to_none=True)

    P = max(1, n_probes)
    attr = [(t / P).float() for t in attr_sum]
    dla_in = [(t / P).float() for t in dla_in_sum]
    dla_out = [(t / P).float() for t in dla_out_sum]
    dla_cross = [(t / P).float() for t in dla_cross_sum]
    dla_tot = [dla_in[l] + dla_out[l] + dla_cross[l] for l in range(n_layers)]
    mlp_shift = (mlp_shift_sum / P).float()

    # Rank top neurons by positive causal attribution (helping exit / code) and by |Attr|
    flat_pos = sorted(
        [(float(attr[l][j]), l, j) for l in range(n_layers) for j in range(widths[l])],
        reverse=True,
    )
    flat_abs = sorted(
        [(abs(float(attr[l][j])), float(attr[l][j]), l, j) for l in range(n_layers) for j in range(widths[l])],
        reverse=True,
    )
    top256_pos = [(l, j) for _, l, j in flat_pos[:256]]
    top1024_abs = [(l, j) for _, _, l, j in flat_abs[:1024]]

    # Logit lens for top-25 positive causal neurons
    top_details = []
    with torch.no_grad():
        for val, l, j in flat_pos[:25]:
            wd_b = b_layers[l].mlp.down_proj.weight[:, j].detach().float()
            wd_r = r_layers[l].mlp.down_proj.weight[:, j].detach().float()
            direction = wd_r * norm_scale
            lg = W_U @ direction
            top_p = torch.topk(lg, 6).indices.tolist()
            top_s = torch.topk(-lg, 6).indices.tolist()
            top_details.append(
                {
                    "layer": l,
                    "neuron": j,
                    "attr": round(val, 6),
                    "dla_total": round(float(dla_tot[l][j]), 6),
                    "dla_input_firing": round(float(dla_in[l][j]), 6),
                    "dla_output_weight": round(float(dla_out[l][j]), 6),
                    "h_base": round(float(h_base_sum[l][j] / P), 4),
                    "dh": round(float(dh_sum[l][j] / P), 4),
                    "down_delta_norm": round(float((wd_r - wd_b).norm()), 5),
                    "promotes": [tok.decode([t]) for t in top_p],
                    "suppresses": [tok.decode([t]) for t in top_s],
                }
            )

    # Layer-level totals of Attr and DLA input vs output
    layer_summary = []
    for l in range(n_layers):
        layer_summary.append(
            {
                "layer": l,
                "mlp_width": widths[l],
                "attr_sum": round(float(attr[l].sum()), 5),
                "attr_abs_sum": round(float(attr[l].abs().sum()), 5),
                "dla_total": round(float(dla_tot[l].sum()), 5),
                "dla_input": round(float(dla_in[l].sum()), 5),
                "dla_output": round(float(dla_out[l].sum()), 5),
                "dla_cross": round(float(dla_cross[l].sum()), 5),
                "mlp_shift_norm": round(float(mlp_shift[l].norm()), 5),
            }
        )

    return {
        "task": task,
        "n_probes": n_probes,
        "global_totals": {
            "attr_sum": round(sum(float(t.sum()) for t in attr), 5),
            "dla_total": round(sum(float(t.sum()) for t in dla_tot), 5),
            "dla_input_firing": round(sum(float(t.sum()) for t in dla_in), 5),
            "dla_output_weight": round(sum(float(t.sum()) for t in dla_out), 5),
            "dla_cross": round(sum(float(t.sum()) for t in dla_cross), 5),
        },
        "layer_summary": layer_summary,
        "top25_neurons": top_details,
        "top256_pos": top256_pos,
        "top1024_abs": top1024_abs,
    }, mlp_shift


@torch.no_grad()
def collect_max_activating_contexts(rl_m, loop_items, top_neurons_list: list[tuple[int, int]], tok, device="cuda"):
    """Find the top-4 max-activating 12-token contexts for each target (layer, neuron) across looping sequences."""
    layers_needed = sorted({l for l, _ in top_neurons_list})
    by_layer: dict[int, list[int]] = {}
    for l, j in top_neurons_list:
        by_layer.setdefault(l, []).append(j)
    best: dict[tuple[int, int], list[tuple[float, str, str]]] = {k: [] for k in top_neurons_list}
    dec = text_decoder(rl_m).layers

    for it in loop_items[:24]:
        ids = torch.tensor([it["full_ids"]], device=device)
        acts: dict[int, torch.Tensor] = {}
        hooks = []
        for l in layers_needed:
            def make_h(li):
                def pre(mod, inp):
                    acts[li] = inp[0][0].detach().float().cpu()  # [T, width]
                return pre
            hooks.append(dec[l].mlp.down_proj.register_forward_pre_hook(make_h(l)))
        _ = rl_m(input_ids=ids)
        for h in hooks:
            h.remove()
        plen = it["prompt_len"]
        ton = it["t_onset"]
        fids = it["full_ids"]
        for l in layers_needed:
            A = acts[l]
            for j in by_layer[l]:
                col = A[plen:, j]
                if col.numel() == 0:
                    continue
                val, rel_idx = torch.max(col, dim=0)
                t_pos = plen + int(rel_idx)
                phase = "loop" if (t_pos - plen) >= ton else "pre_loop"
                ctx_ids = fids[max(plen, t_pos - 10) : min(len(fids), t_pos + 3)]
                ctx = tok.decode(ctx_ids)
                tok_str = tok.decode([fids[t_pos]])
                best[(l, j)].append((float(val), phase, f"{ctx}  <<<[{tok_str}]"))
        del acts

    out = {}
    for (l, j), rows in best.items():
        rows.sort(key=lambda x: -x[0])
        out[f"L{l}_N{j}"] = [
            {"act": round(v, 3), "phase": ph, "context": ctx} for v, ph, ctx in rows[:4]
        ]
    return out


@torch.no_grad()
def mech5_activation_steering(
    root: Path,
    base_path: str,
    edge_path: str,
    v_close: torch.Tensor,
    v_code: torch.Tensor,
    causal_layers: list[int],
    tok,
    device: str = "cuda",
):
    """Zero-training inference-time activation steering on 50 high-loop problems (N=4 = 200 rollouts/arm)."""
    hl_ids = set(json.loads((root / "data" / "high_loop_50_ids.json").read_text()))
    probs = [r for r in load_problems(root, "math500") if r["unique_id"] in hl_ids][:50]
    prompts = [render_prompt(r["problem"], "qwen") for r in probs]

    # Orthogonalize v_close against v_code per layer
    v_orth = v_close.clone()
    for l in range(v_close.shape[0]):
        vc = v_code[l]
        denom = float((vc * vc).sum()) + 1e-12
        v_orth[l] = v_close[l] - (float((v_close[l] * vc).sum()) / denom) * vc

    # Random norm-matched control vector
    gen = torch.Generator().manual_seed(42)
    v_rand = torch.randn(v_close.shape, generator=gen)
    for l in range(v_close.shape[0]):
        v_rand[l] = v_rand[l] * (float(v_close[l].norm()) / (float(v_rand[l].norm()) + 1e-12))

    # Build steering conditions
    # Batch size 25 prompts x N=4 via repeated prompts = 100 sequences -> batch in chunks of 20 (5 probs x 4)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    stop_ids = [tok.eos_token_id]
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end not in stop_ids:
        stop_ids.append(im_end)

    def run_cond(model, label: str, vec: torch.Tensor | None, alpha: float, layers: list[int]):
        dec = text_decoder(model).layers
        hooks = []
        if vec is not None and abs(alpha) > 0:
            for l in layers:
                vl = (alpha * vec[l]).to(device=device, dtype=torch.bfloat16)
                def make_steer(v_add):
                    def hook(mod, inp, out):
                        # Apply only on generated tokens (seq_len == 1 with KV cache), leaving prompt encoding exact
                        if isinstance(out, tuple):
                            t = out[0]
                            return ((t + v_add) if t.shape[1] == 1 else t,) + out[1:]
                        return (out + v_add) if out.shape[1] == 1 else out
                    return hook
                hooks.append(dec[l].mlp.register_forward_hook(make_steer(vl)))

        torch.manual_seed(0)
        n_rep = 4
        n_tot = n_ok = n_loop = n_code = n_box = nl_n = nl_ok = nl_lp = code_n = code_ok = 0
        # 5 problems x 4 = 20 seqs per batch
        for start in range(0, len(probs), 5):
            b_probs = probs[start : start + 5]
            b_prompts = []
            b_ans = []
            for r in b_probs:
                p = render_prompt(r["problem"], "qwen")
                for _ in range(n_rep):
                    b_prompts.append(p)
                    b_ans.append(r["answer"])
            enc = tok(b_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            in_len = enc["input_ids"].shape[1]
            out_ids = model.generate(
                **enc,
                max_new_tokens=1024,
                do_sample=True,
                temperature=0.7,
                top_p=0.95,
                eos_token_id=stop_ids,
                pad_token_id=tok.pad_token_id,
            )
            texts = tok.batch_decode(out_ids[:, in_len:], skip_special_tokens=True)
            for txt, gold in zip(texts, b_ans):
                ok, _ = grade_completion(txt, gold)
                lp = is_loop(txt)
                cd = has_code(txt)
                bx = extract_boxed(txt) is not None and str(extract_boxed(txt)).strip() != ""
                n_tot += 1
                n_ok += int(bool(ok))
                n_loop += int(lp)
                n_code += int(cd)
                n_box += int(bx)
                if cd:
                    code_n += 1
                    code_ok += int(bool(ok))
                else:
                    nl_n += 1
                    nl_ok += int(bool(ok))
                    nl_lp += int(lp)
        for h in hooks:
            h.remove()
        res = {
            "label": label,
            "n_rollouts": n_tot,
            "pass_1": round(n_ok / max(1, n_tot), 4),
            "loop_rate": round(n_loop / max(1, n_tot), 4),
            "code_rate": round(n_code / max(1, n_tot), 4),
            "boxed_rate": round(n_box / max(1, n_tot), 4),
            "code_acc": round(code_ok / max(1, code_n), 4),
            "nl_acc": round(nl_ok / max(1, nl_n), 4),
            "nl_loop_rate": round(nl_lp / max(1, nl_n), 4),
        }
        print("STEER " + json.dumps(res), flush=True)
        return res

    base_m = load_causal(base_path, dtype_str="bfloat16", device=device)
    base_m.eval()
    results = []
    results.append(run_cond(base_m, "base_unsteered", None, 0.0, causal_layers))
    results.append(run_cond(base_m, "base_plus_vclose_1.0", v_close, 1.0, causal_layers))
    results.append(run_cond(base_m, "base_plus_vclose_1.5", v_close, 1.5, causal_layers))
    results.append(run_cond(base_m, "base_plus_vclose_orth_code_1.0", v_orth, 1.0, causal_layers))
    results.append(run_cond(base_m, "base_plus_vrand_1.0", v_rand, 1.0, causal_layers))
    del base_m
    gc.collect()
    torch.cuda.empty_cache()

    edge_m = load_causal(edge_path, dtype_str="bfloat16", device=device)
    edge_m.eval()
    results.append(run_cond(edge_m, "edge_unsteered", None, 0.0, causal_layers))
    results.append(run_cond(edge_m, "edge_minus_vclose_1.0", v_close, -1.0, causal_layers))
    del edge_m
    gc.collect()
    torch.cuda.empty_cache()
    return {"causal_layers": causal_layers, "conditions": results}


def neuron_surgery_eval(root: Path, base_path: str, edge_path: str, neurons: list[tuple[int, int]], kind: str, tag: str):
    """Transplant or knock out exact attribution-selected neurons and evaluate in vLLM on 150 MATH-500."""
    from transformers import AutoTokenizer

    summary_file = root / "results" / f"phase_f_eval_{tag}_math500.summary.json"
    if summary_file.exists():
        print(f"SURGERY_SKIP {tag}", flush=True)
        return
    base_m = load_causal(base_path, dtype_str="bfloat16", device="cpu")
    edge_m = load_causal(edge_path, dtype_str="bfloat16", device="cpu")
    chosen: dict[int, list[int]] = {}
    for l, j in neurons:
        chosen.setdefault(l, []).append(j)
    dst, src = (base_m, edge_m) if kind == "transplant" else (edge_m, base_m)
    src_layers = text_decoder(src).layers
    dst_layers = text_decoder(dst).layers
    with torch.no_grad():
        for l, idxs in chosen.items():
            idx = torch.tensor(idxs, dtype=torch.long)
            dst_layers[l].mlp.down_proj.weight[:, idx] = src_layers[l].mlp.down_proj.weight[:, idx]
            dst_layers[l].mlp.gate_proj.weight[idx, :] = src_layers[l].mlp.gate_proj.weight[idx, :]
            dst_layers[l].mlp.up_proj.weight[idx, :] = src_layers[l].mlp.up_proj.weight[idx, :]
    tmp = Path(f"/tmp/col864_{tag}")
    if tmp.exists():
        shutil.rmtree(tmp)
    dst.save_pretrained(tmp, safe_serialization=True)
    AutoTokenizer.from_pretrained(base_path, trust_remote_code=True).save_pretrained(tmp)
    del base_m, edge_m, dst, src
    gc.collect()
    eval_model(root, str(tmp), tag, "qwen200f", dataset="math500")
    shutil.rmtree(tmp, ignore_errors=True)


def run_qwen_core(root: Path):
    from transformers import AutoTokenizer

    base_path = resolve_repo("Qwen/Qwen2.5-Math-1.5B")
    tok = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
    loop_items, code_items, tok_sets = build_qwen_probe_sets(root, tok, n_loop=32, n_code=40)

    arm_paths = {
        "edge_gold": str(root / "grpo_edge_v2"),
        "boxed_only": str(root / "ckpts" / "qwen200f_boxed_only"),
        "boxed_nocode": str(root / "ckpts" / "qwen200f_boxed_nocode"),
    }

    report: dict[str, object] = {"tok_sets": tok_sets, "arms": {}}
    base_m = load_causal(base_path, dtype_str="bfloat16", device="cuda")
    base_m.eval()

    saved_shifts = {}
    saved_neurons = {}
    for name, path in arm_paths.items():
        if not (Path(path) / "config.json").exists():
            print(f"SKIP missing {name} {path}", flush=True)
            continue
        print(f"=== MECH1,2,4 on {name} ===", flush=True)
        rl_m = load_causal(path, dtype_str="bfloat16", device="cuda")
        rl_m.eval()
        m1 = mech1_temporal_profile(base_m, rl_m, loop_items, tok_sets)
        print(f"MECH1 {name} probe={m1['probe_summary']}", flush=True)
        m2_loop = mech2_activation_patching(base_m, rl_m, loop_items[:24], "loop", tok_sets)
        m2_code = mech2_activation_patching(base_m, rl_m, code_items[:32], "code", tok_sets)
        print(f"MECH2 {name} loop_bands={m2_loop['band_denoise_frac']} code_bands={m2_code['band_denoise_frac']}", flush=True)
        m4_loop, v_close = mech4_neuron_attribution(base_m, rl_m, loop_items[:24], "loop", tok, tok_sets)
        m4_code, v_code = mech4_neuron_attribution(base_m, rl_m, code_items[:32], "code", tok, tok_sets)
        print(f"MECH4 {name} loop_totals={m4_loop['global_totals']} code_totals={m4_code['global_totals']}", flush=True)

        # Max-activating contexts for top-15 loop neurons on edge_gold & boxed_only
        max_ctx = {}
        if name in ("edge_gold", "boxed_only"):
            top15 = [(r["layer"], r["neuron"]) for r in m4_loop["top25_neurons"][:15]]
            max_ctx = collect_max_activating_contexts(rl_m, loop_items, top15, tok)

        # Overlaps: loop top-256 vs code top-256
        s_loop = set(map(tuple, m4_loop["top256_pos"]))
        s_code = set(map(tuple, m4_code["top256_pos"]))
        saved_neurons[name] = {"loop256": s_loop, "code256": s_code, "loop1024": m4_loop["top1024_abs"]}
        saved_shifts[name] = (v_close, v_code, m2_loop)

        report["arms"][name] = {
            "mech1_temporal": m1,
            "mech2_patch_loop": m2_loop,
            "mech2_patch_code": m2_code,
            "mech4_attr_loop": {k: v for k, v in m4_loop.items() if k not in ("top256_pos", "top1024_abs")},
            "mech4_attr_code": {k: v for k, v in m4_code.items() if k not in ("top256_pos", "top1024_abs")},
            "overlap_loop256_vs_code256": len(s_loop & s_code),
            "max_activating_contexts_top15_loop": max_ctx,
        }
        del rl_m
        gc.collect()
        torch.cuda.empty_cache()

    # Cross-arm & static-weight-diff neuron overlaps!
    overlaps = {}
    if "edge_gold" in saved_neurons and "boxed_only" in saved_neurons:
        overlaps["loop256_edge_vs_boxed"] = len(saved_neurons["edge_gold"]["loop256"] & saved_neurons["boxed_only"]["loop256"])
        overlaps["code256_edge_vs_boxed"] = len(saved_neurons["edge_gold"]["code256"] & saved_neurons["boxed_only"]["code256"])
    if "edge_gold" in saved_neurons and "boxed_nocode" in saved_neurons:
        overlaps["loop256_edge_vs_nocode"] = len(saved_neurons["edge_gold"]["loop256"] & saved_neurons["boxed_nocode"]["loop256"])
    static_f = root / "results" / "phase_e_qwen200f_neurons_all4.json"
    if static_f.exists() and "edge_gold" in saved_neurons:
        sd = json.loads(static_f.read_text())
        s_static = {(int(lk), n) for lk, ns in sd["pairs"]["edge_gold"]["top256_layers"].items() for n in ns}
        overlaps["edge_loop256_vs_static256"] = len(saved_neurons["edge_gold"]["loop256"] & s_static)
        overlaps["edge_code256_vs_static256"] = len(saved_neurons["edge_gold"]["code256"] & s_static)
    report["circuit_overlaps"] = overlaps
    print("CIRCUIT_OVERLAPS", overlaps, flush=True)

    del base_m
    gc.collect()
    torch.cuda.empty_cache()

    # Mech-3: 336-head induction / copy attention audit
    print("=== MECH3 Induction / Copy Heads ===", flush=True)
    report["mech3_induction_heads"] = mech3_induction_heads(base_path, arm_paths, loop_items)
    print("MECH3_DONE", {k: v["top15_ind_delta"] for k, v in report["mech3_induction_heads"]["arms"].items()}, flush=True)

    # Save core report before steering/surgery
    dest = root / "results" / "phase_f_mechinterp_qwen_core.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(f"WROTE {dest}", flush=True)

    # Mech-5A: Zero-training Activation Steering on 50 high-loop problems
    if "edge_gold" in saved_shifts:
        v_close, v_code, m2_loop = saved_shifts["edge_gold"]
        # Pick top-12 causal MLP layers by denoising contribution
        mlp_den = m2_loop["denoise_raw"]["mlp"]
        causal_layers = sorted(range(len(mlp_den)), key=lambda l: mlp_den[l], reverse=True)[:12]
        causal_layers.sort()
        print(f"=== MECH5A Steering on causal_layers={causal_layers} ===", flush=True)
        steer_res = mech5_activation_steering(root, base_path, arm_paths["edge_gold"], v_close, v_code, causal_layers, tok)
        (root / "results" / "phase_f_mech5_steering.json").write_text(json.dumps(steer_res, indent=2) + "\n")

        # Mech-5B: Attribution-ranked Top-1024 Neuron Transplant & Knockout (in vLLM)
        print("=== MECH5B Attribution-Ranked Top-1024 Neuron Surgery ===", flush=True)
        top1024 = saved_neurons["edge_gold"]["loop1024"]
        neuron_surgery_eval(root, base_path, arm_paths["edge_gold"], top1024, "transplant", "qwen_transplant_attr1024")
        neuron_surgery_eval(root, base_path, arm_paths["edge_gold"], top1024, "knockout", "qwen_knockout_attr1024")


def run_qwen_arm(root: Path, ckpt: str, tag: str):
    """Run Mech-1,2,4 on any newly trained Qwen arm (e.g. boxed_codeneutral, code_only, noloop_eos)."""
    from transformers import AutoTokenizer

    if not (Path(ckpt) / "config.json").exists():
        print(f"MECH_ARM_SKIP missing {ckpt}", flush=True)
        return
    base_path = resolve_repo("Qwen/Qwen2.5-Math-1.5B")
    tok = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
    loop_items, code_items, tok_sets = build_qwen_probe_sets(root, tok, n_loop=24, n_code=32)
    base_m = load_causal(base_path, dtype_str="bfloat16", device="cuda")
    rl_m = load_causal(ckpt, dtype_str="bfloat16", device="cuda")
    base_m.eval()
    rl_m.eval()
    m1 = mech1_temporal_profile(base_m, rl_m, loop_items, tok_sets)
    m2_loop = mech2_activation_patching(base_m, rl_m, loop_items, "loop", tok_sets)
    m2_code = mech2_activation_patching(base_m, rl_m, code_items, "code", tok_sets)
    m4_loop, _ = mech4_neuron_attribution(base_m, rl_m, loop_items, "loop", tok, tok_sets)
    m4_code, _ = mech4_neuron_attribution(base_m, rl_m, code_items, "code", tok, tok_sets)
    out = {
        "tag": tag,
        "mech1_temporal": m1,
        "mech2_patch_loop": m2_loop,
        "mech2_patch_code": m2_code,
        "mech4_attr_loop": {k: v for k, v in m4_loop.items() if k != "top1024_abs"},
        "mech4_attr_code": {k: v for k, v in m4_code.items() if k != "top1024_abs"},
    }
    dest = root / "results" / f"phase_f_mechinterp_{tag}.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(f"WROTE {dest} loop_gap={m2_loop['total_gap']} code_gap={m2_code['total_gap']}", flush=True)
    del base_m, rl_m
    gc.collect()
    torch.cuda.empty_cache()


def run_gemma_it_circuit(root: Path, ckpt: str, tag: str):
    """Mech-2 & Mech-4 on Gemma-4-E2B-it format-unmasking circuit (final-sentence unboxed -> \\boxed{})."""
    from transformers import AutoTokenizer

    if not (Path(ckpt) / "config.json").exists():
        print(f"MECH_GEMMA_SKIP missing {ckpt}", flush=True)
        return
    base_path = resolve_repo("google/gemma-4-E2B-it")
    tok = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
    prob_map = {r["unique_id"]: r for r in load_problems(root, "math500")}
    eval_f = root / "results" / "phase_e_eval_gemma_instruct_math500.jsonl"
    if not eval_f.exists():
        eval_f = root / "results" / "phase_f_eval_gemma_it_base_math500.jsonl"
    rows = [json.loads(l) for l in eval_f.read_text().splitlines() if l.strip()]

    box_ids = set()
    for s_box in ("\\boxed", "boxed", "\\boxed{", " \\boxed"):
        for tid in tok.encode(s_box, add_special_tokens=False):
            if "box" in tok.decode([tid]).lower():
                box_ids.add(tid)
    box_ids = sorted(box_ids)

    # Probe positions: right before the final line of unboxed Gemma-4-E2B-it responses
    items = []
    for r in rows:
        uid = r["unique_id"]
        if uid not in prob_map:
            continue
        s = r["samples"][0]
        if s.get("has_boxed") or "text" not in s:
            continue
        txt = s["text"].rstrip()
        lines = txt.splitlines()
        if len(lines) < 3:
            continue
        prefix = "\n".join(lines[:-1]) + "\n"
        prompt = render_prompt(prob_map[uid]["problem"], "chat", tok)
        p_ids = tok.encode(prompt + prefix, add_special_tokens=False)
        tail_ids = tok.encode(lines[-1], add_special_tokens=False)
        if not tail_ids or len(p_ids) > 768:
            continue
        # Predict first token of last line: box_ids vs tail_ids[0] (unboxed continuation)
        items.append(
            {
                "unique_id": uid,
                "full_ids": p_ids + tail_ids[:4],
                "probe_pos": [len(p_ids) - 1, len(p_ids)],
                "repeat_toks": [tail_ids[0], tail_ids[1] if len(tail_ids) > 1 else tail_ids[0]],
            }
        )
        if len(items) >= 24:
            break

    tok_sets = {"exit_ids": box_ids, "eos_ids": box_ids, "box_ids": box_ids, "code_tok0": box_ids, "nl_tok0": box_ids}
    base_m = load_causal(base_path, dtype_str="bfloat16", device="cuda", attn_impl="eager")
    rl_m = load_causal(ckpt, dtype_str="bfloat16", device="cuda", attn_impl="eager")
    base_m.eval()
    rl_m.eval()
    m2 = mech2_activation_patching(base_m, rl_m, items, "loop", tok_sets)
    m4, _ = mech4_neuron_attribution(base_m, rl_m, items, "loop", tok, tok_sets)
    dest = root / "results" / f"phase_f_mechinterp_{tag}.json"
    dest.write_text(
        json.dumps(
            {
                "tag": tag,
                "box_ids": box_ids,
                "mech2_patch_format": m2,
                "mech4_attr_format": {k: v for k, v in m4.items() if k != "top1024_abs"},
            },
            indent=2,
        )
        + "\n"
    )
    print(f"WROTE {dest} format_gap={m2['total_gap']} bands={m2['band_denoise_frac']}", flush=True)
    del base_m, rl_m
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    cmd = sys.argv[1]
    root = Path(sys.argv[2])
    print(f"MECHINTERP cmd={cmd} root={root}", flush=True)
    if cmd == "qwen-core":
        run_qwen_core(root)
    elif cmd == "qwen-arm":
        run_qwen_arm(root, sys.argv[3], sys.argv[4])
    elif cmd == "gemma-it":
        run_gemma_it_circuit(root, sys.argv[3], sys.argv[4])
    else:
        raise SystemExit(f"unknown cmd {cmd}")


if __name__ == "__main__":
    main()
