"""Amendment 2, R5 (results/prereg_gating_recipe.md): is the 7B final-layer A(l) of 0.7-0.9 a few-dimensions effect?

Same fixed text as step 3 (Base's sample 0 under `ours`, first 1,024 response tokens), first 40 problems,
under the pair's training format and `none`, bf16 as in step 3. For each response token:
  pre   = output of the last decoder layer before the final RMSNorm (forward hook)
  post  = after the final RMSNorm (= hidden_states[-1] under transformers 5.x)
  Lm2   = output of the second-to-last decoder layer (hidden_states[-2])
Accumulated per dimension: sum (h_t - h_b)^2, sum h_b^2, sum |h_b|. From these:
  A_agg       = sqrt(sum ||dh||^2 / sum ||h_b||^2) (aggregate, all dims)
  A_agg_minus_k = the same with the top-k dims (by Base mean |h|, per site) removed, k = 1, 2, 4, 8, 16
  share_k     = share of sum ||dh||^2 in those top-k dims
Also the per-token mean ratio (the step-3 definition) for all dims, and the centred-logit change
  ||dz - mean(dz)|| / ||z_b - mean(z_b)||, mean over tokens.

Usage: python scripts/final_layer_check.py compute {7b|1p5b}   (GPU; writes results/final_layer_check_<size>.json)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gating_kl import MAX_RESP, SIZES, prompt, stella  # noqa: E402

R = ROOT / "results"
N_PROB = 40
PAIRS = {"7b": ["random150", "gt150"], "1p5b": ["edge_v2_s0"]}
KS = [1, 2, 4, 8, 16]
SITES = ["Lm2", "pre", "post"]


def compute(size: str) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = SIZES[size]
    problems = {json.loads(l)["unique_id"]: json.loads(l)["problem"]
                for l in (ROOT / "data/math500_test.jsonl").read_text().splitlines() if l.strip()}
    text = {}
    for line in (R / cfg["own"]["ours"]).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            text[r["unique_id"]] = r["samples"][0]["text"]
    ids = list(text)[:N_PROB]
    tok = AutoTokenizer.from_pretrained(cfg["base"])
    kw = dict(torch_dtype=torch.bfloat16, attn_implementation="sdpa")

    def load(path):
        m = AutoModelForCausalLM.from_pretrained(path, **kw).cuda().eval()
        cap = {}
        m.model.layers[-1].register_forward_hook(
            lambda mod, inp, out: cap.__setitem__("pre", (out[0] if isinstance(out, tuple) else out)))
        return m, cap

    base, cap_b = load(cfg["base"])
    models = {}
    for name in PAIRS[size]:
        src = cfg["pairs"][name][0]
        models[name] = load(stella(src) if size == "7b" else str(ROOT / src))
    D = base.config.hidden_size
    res = {"size": size, "n_problems": len(ids), "pairs": {}}
    with torch.no_grad():
        for name, (m, cap_t) in models.items():
            train_fmt = cfg["pairs"][name][1]
            res["pairs"][name] = {}
            for fmt in [train_fmt, "none"]:
                acc = {s: {"dsq": torch.zeros(D, device="cuda", dtype=torch.float64),
                           "bsq": torch.zeros(D, device="cuda", dtype=torch.float64),
                           "babs": torch.zeros(D, device="cuda", dtype=torch.float64),
                           "ratio_sum": 0.0} for s in SITES}
                ntok, logit_sum, kl_sum = 0, 0.0, 0.0
                for uid in ids:
                    pid = tok(prompt(problems[uid], fmt), add_special_tokens=False).input_ids
                    rid = tok(text[uid], add_special_tokens=False).input_ids[:MAX_RESP]
                    if len(rid) < 2:
                        continue
                    x = torch.tensor([pid + rid], device="cuda")
                    lp, lr = len(pid), len(rid)
                    sl = slice(lp, lp + lr)
                    ob = base(x, output_hidden_states=True)
                    hb = {"Lm2": ob.hidden_states[-2][0, sl].float(), "pre": cap_b["pre"][0, sl].float(),
                          "post": ob.hidden_states[-1][0, sl].float()}
                    ot = m(x, output_hidden_states=True)
                    ht = {"Lm2": ot.hidden_states[-2][0, sl].float(), "pre": cap_t["pre"][0, sl].float(),
                          "post": ot.hidden_states[-1][0, sl].float()}
                    for s in SITES:
                        d = ht[s] - hb[s]
                        acc[s]["dsq"] += d.double().pow(2).sum(0)
                        acc[s]["bsq"] += hb[s].double().pow(2).sum(0)
                        acc[s]["babs"] += hb[s].double().abs().sum(0)
                        acc[s]["ratio_sum"] += (d.norm(dim=-1) / hb[s].norm(dim=-1).clamp_min(1e-6)).sum().item()
                    zb = ob.logits[0, lp - 1: lp + lr - 1].float()
                    zt = ot.logits[0, lp - 1: lp + lr - 1].float()
                    dz = zt - zb
                    dzc = dz - dz.mean(-1, keepdim=True)
                    zbc = zb - zb.mean(-1, keepdim=True)
                    logit_sum += (dzc.norm(dim=-1) / zbc.norm(dim=-1)).sum().item()
                    lb, lt = torch.log_softmax(zb, -1), torch.log_softmax(zt, -1)
                    kl_sum += (lt.exp() * (lt - lb)).sum(-1).sum().item()
                    ntok += lr
                    del ob, ot, hb, ht, zb, zt, dz, dzc, zbc, lb, lt
                row = {"n_tokens": ntok, "logit_centred_rel": logit_sum / ntok, "K": kl_sum / ntok, "sites": {}}
                for s in SITES:
                    a = acc[s]
                    order = torch.argsort(a["babs"], descending=True)
                    tot_d, tot_b = a["dsq"].sum().item(), a["bsq"].sum().item()
                    srow = {"A_token_mean": a["ratio_sum"] / ntok, "A_agg": (tot_d / tot_b) ** 0.5,
                            "top_dims": order[:8].tolist(),
                            "top_dim_mean_abs": (a["babs"][order[:8]] / ntok).tolist(),
                            "median_dim_mean_abs": (a["babs"] / ntok).median().item()}
                    for k in KS:
                        keep = order[k:]
                        srow[f"A_agg_minus_{k}"] = (a["dsq"][keep].sum().item() / a["bsq"][keep].sum().item()) ** 0.5
                        srow[f"share_dsq_top{k}"] = a["dsq"][order[:k]].sum().item() / tot_d
                        srow[f"share_bsq_top{k}"] = a["bsq"][order[:k]].sum().item() / tot_b
                    row["sites"][s] = srow
                res["pairs"][name][fmt] = row
                print(name, fmt, f"K {row['K']:.4f} logit_c {row['logit_centred_rel']:.3f} " + "  ".join(
                    f"{s}: A {row['sites'][s]['A_agg']:.3f} -1 {row['sites'][s]['A_agg_minus_1']:.3f} "
                    f"-4 {row['sites'][s]['A_agg_minus_4']:.3f} -16 {row['sites'][s]['A_agg_minus_16']:.3f} "
                    f"dsq_top1 {row['sites'][s]['share_dsq_top1']:.2f}" for s in SITES), flush=True)
    (R / f"final_layer_check_{size}.json").write_text(json.dumps(res, indent=1) + "\n")
    print("saved", R / f"final_layer_check_{size}.json")


if __name__ == "__main__":
    compute(sys.argv[2])
