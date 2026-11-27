"""Amendment 5, D1 (results/prereg_gating_recipe.md): does the bare format get little gradient in mixed training?

Inputs (run grpo_edge_v2_s17_mixed_diag_pragya, logging_steps 1):
  results/completion_log/<run>.jsonl     one line per reward call (= one optimizer step): reward, adv, tmpl
  results/train_stats_<run>.json          log_history with grad_norm per step
  results/<run>_none_150.jsonl, base15_none_150.jsonl   bf16 gain under `none` (reproduction of the null)
Per template t: n_t, mean reward, mean within-group variance, zero-variance fraction, mean grad norm,
G_t = share of sum ||g||^2, w_t = G_t / (n_t / N). Readings (pre-registered):
  data explanation: w_none < 0.5;  resistant format: w_none >= 0.8 and none-gain <= +0.01;  otherwise partial.
Writes results/mixed_diag.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
R = ROOT / "results"
RUN = "grpo_edge_v2_s17_mixed_diag_pragya"
NAMES = {"qwen-boxed": "ours", "none": "none", "qwen-fewshot4": "fs4"}


def main() -> None:
    calls = [json.loads(l) for l in (R / "completion_log" / f"{RUN}.jsonl").read_text().splitlines() if l.strip()]
    lh = json.loads((R / f"train_stats_{RUN}.json").read_text())["log_history"]
    gn = {h["step"]: h["grad_norm"] for h in lh if "grad_norm" in h and "step" in h}
    rows = []
    for i, c in enumerate(calls):
        t = c.get("tmpl") or ["?"]
        if len(t) != 1:
            print("call with mixed/unknown templates:", i, t)
            continue
        r = c["reward"]
        m = sum(r) / len(r)
        rows.append({"step": i + 1, "t": NAMES.get(t[0], t[0]), "reward": m,
                     "var": sum((x - m) ** 2 for x in r) / len(r), "zero_var": len(set(r)) <= 1,
                     "g": gn.get(i + 1)})
    rows = [r for r in rows if r["g"] is not None]
    N = len(rows)
    tot = sum(r["g"] ** 2 for r in rows)
    res = {"n_steps": N, "per_template": {}}
    print(f"{N} steps with grad norm; templates {sorted({r['t'] for r in rows})}")
    for t in ["ours", "none", "fs4"]:
        rs = [r for r in rows if r["t"] == t]
        if not rs:
            continue
        n = len(rs)
        G = sum(r["g"] ** 2 for r in rs) / tot
        d = {"n": n, "step_share": n / N, "mean_reward": sum(r["reward"] for r in rs) / n,
             "mean_group_var": sum(r["var"] for r in rs) / n, "zero_var_frac": sum(r["zero_var"] for r in rs) / n,
             "mean_grad_norm": sum(r["g"] for r in rs) / n,
             "mean_grad_norm_nonzero_var": (sum(r["g"] for r in rs if not r["zero_var"]) /
                                            max(1, sum(not r["zero_var"] for r in rs))),
             "mean_grad_norm_zero_var": (sum(r["g"] for r in rs if r["zero_var"]) /
                                         max(1, sum(r["zero_var"] for r in rs))),
             "G_share_sq": G, "w": G / (n / N)}
        res["per_template"][t] = d
        print(f"  {t:5s} n {n:3d} ({n / N:.2f})  reward {d['mean_reward']:.3f}  var {d['mean_group_var']:.3f}  "
              f"zero-var {d['zero_var_frac']:.2f}  |g| {d['mean_grad_norm']:.4f} (nonzero-var {d['mean_grad_norm_nonzero_var']:.4f}, "
              f"zero-var {d['mean_grad_norm_zero_var']:.4f})  G {G:.3f}  w {d['w']:.2f}")
    try:
        from template_sweep import load
        tr, bs = load(R / f"{RUN}_none_150.jsonl", 150), load(R / "base15_none_150.jsonl", 150)
        ids = sorted(set(tr) & set(bs))
        res["none_gain"] = sum(tr[u]["p"] - bs[u]["p"] for u in ids) / len(ids)
    except Exception as exc:  # eval not finished
        print("none eval not available:", exc)
        res["none_gain"] = None
    w = res["per_template"].get("none", {}).get("w")
    if w is None:
        reading = "no bare-format steps"
    elif w < 0.5:
        reading = "data explanation"
    elif w >= 0.8 and res["none_gain"] is not None and res["none_gain"] <= 0.01:
        reading = "resistant format"
    else:
        reading = "partial"
    res["reading"] = reading
    print(f"none-gain {res['none_gain']}; w_none {w}; D1 reading: {reading}")
    (R / "mixed_diag.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
