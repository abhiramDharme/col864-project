"""C5 (prereg_gating_recipe.md, Amendment 1): sharpening vs correction at 7B on MATH-500.

Per template, Base's majority answer per problem from its 64 samples (all correct samples = one answer;
wrong answers grouped by normalized string; ties go to "wrong"). Problems split into Base-majority-right (BR)
and Base-majority-wrong (BW). For each checkpoint: gain on BR and BW, and each stratum's contribution to the
total gain (sum of per-problem gains in the stratum / all problems).
P7: BW contribution of majority150 / incorrect150 < gt150's (paired bootstrap), under the training template
and averaged over the 4 off-training templates.
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from col864_eval.grade import answers_equal  # noqa: E402
from template_sweep import lenient_pred  # noqa: E402

R = ROOT / "results"
TEMPLATES = ["shaotmpl", "ours", "none", "sober", "fs4"]
OFF = ["ours", "none", "sober", "fs4"]
CKPTS = ["majority150", "incorrect150", "gt150", "format150", "random150"]


def norm(a: str) -> str:
    return re.sub(r"\s+|\\left|\\right|\\!|\$", "", a).replace("dfrac", "frac").replace("tfrac", "frac").rstrip(".")


def load(path: Path) -> dict:
    out = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        ok, wrong = 0, Counter()
        for s in r["samples"]:
            p = s.get("pred") if s.get("pred") not in (None, "") else lenient_pred(s.get("text", ""))
            c = bool(s["correct"]) if s.get("pred") not in (None, "") else (bool(p) and answers_equal(p, r["answer"]))
            if c:
                ok += 1
            elif p:
                wrong[norm(p)] += 1
        n = len(r["samples"])
        top_wrong = max(wrong.values()) if wrong else 0
        out[r["unique_id"]] = {"p": ok / n, "maj_right": ok > top_wrong, "maj_tie": ok == top_wrong and ok > 0}
    return out


def boot(fn, ids, reps=2000, seed=0):
    rng = random.Random(seed)
    est = fn(ids)
    bs = sorted(fn([rng.choice(ids) for _ in ids]) for _ in range(reps))
    return est, bs[int(0.025 * reps)], bs[int(0.975 * reps)]


def main() -> None:
    base = {t: load(R / f"base7b_{t}_500.jsonl") for t in TEMPLATES}
    ck = {(m, t): load(R / f"shao7b_{m}_{t}_500.jsonl") for m in CKPTS for t in TEMPLATES}
    ids = sorted(base["shaotmpl"])
    N = len(ids)
    res = {"templates": {}, "P7": {}}
    for t in TEMPLATES:
        b = base[t]
        BR = [u for u in ids if b[u]["maj_right"]]
        BW = [u for u in ids if not b[u]["maj_right"]]
        ties = sum(b[u]["maj_tie"] for u in ids)
        row = {"n_BR": len(BR), "n_BW": len(BW), "ties": ties, "models": {}}
        print(f"\n== {t}: Base majority right on {len(BR)}/{N} (ties {ties}); Base pass@1 BR {sum(b[u]['p'] for u in BR)/len(BR):.3f}"
              f" BW {sum(b[u]['p'] for u in BW)/len(BW):.3f}")
        print(f"  {'model':14s} {'gain BR':>8s} {'gain BW':>8s} {'contrib BR':>10s} {'contrib BW':>10s} {'total':>7s} {'BW share':>8s} {'BW->maj right':>13s}")
        for m in CKPTS:
            c = ck[(m, t)]
            g = {u: c[u]["p"] - b[u]["p"] for u in ids}
            gBR = sum(g[u] for u in BR) / len(BR)
            gBW = sum(g[u] for u in BW) / len(BW)
            cBR = sum(g[u] for u in BR) / N
            cBW = sum(g[u] for u in BW) / N
            fixed = sum(c[u]["maj_right"] for u in BW) / len(BW)
            broken = sum(not c[u]["maj_right"] for u in BR) / len(BR)
            row["models"][m] = dict(gain_BR=gBR, gain_BW=gBW, contrib_BR=cBR, contrib_BW=cBW, total=cBR + cBW,
                                    frac_BW_majority_fixed=fixed, frac_BR_majority_broken=broken)
            tot = cBR + cBW
            print(f"  {m:14s} {gBR:+8.3f} {gBW:+8.3f} {cBR:+10.3f} {cBW:+10.3f} {tot:+7.3f} {cBW / tot if tot else float('nan'):8.2f} {fixed:13.3f}")
        res["templates"][t] = row

    # P7: BW contribution, self-consistency reward minus gt150
    def bw_contrib(m, t, sub):
        b, c = base[t], ck[(m, t)]
        return sum(c[u]["p"] - b[u]["p"] for u in sub if not b[u]["maj_right"]) / len(sub)

    print("\nP7: BW contribution (self-consistency reward - gt150), paired bootstrap over problems")
    for m in ["majority150", "incorrect150", "format150", "random150"]:
        out = {}
        for label, ts in [("train", ["shaotmpl"]), ("off_mean", OFF)]:
            fn = lambda sub, ts=ts: sum(bw_contrib(m, t, sub) - bw_contrib("gt150", t, sub) for t in ts) / len(ts)
            est, lo, hi = boot(fn, ids)
            out[label] = {"diff": est, "ci": [lo, hi], "supported": hi < 0}
            print(f"  {m:14s} {label:8s} {est:+.3f} [{lo:+.3f}, {hi:+.3f}]  {'supported' if hi < 0 else 'not supported'}")
        res["P7"][m] = out
    (R / "sharpen_correct.json").write_text(json.dumps(res, indent=1) + "\n")
    print("saved results/sharpen_correct.json")


if __name__ == "__main__":
    main()
