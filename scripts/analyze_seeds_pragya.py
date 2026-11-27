#!/usr/bin/env python3
"""Seed-replicate analysis for the Pragya reruns (Edge-random s0/s2/s3, Edge v2 s0/s2).

1. pass@k per arm with paired-bootstrap 95% intervals vs Base (resampling problems).
2. Seed spread of pass@k within each reward type.
3. Per-problem gain correlation across arms ("behaviour converges while weights diverge"),
   with the covariance induced by the shared, noisy Base estimate subtracted.
4. Gains split by whether Base's majority answer is correct. Base samples are split in half:
   samples[:32] decide the majority answer, samples[32:] give the baseline rate, so the
   selection does not create regression-to-the-mean bias in the gain.

Usage: python scripts/analyze_seeds_pragya.py [--boot 10000]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from col864_eval.passk import pass_at_k  # noqa: E402

KS = [1, 16, 64]
ARMS = {
    # tag: (file, label)
    "base": ("base.jsonl", "Base (Colab)"),
    "rand_colab": ("grpo_edge_random_v2_150.jsonl", "Edge-random s0 (Colab)"),
    "edge_colab": ("grpo_edge_v2_150.jsonl", "Edge v2 s0 (Colab)"),
    "rand_s0": ("grpo_edge_random_v2_s0_pragya_150.jsonl", "Edge-random s0"),
    "rand_s2": ("grpo_edge_random_v2_s2_pragya_150.jsonl", "Edge-random s2"),
    "rand_s3": ("grpo_edge_random_v2_s3_pragya_150.jsonl", "Edge-random s3"),
    "rand_s4": ("grpo_edge_random_v2_s4_pragya_150.jsonl", "Edge-random s4"),
    "rand_s5": ("grpo_edge_random_v2_s5_pragya_150.jsonl", "Edge-random s5"),
    "rand_s6": ("grpo_edge_random_v2_s6_pragya_150.jsonl", "Edge-random s6"),
    "edge_s0": ("grpo_edge_v2_s0_pragya_150.jsonl", "Edge v2 s0"),
    "edge_s2": ("grpo_edge_v2_s2_pragya_150.jsonl", "Edge v2 s2"),
    "ni2_s0": ("grpo_edge_random_v2_s0_ni2_pragya_150.jsonl", "Edge-random s0 ni=2"),
    "ni2_s2": ("grpo_edge_random_v2_s2_ni2_pragya_150.jsonl", "Edge-random s2 ni=2"),
    "ni2_s3": ("grpo_edge_random_v2_s3_ni2_pragya_150.jsonl", "Edge-random s3 ni=2"),
}
RAND = ["rand_s0", "rand_s2", "rand_s3", "rand_s4", "rand_s5", "rand_s6"]
EDGE = ["edge_s0", "edge_s2"]
NI2 = ["ni2_s0", "ni2_s2", "ni2_s3"]
# num_iterations=2 run -> its num_iterations=1 twin (same seed and reward seed)
TWINS = {"ni2_s0": "rand_s0", "ni2_s2": "rand_s2", "ni2_s3": "rand_s3"}
# t_{0.975, df} for small-sample CIs on the across-seed mean
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306}


def load(tag: str) -> dict[str, dict] | None:
    path = ROOT / "results" / ARMS[tag][0]
    if not path.exists():
        return None
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) < 150:
        print(f"WARN {tag}: only {len(rows)}/150 problems", file=sys.stderr)
    return {r["unique_id"]: r for r in rows}


def mean(xs):
    return sum(xs) / len(xs)


def pearson(x, y):
    mx, my = mean(x), mean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()

    data = {t: load(t) for t in ARMS}
    have = [t for t, d in data.items() if d is not None]
    ids = sorted(set.intersection(*(set(data[t]) for t in have)))
    print(f"arms with results: {have}\nproblems common to all: {len(ids)}\n")

    def counts(tag):
        return [(data[tag][i]["n_samples"], data[tag][i]["n_correct"]) for i in ids]

    per = {t: {k: [pass_at_k(n, c, k) for n, c in counts(t)] for k in KS} for t in have}

    # 1. pass@k + paired bootstrap vs Base
    rng = random.Random(0)
    boot_idx = [[rng.randrange(len(ids)) for _ in ids] for _ in range(args.boot)]
    print("pass@k (150-problem MATH-500 subset, N=64); [95% paired-bootstrap CI of arm - Base]")
    print(f"{'arm':26s}" + "".join(f"{'pass@'+str(k):>30s}" for k in KS))
    summary = {}
    for t in have:
        cells = []
        summary[t] = {}
        for k in KS:
            v = mean(per[t][k])
            if t == "base":
                cells.append(f"{v:.3f}")
                summary[t][k] = {"value": v}
                continue
            diffs = [a - b for a, b in zip(per[t][k], per["base"][k])]
            bs = sorted(mean([diffs[j] for j in idx]) for idx in boot_idx)
            lo, hi = bs[int(0.025 * args.boot)], bs[int(0.975 * args.boot) - 1]
            d = mean(diffs)
            cells.append(f"{v:.3f} ({d:+.3f} [{lo:+.3f},{hi:+.3f}])")
            summary[t][k] = {"value": v, "minus_base": d, "ci": [lo, hi]}
        print(f"{ARMS[t][1]:26s}" + "".join(f"{c:>30s}" for c in cells))

    # 2. seed spread, with a t-interval on the across-seed mean (training seeds are the unit)
    print("\nseed spread of pass@1 gain over Base (95% t-interval on the mean across training seeds)")
    seed_out = {}
    groups_spec = (
        ("Edge-random, Pragya seeds", RAND),
        ("Edge-random, + Colab s0", RAND + ["rand_colab"]),
        ("Edge-random ni=2", NI2),
        ("Edge v2, Pragya seeds", EDGE),
    )
    for name, group in groups_spec:
        g = [summary[t][1]["minus_base"] for t in group if t in summary]
        if len(g) >= 2:
            m = mean(g)
            sd = math.sqrt(sum((x - m) ** 2 for x in g) / (len(g) - 1))
            half = T975[len(g) - 1] * sd / math.sqrt(len(g))
            seed_out[name] = {"n": len(g), "gains": g, "mean": m, "sd": sd, "ci": [m - half, m + half]}
            print(f"  {name:26s} n={len(g)} mean={m:+.3f} sd={sd:.3f} 95%CI=[{m - half:+.3f},{m + half:+.3f}]"
                  f"  gains={['%+.3f' % x for x in g]}")

    # 2b. clipping/reuse ablation: each ni=2 run vs its ni=1 twin (same seed, same reward seed)
    print("\nnum_iterations=2 minus its num_iterations=1 twin (pass@1; paired bootstrap over problems)")
    twin_out = {}
    for a, b in TWINS.items():
        if a not in per or b not in per:
            continue
        diffs = [x - y for x, y in zip(per[a][1], per[b][1])]
        bs = sorted(mean([diffs[j] for j in idx]) for idx in boot_idx)
        lo, hi = bs[int(0.025 * args.boot)], bs[int(0.975 * args.boot) - 1]
        twin_out[f"{a}-{b}"] = {"diff": mean(diffs), "ci": [lo, hi]}
        print(f"  {ARMS[a][1]:22s} - {ARMS[b][1]:16s} {mean(diffs):+.3f} [{lo:+.3f},{hi:+.3f}]")

    # 3. per-problem gain correlations, corrected for shared Base noise
    base_p = [data["base"][i]["n_correct"] / data["base"][i]["n_samples"] for i in ids]
    nb = data["base"][ids[0]]["n_samples"]
    shared_var = mean([p * (1 - p) / (nb - 1) for p in base_p])  # unbiased per-problem sampling variance of Base
    pragya = [t for t in RAND + EDGE + NI2 if t in have]
    gain = {t: [data[t][i]["n_correct"] / data[t][i]["n_samples"] - b for i, b in zip(ids, base_p)] for t in pragya}
    print("\nper-problem pass@1 gain correlation (raw | corrected for shared-Base noise)")
    corr_out = {}
    for a_i, a in enumerate(pragya):
        for b in pragya[a_i + 1 :]:
            x, y = gain[a], gain[b]
            raw = pearson(x, y)
            mx, my = mean(x), mean(y)
            cov = sum((u - mx) * (v - my) for u, v in zip(x, y)) / (len(x) - 1)
            vx = sum((u - mx) ** 2 for u in x) / (len(x) - 1)
            vy = sum((v - my) ** 2 for v in y) / (len(y) - 1)
            corr = (cov - shared_var) / math.sqrt(max(vx - shared_var, 1e-12) * max(vy - shared_var, 1e-12))
            corr_out[f"{a}|{b}"] = {"raw": raw, "corrected": corr}
    def kind(t):
        return "rand" if t in RAND else "edge" if t in EDGE else "ni2"
    buckets: dict[str, list] = {}
    for key, v in corr_out.items():
        a, b = key.split("|")
        label = " vs ".join(sorted((kind(a), kind(b))))
        if TWINS.get(a) == b or TWINS.get(b) == a:
            label = "ni2 vs its own ni=1 twin"
        buckets.setdefault(label, []).append(v)
    for label, vs in sorted(buckets.items()):
        print(f"  {label:26s} pairs={len(vs):2d}  mean raw={mean([v['raw'] for v in vs]):+.3f}"
              f"  mean corrected={mean([v['corrected'] for v in vs]):+.3f}")
    print("  per random arm, corrected corr with each Edge v2 seed (sign = moves with / against true reward):")
    for t in [x for x in RAND + NI2 if x in have]:
        cs = [corr_out.get(f"{t}|{e}", corr_out.get(f"{e}|{t}"))["corrected"] for e in EDGE if e in have]
        print(f"    {ARMS[t][1]:22s} " + "  ".join(f"{c:+.2f}" for c in cs))

    # 4. gains by Base majority-answer correctness (split-half Base)
    print("\nmean pass@1 gain by Base majority answer (majority from Base samples[:32], baseline from samples[32:])")
    groups = {"maj_correct": [], "maj_wrong": [], "no_answer": []}
    base_half = {}
    for i in ids:
        s = data["base"][i]["samples"]
        first, second = s[:32], s[32:]
        preds = [x.get("pred") for x in first if x.get("pred") not in (None, "")]
        base_half[i] = sum(1 for x in second if x["correct"]) / len(second)
        if not preds:
            groups["no_answer"].append(i)
            continue
        top, _ = Counter(preds).most_common(1)[0]
        ok = any(x["correct"] for x in first if x.get("pred") == top)
        groups["maj_correct" if ok else "maj_wrong"].append(i)
    print("  " + "  ".join(f"{g}: n={len(v)}" for g, v in groups.items()))
    split_out = {}
    for t in [x for x in have if x != "base"]:
        line = []
        split_out[t] = {}
        for g in ("maj_correct", "maj_wrong"):
            if not groups[g]:
                continue
            d = mean([data[t][i]["n_correct"] / data[t][i]["n_samples"] - base_half[i] for i in groups[g]])
            split_out[t][g] = d
            line.append(f"{g}={d:+.3f}")
        print(f"  {ARMS[t][1]:26s} " + "  ".join(line))

    out = ROOT / "results" / "seed_analysis_pragya.json"
    out.write_text(
        json.dumps(
            {"n_problems": len(ids), "passk": summary, "seed_spread": seed_out, "ni2_vs_twin": twin_out,
             "gain_corr": corr_out,
             "majority_split": {"sizes": {g: len(v) for g, v in groups.items()}, "gain": split_out}},
            indent=2,
        )
        + "\n"
    )
    print(f"\nsaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
