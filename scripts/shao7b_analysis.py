"""Pre-registered analysis of Shao et al.'s released 7B checkpoints (results/prereg_7b_checkpoints.md).

Q1 greedy reproduction vs reported numbers; Q2 answering-more vs answering-better decomposition;
Q3 memorization-conditioned gains (prefix probe score, controlling for Base pass rate);
Q4 sharpening (random pass@1 vs Base maj@64, agreement with Base's majority answer);
Q5 code rate among answered samples.

Pure Python (no numpy on the login node). Missing files are skipped and reported, so this can be run
while evals are still finishing.

  python scripts/shao7b_analysis.py            # 7B
  python scripts/shao7b_analysis.py --test     # smoke test on 1.5B 150-problem files
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "scripts"))
from decode_control import MIN_ANS  # noqa: E402

CKPTS = ["random150", "random100", "gt150", "format150"]
HARNESSES = ["shaotmpl", "ours", "shaogreedy"]
SAMPLED = ["shaotmpl", "ours"]  # N=64 harnesses
# Shao et al. 2506.10947, Qwen2.5-Math-7B MATH-500 (greedy, their harness); gains are at the end of
# training (step ~300 in Fig. 1). The released random/format/gt checkpoints stop at step 150.
REPORTED = {"base": 49.4, "random_gain": 21.4, "gt_gain": 29.1, "format_gain": 13.8}
CODE_RE = re.compile(r"```\s*(python|py)\b", re.I)
N_BOOT = 2000


# ---------------------------------------------------------------- loading

def load(path: Path) -> dict | None:
    if not path.exists():
        return None
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    if "_500" in path.name and len(rows) < 500:  # eval still being written
        return None
    return {r["unique_id"]: r for r in rows}


def norm_ans(p: str) -> str:
    s = p.strip().rstrip(".")
    for a, b in [(r"\left", ""), (r"\right", ""), (r"\!", ""), (r"\dfrac", r"\frac"), (r"\tfrac", r"\frac"),
                 ("^\\circ", ""), ("^{\\circ}", ""), ("$", "")]:
        s = s.replace(a, b)
    s = re.sub(r"\\text\{\s*([^{}]*)\}", r"\1", s)
    return re.sub(r"\s+", "", s)


def ans_key(x: dict) -> str | None:
    """All graded-correct answers are one class; others by normalized string; None if no answer."""
    if x.get("pred") in (None, ""):
        return None
    return "<GOLD>" if x["correct"] else norm_ans(str(x["pred"]))


def per_problem(rows: dict) -> dict:
    out = {}
    for uid, r in rows.items():
        s = r["samples"]
        ans = [x for x in s if x.get("pred") not in (None, "")]
        out[uid] = {
            "p": sum(x["correct"] for x in s) / len(s),
            "a": len(ans) / len(s),
            "n_ans": len(ans),
            "n": len(s),
            "q": (sum(x["correct"] for x in ans) / len(ans)) if ans else None,
            "cap": sum(x.get("finish_reason") == "length" for x in s) / len(s),
            "tok": sum(x.get("n_tokens", 0) for x in s) / len(s),
            "code": sum(bool(CODE_RE.search(x.get("text", ""))) for x in s) / len(s),
            "code_ans": (sum(bool(CODE_RE.search(x.get("text", ""))) for x in ans) / len(ans)) if ans else None,
            "keys": [ans_key(x) for x in s],
        }
    return out


# ---------------------------------------------------------------- stats helpers

def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def quantile(xs, q):
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def ci(xs):
    return (quantile(xs, 0.025), quantile(xs, 0.975))


def solve(A, b):
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[piv] = M[piv], M[c]
        if abs(M[c][c]) < 1e-12:
            return None
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                M[r] = [a - f * bb for a, bb in zip(M[r], M[c])]
    return [M[i][n] / M[i][i] for i in range(n)]


def ols(X, y):
    k = len(X[0])
    A = [[sum(x[i] * x[j] for x in X) for j in range(k)] for i in range(k)]
    b = [sum(x[i] * yy for x, yy in zip(X, y)) for i in range(k)]
    return solve(A, b)


def resid(X, y):
    beta = ols(X, y)
    return [yy - sum(bi * xi for bi, xi in zip(beta, x)) for x, yy in zip(X, y)]


def pearson(x, y):
    mx, my = mean(x), mean(y)
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx and sy else float("nan")


# ---------------------------------------------------------------- Q2 decomposition

def stratified(new: dict, old: dict, ids: list) -> dict:
    n = len(ids)
    ta, tq, shared = 0.0, 0.0, 0
    per_a, per_q = {}, {}
    for i in ids:
        o, w = old[i], new[i]
        q_ref = o["q"] if o["q"] is not None else (w["q"] or 0.0)
        per_a[i] = (w["a"] - o["a"]) * q_ref
        per_q[i] = w["a"] * (w["q"] - o["q"]) if (o["n_ans"] >= MIN_ANS and w["n_ans"] >= MIN_ANS) else 0.0
        shared += o["n_ans"] >= MIN_ANS and w["n_ans"] >= MIN_ANS
    total = sum(new[i]["p"] - old[i]["p"] for i in ids) / n
    a, q = sum(per_a.values()) / n, sum(per_q.values()) / n
    return {"total": total, "from_answering": a, "from_accuracy": q, "residual": total - a - q,
            "answering_share": a / total if total else float("nan"), "n_shared": shared,
            "_per_a": per_a, "_per_q": per_q}


def paired_boot_diff(d1: dict, d2: dict, ids: list, rng: random.Random) -> tuple:
    diffs = [d1[i] - d2[i] for i in ids]
    point = mean(diffs)
    boots = []
    for _ in range(N_BOOT):
        s = [diffs[rng.randrange(len(diffs))] for _ in diffs]
        boots.append(sum(s) / len(s))
    return point, ci(boots)


# ---------------------------------------------------------------- Q3 memorization

def mem_scores(probe_path: Path) -> dict | None:
    if not probe_path.exists():
        return None
    out = {}
    for line in probe_path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        fr = [r[k] for k in ("p40", "p60", "p80") if k in r and "rouge_l" in r[k]]
        if len(fr) < 3:
            continue
        out[r["unique_id"]] = {
            "M_rouge": sum(f["rouge_l"] for f in fr) / 3,
            "exact_trunc60": float(r["p60"].get("exact_trunc", r["p60"].get("exact", False))),
            "ans40": float(r["p40"]["answer_correct"]),
        }
    return out


def mem_regression(outcome: dict, base_p: dict, score: dict, ids: list, rng: random.Random) -> dict:
    ids = [i for i in ids if i in score]
    X = [[1.0, score[i], base_p[i], base_p[i] ** 2] for i in ids]
    y = [outcome[i] for i in ids]
    beta = ols(X, y)
    if beta is None:
        return {"b1": float("nan"), "n": len(ids), "note": "singular (score has no variance?)"}
    Z = [[1.0, base_p[i], base_p[i] ** 2] for i in ids]
    rpart = pearson(resid(Z, y), resid(Z, [score[i] for i in ids]))
    boots = []
    for _ in range(N_BOOT):
        idx = [rng.randrange(len(ids)) for _ in ids]
        b = ols([X[k] for k in idx], [y[k] for k in idx])
        if b is not None:
            boots.append(b[1])
    lo, hi = ci(boots)
    p_two = 2 * min(sum(b <= 0 for b in boots), sum(b >= 0 for b in boots)) / len(boots)
    return {"b1": beta[1], "ci": [lo, hi], "p_boot": min(1.0, p_two), "partial_r": rpart, "n": len(ids),
            "_boots": boots}


# ---------------------------------------------------------------- Q4 sharpening

def majority(keys: list) -> str | None:
    k = [x for x in keys if x is not None]
    return Counter(k).most_common(1)[0][0] if k else None


def agreement(keys: list, maj: str | None) -> float | None:
    k = [x for x in keys if x is not None]
    return (sum(x == maj for x in k) / len(k)) if (k and maj is not None) else None


def sharpening(base: dict, model: dict, ids: list, rng: random.Random) -> dict:
    maj64 = {i: majority(base[i]["keys"]) for i in ids}
    majacc = {i: float(maj64[i] == "<GOLD>") for i in ids}
    half = {i: majority(base[i]["keys"][:32]) for i in ids}
    diffs = [model[i]["p"] - majacc[i] for i in ids]
    boots = [mean([diffs[rng.randrange(len(diffs))] for _ in diffs]) for _ in range(N_BOOT)]
    wrong = [i for i in ids if half[i] is not None and half[i] != "<GOLD>"]
    right = [i for i in ids if half[i] == "<GOLD>"]
    return {
        "base_maj64": mean(majacc.values()),
        "model_pass1": mean(model[i]["p"] for i in ids),
        "model_minus_maj64": mean(diffs), "ci": list(ci(boots)),
        "agree_base_heldout": mean(agreement(base[i]["keys"][32:], half[i]) for i in ids),
        "agree_model": mean(agreement(model[i]["keys"], half[i]) for i in ids),
        "n_base_maj_wrong": len(wrong),
        "on_maj_wrong": {
            "agree_base_heldout": mean(agreement(base[i]["keys"][32:], half[i]) for i in wrong),
            "agree_model": mean(agreement(model[i]["keys"], half[i]) for i in wrong),
            "pass1_base_heldout": mean(sum(k == "<GOLD>" for k in base[i]["keys"][32:]) / 32 for i in wrong),
            "pass1_model": mean(model[i]["p"] for i in wrong),
        },
        "on_maj_right": {
            "pass1_base_heldout": mean(sum(k == "<GOLD>" for k in base[i]["keys"][32:]) / 32 for i in right),
            "pass1_model": mean(model[i]["p"] for i in right),
        },
    }


# ---------------------------------------------------------------- main

def summary(pp: dict, ids: list) -> dict:
    return {k: mean(pp[i][k] for i in ids) for k in ("p", "a", "q", "cap", "tok", "code", "code_ans")}


def strip_private(d):
    if isinstance(d, dict):
        return {k: strip_private(v) for k, v in d.items() if not k.startswith("_")}
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="smoke test on 1.5B 150-problem files")
    args = ap.parse_args()
    rng = random.Random(0)

    if args.test:
        files = {("base", h): RES / "base_dec_plain_150.jsonl" for h in HARNESSES}
        for c, f in zip(CKPTS, ["grpo_edge_random_v2_s0_ni2_pragya_150_full.jsonl",
                                "grpo_edge_random_v2_s2_pragya_150_full.jsonl",
                                "grpo_edge_v2_s0_pragya_150_full.jsonl",
                                "grpo_edge_termination_v2_s17_pragya_150.jsonl"]):
            for h in HARNESSES:
                files[(c, h)] = RES / f
        probe = RES / "contamination_probe.jsonl"
        probe_other = None
        out_path = RES / "scratch_shao7b_test.json"
    else:
        files = {("base", h): RES / f"base7b_{h}_500.jsonl" for h in HARNESSES}
        for c in CKPTS:
            for h in HARNESSES:
                files[(c, h)] = RES / f"shao7b_{c}_{h}_500.jsonl"
        probe = RES / "contamination_probe_7b.jsonl"
        probe_other = RES / "contamination_probe_1p5b_v2.jsonl"
        out_path = RES / "shao7b_analysis.json"

    data, missing = {}, []
    for key, f in files.items():
        rows = load(f)
        if rows is None:
            missing.append(f.name)
        else:
            data[key] = per_problem(rows)
    out: dict = {"missing": missing, "q1": {}, "q2": {}, "q3": {}, "q4": {}, "q5": {}}
    if missing:
        print("missing:", ", ".join(sorted(set(missing))), "\n")

    # Q1 / Q5 summaries
    print("Q1/Q5  pass@1, answer rate, accuracy|answered, cap, tokens, code, code|answered")
    for h in HARNESSES:
        if ("base", h) not in data:
            continue
        ids = sorted(data[("base", h)])
        print(f"  [{h}]  n={len(ids)}")
        for m in ["base"] + CKPTS:
            if (m, h) not in data:
                continue
            s = summary(data[(m, h)], ids)
            g = s["p"] - summary(data[("base", h)], ids)["p"]
            print(f"    {m:10s} p {s['p']:.3f} ({g:+.3f})  a {s['a']:.3f}  q {s['q']:.3f}  cap {s['cap']:.3f}"
                  f"  tok {s['tok']:5.0f}  code {s['code']:.3f}  code|ans {s['code_ans']:.3f}")
            out["q1"][f"{m}/{h}"] = {**s, "gain": g}
    print(f"  reported (Shao, greedy, end of training): {REPORTED}\n")

    # Q2 decomposition
    print("Q2  stratified decomposition vs Base: total = answering + accuracy + residual")
    for h in SAMPLED:
        if ("base", h) not in data:
            continue
        base = data[("base", h)]
        ids = sorted(base)
        decs = {}
        for m in CKPTS:
            if (m, h) not in data:
                continue
            d = stratified(data[(m, h)], base, ids)
            decs[m] = d
            print(f"  [{h}] {m:10s} {d['total']:+.4f} = {d['from_answering']:+.4f} + {d['from_accuracy']:+.4f}"
                  f" + {d['residual']:+.4f}   answering share {d['answering_share']:.0%}  (q on {d['n_shared']})")
            out["q2"][f"{m}/{h}"] = d
        for m in ("random150", "random100", "gt150"):
            if m in decs and "format150" in decs:
                pt, (lo, hi) = paired_boot_diff(decs[m]["_per_q"], decs["format150"]["_per_q"], ids, rng)
                pa, (alo, ahi) = paired_boot_diff(decs[m]["_per_a"], decs["format150"]["_per_a"], ids, rng)
                print(f"     {m} - format150: accuracy term {pt:+.4f} [{lo:+.4f}, {hi:+.4f}],"
                      f" answering term {pa:+.4f} [{alo:+.4f}, {ahi:+.4f}]")
                out["q2"][f"{m}-format150/{h}"] = {"accuracy_diff": pt, "accuracy_ci": [lo, hi],
                                                   "answering_diff": pa, "answering_ci": [alo, ahi]}
    print()

    # Q3 memorization
    score = mem_scores(probe)
    if score is None:
        print(f"Q3  probe {probe.name} missing\n")
    else:
        M = {i: v["M_rouge"] for i, v in score.items()}
        dist = sorted(M.values())
        print(f"Q3  memorization score ({probe.name}, n={len(score)}): M_rouge median {quantile(dist, .5):.3f}"
              f" IQR [{quantile(dist, .25):.3f}, {quantile(dist, .75):.3f}];"
              f" exact_trunc@60 {mean(v['exact_trunc60'] for v in score.values()):.3f};"
              f" answer@40 {mean(v['ans40'] for v in score.values()):.3f}")
        out["q3"]["score_dist"] = {"median": quantile(dist, .5), "q25": quantile(dist, .25),
                                   "q75": quantile(dist, .75),
                                   "exact_trunc60": mean(v["exact_trunc60"] for v in score.values()),
                                   "ans40": mean(v["ans40"] for v in score.values())}
        if probe_other is not None:
            so = mem_scores(probe_other)
            if so:
                d2 = sorted(v["M_rouge"] for v in so.values())
                print(f"    1.5B: M_rouge median {quantile(d2, .5):.3f} IQR [{quantile(d2, .25):.3f},"
                      f" {quantile(d2, .75):.3f}]; exact_trunc@60 {mean(v['exact_trunc60'] for v in so.values()):.3f};"
                      f" answer@40 {mean(v['ans40'] for v in so.values()):.3f}")
                out["q3"]["score_dist_1p5b"] = {"median": quantile(d2, .5),
                                                "exact_trunc60": mean(v["exact_trunc60"] for v in so.values()),
                                                "ans40": mean(v["ans40"] for v in so.values())}
        print("    gain_i = b0 + b1*M_i + b2*p_i + b3*p_i^2   (bootstrap over problems)")
        for h in SAMPLED:
            if ("base", h) not in data:
                continue
            base = data[("base", h)]
            ids = sorted(base)
            bp = {i: base[i]["p"] for i in ids}
            for sname in ("M_rouge", "exact_trunc60", "ans40"):
                sc = {i: v[sname] for i, v in score.items()}
                regs = {}
                for m in CKPTS:
                    if (m, h) not in data:
                        continue
                    gain = {i: data[(m, h)][i]["p"] - bp[i] for i in ids}
                    r = mem_regression(gain, bp, sc, ids, rng)
                    regs[m] = r
                    tag = f"{m}/{h}/{sname}"
                    if "ci" in r:
                        print(f"    [{h}] {sname:13s} {m:10s} b1 {r['b1']:+.4f} [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}]"
                              f" p {r['p_boot']:.3f}  partial r {r['partial_r']:+.3f}")
                    out["q3"][tag] = r
                    if sname == "M_rouge":
                        dec = stratified(data[(m, h)], base, ids)
                        ra = mem_regression(dec["_per_a"], bp, sc, ids, rng)
                        out["q3"][tag + "/answering_term"] = ra
                        if "ci" in ra:
                            print(f"    {'':>27s} answering-term outcome: b1 {ra['b1']:+.4f}"
                                  f" [{ra['ci'][0]:+.4f}, {ra['ci'][1]:+.4f}]")
                if "random150" in regs and "format150" in regs and "_boots" in regs["random150"]:
                    # paired: same problem resamples needed; recompute jointly
                    ids2 = [i for i in ids if i in sc]
                    g_r = {i: data[("random150", h)][i]["p"] - bp[i] for i in ids2}
                    g_f = {i: data[("format150", h)][i]["p"] - bp[i] for i in ids2}
                    diff = {i: g_r[i] - g_f[i] for i in ids2}
                    r = mem_regression(diff, bp, sc, ids2, rng)
                    if "ci" in r:
                        print(f"    [{h}] {sname:13s} random150-format150 b1 {r['b1']:+.4f}"
                              f" [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}] p {r['p_boot']:.3f}")
                    out["q3"][f"random150-format150/{h}/{sname}"] = r
        # Holm over the three scores for P3a (random150, primary harness)
        ps = {sn: out["q3"].get(f"random150/shaotmpl/{sn}", {}).get("p_boot") for sn in ("M_rouge", "exact_trunc60", "ans40")}
        ps = {k: v for k, v in ps.items() if v is not None}
        if ps:
            order = sorted(ps, key=ps.get)
            adj, run = {}, 0.0
            for r, k in enumerate(order):
                run = max(run, min(1.0, (len(order) - r) * ps[k]))
                adj[k] = run
            print("    P3a Holm-adjusted p (random150, shaotmpl):", {k: round(v, 4) for k, v in adj.items()})
            out["q3"]["p3a_holm"] = adj
        print()

    # Q4 sharpening
    print("Q4  sharpening: model pass@1 vs Base maj@64; agreement with Base's majority (from samples 1-32)")
    for h in SAMPLED:
        if ("base", h) not in data:
            continue
        base = data[("base", h)]
        ids = sorted(base)
        for m in CKPTS:
            if (m, h) not in data:
                continue
            s = sharpening(base, data[(m, h)], ids, rng)
            w = s["on_maj_wrong"]
            print(f"  [{h}] {m:10s} pass@1 {s['model_pass1']:.3f} vs maj@64 {s['base_maj64']:.3f}"
                  f" ({s['model_minus_maj64']:+.3f} [{s['ci'][0]:+.3f}, {s['ci'][1]:+.3f}]);"
                  f" agreement {s['agree_base_heldout']:.3f} -> {s['agree_model']:.3f};"
                  f" on {s['n_base_maj_wrong']} maj-wrong problems: agree {w['agree_base_heldout']:.3f} ->"
                  f" {w['agree_model']:.3f}, pass@1 {w['pass1_base_heldout']:.3f} -> {w['pass1_model']:.3f}")
            out["q4"][f"{m}/{h}"] = s
    out_path.write_text(json.dumps(strip_private(out), indent=1) + "\n")
    print(f"\nsaved {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
