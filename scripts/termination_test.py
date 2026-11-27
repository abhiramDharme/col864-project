"""Pre-registered parts B and C (results/prereg_termination.md), plus the easy-prompt cell and the 7B base eval.

H1: mask_truncated_completions=True shrinks the seed spread of the pass@1 gain
    (one-sided F-test, B n=16 vs mask=False n=32; Brown-Forsythe and bootstrap SD-ratio CI as robustness).
H2: in arm A, S = token-weighted mean advantage on truncated training completions predicts the gain
    negatively (one-sided permutation test).
Spreads and correlations do not depend on the Base reference. Mean gains are reported against both
the PRAGYA re-run of Base (same environment, primary from here on) and the Colab Base file.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
RW = "grpo_edge_random_v2"


# ---------------------------------------------------------------- F distribution without scipy
def _betacf(a, b, x, itmax=500, eps=3e-14):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(c) > 1e-300 else 1e300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(c) > 1e-300 else 1e300
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1 - x) / b


def f_sf(f, d1, d2):
    """P(F > f) for F(d1, d2)."""
    return 1.0 - betainc(d1 / 2, d2 / 2, d1 * f / (d1 * f + d2))


# ---------------------------------------------------------------- helpers
def mean(x):
    return sum(x) / len(x)


def var(x):
    m = mean(x)
    return sum((v - m) ** 2 for v in x) / (len(x) - 1)


def sd(x):
    return math.sqrt(var(x))


def pearson(x, y):
    mx, my = mean(x), mean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    return sxy / math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))


T975 = {3: 3.182, 7: 2.365, 15: 2.131, 31: 2.040}


def tci(x):
    m, s = mean(x), sd(x)
    hw = T975.get(len(x) - 1, 2.0) * s / math.sqrt(len(x))
    return m, s, m - hw, m + hw


def evalfile(tag):
    for suf in ("_150.jsonl",):
        p = RES / f"{tag}{suf}"
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        assert len(rows) == 150, tag
        n = sum(len(r["samples"]) for r in rows)
        p1 = sum(r["n_correct"] / r["n_samples"] for r in rows) / 150
        has_text = "text" in rows[0]["samples"][0] and all("text" in s for s in rows[0]["samples"])
        ans = sum(sum(s.get("pred") not in (None, "") for s in r["samples"]) / len(r["samples"]) for r in rows) / 150
        cap = (sum(sum(s.get("finish_reason") == "length" for s in r["samples"]) / len(r["samples"]) for r in rows) / 150
               if "finish_reason" in rows[0]["samples"][0] else None)
        tok = (sum(sum(s.get("n_tokens", 0) for s in r["samples"]) / len(r["samples"]) for r in rows) / 150
               if "n_tokens" in rows[0]["samples"][0] else None)
        return {"pass1": p1, "answer_rate": ans, "cap": cap, "tokens": tok, "full_text": has_text}


def complog(tag):
    """Training-time statistics from results/completion_log/<tag>.jsonl."""
    num_w = den_w = 0.0
    adv_tr, n_tr, n_all, len_all = [], 0, 0, 0
    pos_tr_tokens = 0
    for line in (RES / "completion_log" / f"{tag}.jsonl").read_text().splitlines():
        d = json.loads(line)
        for L, t, a in zip(d["len"], d["trunc"], d["adv"]):
            n_all += 1
            len_all += L
            if t:
                n_tr += 1
                adv_tr.append(a)
                num_w += a * L
                den_w += L
    return {"S": num_w / den_w if den_w else 0.0, "mean_adv_trunc": mean(adv_tr) if adv_tr else 0.0,
            "trunc_rate": n_tr / n_all, "mean_len": len_all / n_all, "n_completions": n_all}


def perm_p_one_sided(x, y, sign=-1, n=20000, seed=0):
    rng = random.Random(seed)
    r0 = pearson(x, y)
    yy = list(y)
    hits = 0
    for _ in range(n):
        rng.shuffle(yy)
        hits += (sign * pearson(x, yy)) >= sign * r0 - 1e-12
    return r0, (hits + 1) / (n + 1)


def brown_forsythe(a, b):
    def dev(x):
        s = sorted(x)
        med = (s[len(s) // 2] + s[(len(s) - 1) // 2]) / 2
        return [abs(v - med) for v in x]
    za, zb = dev(a), dev(b)
    allz = za + zb
    gm = mean(allz)
    ssb = len(za) * (mean(za) - gm) ** 2 + len(zb) * (mean(zb) - gm) ** 2
    ssw = sum((v - mean(za)) ** 2 for v in za) + sum((v - mean(zb)) ** 2 for v in zb)
    F = ssb / (ssw / (len(allz) - 2))
    p2 = f_sf(F, 1, len(allz) - 2)
    return F, p2, mean(za) - mean(zb)


def boot_sd_ratio(a, b, n=20000, seed=1):
    rng = random.Random(seed)
    rs = []
    for _ in range(n):
        ra = [rng.choice(a) for _ in a]
        rb = [rng.choice(b) for _ in b]
        if sd(rb) > 0:
            rs.append(sd(ra) / sd(rb))
    rs.sort()
    return rs[int(0.025 * len(rs))], rs[int(0.975 * len(rs)) - 1]


def main() -> None:
    base_pr = evalfile("base_dec_plain")
    colab = sum(json.loads(l)["n_correct"] / 64 for l in (RES / "base.jsonl").read_text().splitlines() if l.strip()) / 150
    b0 = base_pr["pass1"]
    print(f"Base pass@1: PRAGYA re-run {b0:.4f} (primary reference), Colab {colab:.4f}; "
          f"answer rate {base_pr['answer_rate']:.3f}, cap {base_pr['cap']:.3f}\n")

    arms = {
        "ni1_old (s0,2-16)": [f"{RW}_s{s}_pragya" for s in [0] + list(range(2, 17))],
        "A logged (s17-32)": [f"{RW}_s{s}_logged_pragya" for s in range(17, 33)],
        "B masktrunc (s17-32)": [f"{RW}_s{s}_masktrunc_pragya" for s in range(17, 33)],
        "C termination (s17-20)": [f"grpo_edge_termination_v2_s{s}_pragya" for s in range(17, 21)],
        "easy coin-flip (s17-24)": [f"grpo_easy_random_v2_s{s}_pragya" for s in range(17, 25)],
        "Edge v2 true reward": ["grpo_edge_v2_s0_pragya", "grpo_edge_v2_s2_pragya"],
    }
    E = {a: [evalfile(t) for t in ts] for a, ts in arms.items()}
    G = {a: [e["pass1"] - b0 for e in es] for a, es in E.items()}
    out = {"base_pragya": base_pr, "base_colab": colab, "arms": {}}

    print(f"{'arm':26s}{'n':>3s}{'mean gain':>10s}{'(vs Colab)':>11s}{'SD':>7s}{'95% CI':>18s}{'dAnswer':>9s}{'train trunc':>12s}")
    for a, g in G.items():
        m, s, lo, hi = tci(g) if len(g) > 2 else (mean(g), sd(g), float('nan'), float('nan'))
        da = mean([e["answer_rate"] for e in E[a]]) - base_pr["answer_rate"]
        tr = None
        if a not in ("ni1_old (s0,2-16)", "Edge v2 true reward"):
            tr = mean([complog(t)["trunc_rate"] for t in arms[a]])
        print(f"{a:26s}{len(g):3d}{m:+10.4f}{m + b0 - colab:+11.4f}{s:7.4f}   [{lo:+.3f}, {hi:+.3f}]{da:+9.3f}"
              f"{(f'{tr:12.3f}' if tr is not None else ''):>12s}")
        out["arms"][a] = {"runs": arms[a], "gains_vs_pragya_base": g, "mean": m, "sd": s, "ci95": [lo, hi],
                          "d_answer_rate": da, "train_trunc_rate": tr}

    # ---- H1
    nomask = G["ni1_old (s0,2-16)"] + G["A logged (s17-32)"]
    mask = G["B masktrunc (s17-32)"]
    F = var(nomask) / var(mask)
    p_f = f_sf(F, len(nomask) - 1, len(mask) - 1)
    bf_F, bf_p2, bf_dir = brown_forsythe(nomask, mask)
    bf_p1 = bf_p2 / 2 if bf_dir > 0 else 1 - bf_p2 / 2
    lo, hi = boot_sd_ratio(mask, nomask)
    ratio = sd(mask) / sd(nomask)
    print(f"\nH1 (primary): SD mask {sd(mask):.4f} (n={len(mask)}) vs no-mask {sd(nomask):.4f} (n={len(nomask)}); "
          f"SD ratio {ratio:.2f}, bootstrap 95% CI [{lo:.2f}, {hi:.2f}]")
    print(f"   one-sided F = {F:.2f}, df=({len(nomask) - 1},{len(mask) - 1}), p = {p_f:.4f} -> "
          f"{'PASS' if p_f < 0.05 else 'NOT significant'}; 'shrinks a lot' (ratio <= 0.5): {'yes' if ratio <= 0.5 else 'no'}")
    print(f"   Brown-Forsythe one-sided p = {bf_p1:.4f}")
    A, B = G["A logged (s17-32)"], mask
    Fs = var(A) / var(B)
    print(f"   secondary A vs B (16 vs 16): SD {sd(A):.4f} vs {sd(B):.4f}, one-sided F p = {f_sf(Fs, 15, 15):.4f}")
    out["H1"] = {"sd_mask": sd(mask), "sd_nomask": sd(nomask), "ratio": ratio, "boot_ci": [lo, hi], "F": F,
                 "p_one_sided": p_f, "bf_p_one_sided": bf_p1, "secondary_A_vs_B_p": f_sf(Fs, 15, 15)}

    # ---- H2
    print("\nH2 (mechanism): per-run S = token-weighted mean advantage on truncated training completions")
    out["H2"] = {}
    for a in ["A logged (s17-32)", "B masktrunc (s17-32)"]:
        cl = [complog(t) for t in arms[a]]
        S = [c["S"] for c in cl]
        U = [c["mean_adv_trunc"] for c in cl]
        g = G[a]
        dA = [e["answer_rate"] - base_pr["answer_rate"] for e in E[a]]
        r, p = perm_p_one_sided(S, g, sign=-1)
        ru, pu = perm_p_one_sided(U, g, sign=-1)
        rA = pearson(S, dA)
        tag = "primary" if a.startswith("A") else "contrast (masked: predicted no relation)"
        print(f"  {a:22s} corr(S, gain) = {r:+.2f} (one-sided p {p:.4f}); unweighted {ru:+.2f} (p {pu:.4f}); "
              f"corr(S, d answer rate) = {rA:+.2f}   [{tag}]")
        print(f"     S range [{min(S):+.3f}, {max(S):+.3f}], training trunc rate {mean([c['trunc_rate'] for c in cl]):.3f}")
        out["H2"][a] = {"S": S, "gain": g, "r": r, "p_one_sided": p, "r_unweighted": ru, "p_unweighted": pu,
                        "r_S_answer": rA}

    # ---- answer-rate link holds within each arm?
    print("\ncorr(d answer rate, gain) within each arm")
    for a in ["A logged (s17-32)", "B masktrunc (s17-32)", "easy coin-flip (s17-24)"]:
        dA = [e["answer_rate"] - base_pr["answer_rate"] for e in E[a]]
        print(f"  {a:26s} r = {pearson(dA, G[a]):+.2f}   SD of d answer rate {sd(dA):.3f}")

    # ---- easy vs edge (coin flip)
    ge, gz = nomask, G["easy coin-flip (s17-24)"]
    se = math.sqrt(var(ge) / len(ge) + var(gz) / len(gz))
    d = mean(gz) - mean(ge)
    print(f"\nEasy vs Edge prompts (coin flip): {mean(gz):+.4f} vs {mean(ge):+.4f}; diff {d:+.4f} "
          f"[{d - 2.1 * se:+.4f}, {d + 2.1 * se:+.4f}] (Welch, approx t 2.1); SD {sd(gz):.4f} vs {sd(ge):.4f}")
    out["easy_vs_edge"] = {"diff": d, "se": se}

    # ---- 7B base
    b7 = evalfile("base7b")
    print(f"\nQwen2.5-Math-7B base (plain decoding): pass@1 {b7['pass1']:.4f}, answer rate {b7['answer_rate']:.3f}, "
          f"cap {b7['cap']:.3f}, mean tokens {b7['tokens']:.0f}")
    print(f"Qwen2.5-Math-1.5B base (same env)  : pass@1 {b0:.4f}, answer rate {base_pr['answer_rate']:.3f}, "
          f"cap {base_pr['cap']:.3f}, mean tokens {base_pr['tokens']:.0f}")
    out["base7b"] = b7
    (RES / "termination_test.json").write_text(json.dumps(out, indent=2) + "\n")
    print("\nsaved results/termination_test.json")


if __name__ == "__main__":
    main()
