"""Pre-registered template sweep (results/prereg_template_sweep.md).

Q1 per-template and best-template gains; Q2 transfer to templates not used in training; Q4 trajectory and
other spurious rewards; Q3 step 1 (1.5B Base go/no-go).

Grading (primary): last \\boxed{} if present, else the text after the last "answer is"; then answers_equal.
Boxed-only grading (the stored "correct" field) is also reported. Partial files are skipped.

Run with the col864 env (needs sympy):  python scripts/template_sweep.py
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT))
from col864_eval.grade import answers_equal, extract_boxed  # noqa: E402

TEMPLATES = ["ours", "shaotmpl", "none", "sober", "fs4"]
TRAIN_T = "shaotmpl"  # Shao et al. trained every released checkpoint with qwen25-math-cot
MODELS_7B = ["base", "random150", "random100", "incorrect150", "majority150",
             "format50", "format100", "format150", "gt50", "gt100", "gt150"]
N_BOOT = 2000
ANS_RE = re.compile(r"answer is[:\s]*(.+)", re.I)


def lenient_pred(text: str) -> str | None:
    b = extract_boxed(text)
    if b is not None:
        return b
    m = list(ANS_RE.finditer(text))
    if not m:
        return None
    s = m[-1].group(1).split("\n")[0].strip()
    if s.startswith("$"):  # "$12$. I hope it is correct" -> "12"
        s = s[1:].split("$")[0]
    else:
        s = re.split(r"\.\s|\s+I hope", s)[0]
    s = s.strip().rstrip(".").strip()
    while s.endswith("}") and s.count("}") > s.count("{"):  # few-shot example 1 has a stray "}"
        s = s[:-1]
    return s or None


_cache: dict = {}


def load(path: Path, n_expected: int) -> dict | None:
    """Per-problem arrays: strict correct, lenient correct, answered (lenient), capped."""
    if path in _cache:
        return _cache[path]
    if not path.exists():
        return None
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    if len(rows) < n_expected:
        return None
    out = {}
    for r in rows:
        strict, len_c, ans, cap = [], [], [], []
        for s in r["samples"]:
            strict.append(bool(s["correct"]))
            if s.get("pred") not in (None, ""):
                p, c = s["pred"], bool(s["correct"])
            else:
                p = lenient_pred(s.get("text", ""))
                c = bool(p) and answers_equal(p, r["answer"])
            len_c.append(c)
            ans.append(p not in (None, ""))
            cap.append(s.get("finish_reason") == "length")
        n = len(strict)
        out[r["unique_id"]] = {"strict": sum(strict) / n, "p": sum(len_c) / n, "a": sum(ans) / n,
                               "cap": sum(cap) / n}
    _cache[path] = out
    return out


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def q(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


DATASETS = {"math500": ("500", 500), "mph": ("mph_279", 279), "mps": ("mps_279", 279)}
DATA = "math500"


def fname7(model: str, t: str) -> Path:
    sfx, _ = DATASETS[DATA]
    return RES / (f"base7b_{t}_{sfx}.jsonl" if model == "base" else f"shao7b_{model}_{t}_{sfx}.jsonl")


def main() -> None:
    global DATA
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=list(DATASETS), default="math500")
    DATA = ap.parse_args().data
    n_exp = DATASETS[DATA][1]
    rng = random.Random(0)
    out: dict = {"q3_step1": {}, "pass1": {}, "gain": {}, "best": {}, "transfer": {}, "p2": {}}

    # ---------------- Q3 step 1: 1.5B Base on the 150-problem protocol subset
    files15 = {"ours": "base_dec_plain_150.jsonl", "shaotmpl": "base15_shaotmpl_150.jsonl",
               "none": "base15_none_150.jsonl", "sober": "base15_sober_150.jsonl", "fs4": "base15_fs4_150.jsonl"}
    print("Q3 step 1: 1.5B Base, 150 problems  (pass@1 lenient / boxed-only, answer rate, cap rate)")
    b15 = {t: load(RES / f, 150) for t, f in files15.items()}
    for t, d in b15.items():
        if d is None:
            print(f"  {t:9s} pending")
            continue
        s = {k: mean(v[k] for v in d.values()) for k in ("p", "strict", "a", "cap")}
        out["q3_step1"][t] = s
        print(f"  {t:9s} {s['p']:.3f} / {s['strict']:.3f}  a {s['a']:.3f}  cap {s['cap']:.3f}")
    if b15["ours"] and b15["shaotmpl"]:
        o, s = out["q3_step1"]["ours"], out["q3_step1"]["shaotmpl"]
        go = s["p"] < o["p"] and s["cap"] > o["cap"]
        out["q3_step1"]["go"] = go
        print(f"  GO/NO-GO (Shao template lower pass@1 AND higher cap than qwen-boxed): {'GO' if go else 'NO-GO'}")
    print()

    # ---------------- 7B tables
    data = {(m, t): load(fname7(m, t), n_exp) for m in MODELS_7B for t in TEMPLATES}
    have = {k for k, v in data.items() if v is not None}
    print(f"7B pass@1 (lenient), {DATA}, 64 samples; '-' = pending")
    print(f"  {'model':13s}" + "".join(f"{t:>10s}" for t in TEMPLATES))
    for m in MODELS_7B:
        cells = []
        for t in TEMPLATES:
            d = data[(m, t)]
            if d is None:
                cells.append(f"{'-':>10s}")
            else:
                v = mean(x["p"] for x in d.values())
                out["pass1"][f"{m}/{t}"] = {"p": v, "strict": mean(x["strict"] for x in d.values()),
                                            "a": mean(x["a"] for x in d.values()),
                                            "cap": mean(x["cap"] for x in d.values())}
                cells.append(f"{v:10.3f}")
        print(f"  {m:13s}" + "".join(cells))
    print()

    base = {t: data[("base", t)] for t in TEMPLATES}
    ids = sorted(next(v for v in base.values() if v) or {}) if any(base.values()) else []

    def gain_vec(m, t):
        return [data[(m, t)][i]["p"] - base[t][i]["p"] for i in ids]

    def boot_mean(vec):
        bs = []
        for _ in range(N_BOOT):
            bs.append(mean(vec[rng.randrange(len(vec))] for _ in vec))
        return q(bs, .025), q(bs, .975)

    print("Q1 per-template gain over Base [95% CI]")
    for m in MODELS_7B[1:]:
        cells = []
        for t in TEMPLATES:
            if (m, t) in have and ("base", t) in have:
                g = gain_vec(m, t)
                lo, hi = boot_mean(g)
                out["gain"][f"{m}/{t}"] = {"gain": mean(g), "ci": [lo, hi]}
                cells.append(f"{mean(g):+.3f} [{lo:+.3f},{hi:+.3f}]".rjust(26))
            else:
                cells.append(f"{'-':>26s}")
        if any(c.strip() != "-" for c in cells):
            print(f"  {m:13s}" + "".join(cells))
    print("  columns: " + ", ".join(TEMPLATES) + "\n")

    # best-template gain, max redone inside each bootstrap resample (only over templates available for both)
    print("Q1 best-template gain: max_t RL - max_t Base (templates available for both)")
    for m in MODELS_7B[1:]:
        ts = [t for t in TEMPLATES if (m, t) in have and ("base", t) in have]
        if len(ts) < 2:
            continue
        P = {t: [data[(m, t)][i]["p"] for i in ids] for t in ts}
        B = {t: [base[t][i]["p"] for i in ids] for t in ts}
        point = max(mean(P[t]) for t in ts) - max(mean(B[t]) for t in ts)
        bs = []
        for _ in range(N_BOOT):
            idx = [rng.randrange(len(ids)) for _ in ids]
            bs.append(max(mean(P[t][k] for k in idx) for t in ts) - max(mean(B[t][k] for k in idx) for t in ts))
        bt = max(ts, key=lambda t: mean(P[t]))
        bb = max(ts, key=lambda t: mean(B[t]))

        def split_diff(idx):
            idx = idx[:]
            rng.shuffle(idx)
            h = len(idx) // 2
            A, Bh = idx[:h], idx[h:]
            tr = max(ts, key=lambda t: sum(P[t][k] for k in A))
            tb = max(ts, key=lambda t: sum(B[t][k] for k in A))
            return mean(P[tr][k] for k in Bh) - mean(B[tb][k] for k in Bh)

        allk = list(range(len(ids)))
        sh_point = mean(split_diff(allk) for _ in range(1000))
        sh_bs = [split_diff([rng.randrange(len(ids)) for _ in ids]) for _ in range(1000)]
        out["best"][m] = {"split_half_gain": sh_point, "split_half_ci": [q(sh_bs, .025), q(sh_bs, .975)],
                          "insample_gain": point, "insample_ci": [q(bs, .025), q(bs, .975)],
                          "rl_best": bt, "base_best": bb, "templates": ts}
        print(f"  {m:13s} split-half {sh_point:+.3f} [{q(sh_bs, .025):+.3f}, {q(sh_bs, .975):+.3f}]"
              f"   in-sample {point:+.3f}   RL best {bt}, Base best {bb}   ({len(ts)} templates)")
    print()

    # Q2 transfer
    print(f"Q2 transfer ratio T_t = G_t / G_{TRAIN_T}; mean over off-training templates")
    off = [t for t in TEMPLATES if t != TRAIN_T]
    for m in MODELS_7B[1:]:
        if (m, TRAIN_T) not in have:
            continue
        g_tr = out["gain"].get(f"{m}/{TRAIN_T}", {}).get("gain")
        ts = [t for t in off if f"{m}/{t}" in out["gain"]]
        if not ts or not g_tr:
            continue
        ratios = {t: out["gain"][f"{m}/{t}"]["gain"] / g_tr for t in ts}
        out["transfer"][m] = {"ratios": ratios, "mean": mean(ratios.values()), "n_templates": len(ts)}
        print(f"  {m:13s} " + "  ".join(f"{t} {r:+.2f}" for t, r in ratios.items())
              + f"   mean {mean(ratios.values()):+.2f}")

    # P2a: paired bootstrap of mean transfer ratio, random150 vs gt150 (and format150)
    def tr_ratio(m, idx, ts):
        gtr = mean(data[(m, TRAIN_T)][ids[k]]["p"] - base[TRAIN_T][ids[k]]["p"] for k in idx)
        return mean(mean(data[(m, t)][ids[k]]["p"] - base[t][ids[k]]["p"] for k in idx) / gtr for t in ts)

    for other in ("gt150", "format150"):
        ts = [t for t in off if all((m, t) in have for m in ("random150", other, "base"))]
        if ts and all((m, TRAIN_T) in have for m in ("random150", other)):
            allk = list(range(len(ids)))
            point = tr_ratio("random150", allk, ts) - tr_ratio(other, allk, ts)
            bs = []
            for _ in range(N_BOOT // 4):  # 500 resamples: each is 2 x |ts| passes over 500 problems
                idx = [rng.randrange(len(ids)) for _ in ids]
                bs.append(tr_ratio("random150", idx, ts) - tr_ratio(other, idx, ts))
            out["p2"][f"P2a random150-{other}"] = {"diff": point, "ci": [q(bs, .025), q(bs, .975)],
                                                   "templates": ts}
            print(f"  P2a mean transfer ratio random150 - {other}: {point:+.2f} [{q(bs, .025):+.2f}, {q(bs, .975):+.2f}]"
                  f"  over {ts}")
    gts = [t for t in TEMPLATES if f"gt150/{t}" in out["gain"]]
    if gts:
        ok = all(out["gain"][f"gt150/{t}"]["ci"][0] > 0 for t in gts)
        out["p2"]["P2b gt150 CI>0 on all available"] = {"result": ok, "templates": gts}
        print(f"  P2b gt150 gain CI > 0 on all {len(gts)} available templates: {ok}")
    c = []
    for t in off:
        r, f = out["gain"].get(f"random150/{t}"), out["gain"].get(f"format150/{t}")
        if r and f:
            c.append((t, r["ci"][0] <= 0 or r["gain"] < f["gain"]))
    if c:
        out["p2"]["P2c"] = {"per_template": dict(c), "n_true": sum(v for _, v in c), "n": len(c)}
        print(f"  P2c random150 CI includes 0 or below format150: {sum(v for _, v in c)}/{len(c)} off-training templates")
    if "random150/none" in out["gain"]:
        g = out["gain"]["random150/none"]
        print(f"  Critical case (Wu): random150 under no template {g['gain']:+.3f} [{g['ci'][0]:+.3f}, {g['ci'][1]:+.3f}]")
    print()

    # Q4 trajectory: template-specific part = G_train - mean off-template G
    print("Q4 template-specific part of the gain (G_train - mean off-template G) by step")
    for fam in ("format", "gt"):
        for st in (50, 100, 150):
            m = f"{fam}{st}"
            if f"{m}/{TRAIN_T}" not in out["gain"]:
                continue
            ts = [t for t in off if f"{m}/{t}" in out["gain"]]
            if not ts:
                continue
            g_tr = out["gain"][f"{m}/{TRAIN_T}"]["gain"]
            g_off = mean(out["gain"][f"{m}/{t}"]["gain"] for t in ts)
            out.setdefault("q4", {})[m] = {"g_train": g_tr, "g_off": g_off, "specific": g_tr - g_off, "n_off": len(ts)}
            print(f"  {m:10s} train {g_tr:+.3f}  off-mean {g_off:+.3f}  specific {g_tr - g_off:+.3f}  ({len(ts)} off)")

    (RES / ("template_sweep.json" if DATA == "math500" else f"template_sweep_{DATA}.json")).write_text(json.dumps(out, indent=1) + "\n")
    print("\nsaved results/" + ("template_sweep.json" if DATA == "math500" else f"template_sweep_{DATA}.json"))


if __name__ == "__main__":
    main()
