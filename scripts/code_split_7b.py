"""7B Shao checkpoints: split each checkpoint's answers into code and text answers (re-scoring saved generations).

Code answer = an answered sample whose text contains a ```python / ```py block (CODE_RE in shao7b_analysis.py).
Answered = pred not empty (as code|answered in shao7b_analysis.py).
Columns: pass@1 (all samples, per-problem mean), code share (all samples; answered samples), code-answer accuracy,
text-answer accuracy (pooled over answered samples), and a within-problem difference (code acc - text acc on problems
with at least one answered sample of each kind; mean over those problems). 95% CIs: bootstrap over problems (2,000).
Writes results/code_split_7b.json.
"""
from __future__ import annotations
import json, random, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "results"
CODE_RE = re.compile(r"```\s*(python|py)\b", re.I)
RUNS = {"base": "base7b", "random": "shao7b_random150", "format": "shao7b_format150", "gt": "shao7b_gt150"}
HARNESS = {"shaotmpl": "Shao's template, 64 samples", "shaogreedy": "Shao's template, greedy", "ours": "our template, 64 samples"}


def load(fn):
    rows = {}
    for l in (R / fn).read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            S = []
            for s in r["samples"]:
                ans = s.get("pred") not in (None, "")
                S.append((ans, bool(CODE_RE.search(s.get("text", ""))), bool(s["correct"])))
            rows[r["unique_id"]] = S
    return rows


def stats(rows, ids):
    p = sum(sum(c for _, _, c in rows[u]) / len(rows[u]) for u in ids) / len(ids)
    code_all = sum(sum(k for _, k, _ in rows[u]) / len(rows[u]) for u in ids) / len(ids)
    A = [(k, c) for u in ids for a, k, c in rows[u] if a]
    nc = sum(k for k, _ in A); nt = len(A) - nc
    acc_c = sum(c for k, c in A if k) / nc if nc else float("nan")
    acc_t = sum(c for k, c in A if not k) / nt if nt else float("nan")
    diffs = []
    for u in ids:
        cs = [c for a, k, c in rows[u] if a and k]; ts = [c for a, k, c in rows[u] if a and not k]
        if cs and ts:
            diffs.append(sum(cs) / len(cs) - sum(ts) / len(ts))
    within = sum(diffs) / len(diffs) if diffs else float("nan")
    return dict(p=p, code_all=code_all, code_ans=nc / len(A), n_code=nc, n_text=nt, acc_code=acc_c, acc_text=acc_t,
                within=within, n_within=len(diffs))


def main():
    rng = random.Random(0)
    out = {}
    for h, hname in HARNESS.items():
        files = {k: f"{v}_{h}_500.jsonl" for k, v in RUNS.items()}
        if not all((R / f).exists() for f in files.values()):
            print("skip", h, [f for f in files.values() if not (R / f).exists()]); continue
        data = {k: load(f) for k, f in files.items()}
        ids = sorted(set.intersection(*[set(d) for d in data.values()]))
        out[h] = {}
        print(f"\n== {hname} ({len(ids)} problems)")
        print(f"{'':8s} {'pass@1':>7s} {'code(all)':>10s} {'code(ans)':>10s} {'acc code':>16s} {'acc text':>16s} {'within-problem code-text':>28s}")
        for k, rows in data.items():
            s = stats(rows, ids)
            bs = [stats(rows, [ids[rng.randrange(len(ids))] for _ in ids]) for _ in range(2000)]
            ci = {m: sorted(b[m] for b in bs)[50::1899][:2] for m in ("acc_code", "acc_text", "within")}
            s["ci"] = ci
            out[h][k] = s
            f = lambda m: f"{s[m]:.3f} [{ci[m][0]:.3f},{ci[m][1]:.3f}]"
            print(f"{k:8s} {s['p']:7.3f} {s['code_all']:10.3f} {s['code_ans']:10.3f} {f('acc_code'):>16s} {f('acc_text'):>16s}"
                  f"  {s['within']:+.3f} [{ci['within'][0]:+.3f},{ci['within'][1]:+.3f}] (n={s['n_within']})")
            print(f"{'':8s} answered samples: code {s['n_code']}, text {s['n_text']}")
    (R / "code_split_7b.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
