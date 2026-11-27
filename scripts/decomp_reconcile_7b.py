"""7B Shao checkpoints, Shao's template: reconcile answering-share decompositions of the pass@1 gain.

p = a * q (a = answer rate, q = accuracy among answered). Reports, for random/format/GT vs Base:
  answer counts; pooled answering term at Base q, trained q, midpoint; pooled four-part split
  p = a * (s*qc + (1-s)*qt) (s = code share among answered) as a Shapley average over the 24 orderings and as one
  sequential ordering; per-problem answering term at Base q (pre-registered, shao7b_analysis.py) and at trained q.
Writes results/decomp_reconcile_7b.json.
"""
from __future__ import annotations
import itertools, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "results"
CODE = re.compile(r"```\s*(python|py)\b", re.I)
KEYS = ["a", "s", "qc", "qt"]


def load(fn):
    d = {}
    for line in (R / fn).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            d[r["unique_id"]] = [(s.get("pred") not in (None, ""), bool(CODE.search(s.get("text", ""))), bool(s["correct"]))
                                 for s in r["samples"]]
    return d


def agg(D, ids):
    S = [x for u in ids for x in D[u]]; A = [x for x in S if x[0]]; nc = sum(x[1] for x in A)
    return dict(n=len(S), n_ans=len(A), a=len(A) / len(S), s=nc / len(A), q=sum(x[2] for x in A) / len(A),
                qc=sum(x[2] for x in A if x[1]) / nc, qt=sum(x[2] for x in A if not x[1]) / (len(A) - nc),
                p=sum(x[2] for x in S) / len(S))


def f(a, s, qc, qt):
    return a * (s * qc + (1 - s) * qt)


def main():
    B = load("base7b_shaotmpl_500.jsonl"); out = {}
    for name in ["random150", "format150", "gt150"]:
        M = load(f"shao7b_{name}_shaotmpl_500.jsonl"); ids = sorted(set(B) & set(M))
        b, m = agg(B, ids), agg(M, ids); tot = m["p"] - b["p"]
        sh = {k: 0.0 for k in KEYS}; perms = list(itertools.permutations(KEYS))
        for P in perms:
            cur = {k: b[k] for k in KEYS}
            for k in P:
                v0 = f(**cur); cur[k] = m[k]; sh[k] += (f(**cur) - v0) / len(perms)
        cur = {k: b[k] for k in KEYS}; seq = {}
        for k in KEYS:
            v0 = f(**cur); cur[k] = m[k]; seq[k] = f(**cur) - v0
        pa_b = pa_t = 0.0
        for u in ids:
            def pq(D):
                A = [y for y in D[u] if y[0]]
                return len(A) / len(D[u]), (sum(y[2] for y in A) / len(A) if A else None)
            ab, qb = pq(B); am, qm = pq(M)
            pa_b += (am - ab) * (qb if qb is not None else (qm or 0.0))
            pa_t += (am - ab) * (qm if qm is not None else (qb or 0.0))
        pa_b /= len(ids); pa_t /= len(ids)
        res = {"base": b, "trained": m, "gain": tot,
               "pooled_answering": {"base_q": (m["a"] - b["a"]) * b["q"], "trained_q": (m["a"] - b["a"]) * m["q"],
                                    "midpoint": (m["a"] - b["a"]) * (b["q"] + m["q"]) / 2},
               "four_part_shapley": sh, "four_part_sequential": seq,
               "per_problem_answering": {"base_q_prereg": pa_b, "trained_q": pa_t}}
        out[name] = res
        print(f"== {name}: answered Base {b['n_ans']}/{b['n']} ({b['a']:.3f}), trained {m['n_ans']}/{m['n']} ({m['a']:.3f}); gain {tot:+.4f}")
        print("   four-part Shapley: " + "  ".join(f"{k} {sh[k] / tot:.0%}" for k in KEYS))
        print("   answering share: per-problem @Base q {:.0%} (pre-registered), @trained q {:.0%}; pooled @Base q {:.0%}, "
              "@trained q {:.0%}, midpoint {:.0%}".format(pa_b / tot, pa_t / tot, *(v / tot for v in res["pooled_answering"].values())))
    (R / "decomp_reconcile_7b.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
