"""Base-vs-Base representation distance across prompt formats (pre-registration: results/prereg_base_repr.md).

For each Base model, teacher-force the same response text (fixed = Base sample 0 under `ours`, as gating_kl.py)
under the six formats and compare hidden states at response tokens against the training template T.
  D_l(X)   = mean over response tokens of 1 - cos(h_X, h_T)        (primary)
  rel_l(X) = mean over response tokens of ||h_X - h_T|| / ||h_T||   (secondary)
Usage:
  python scripts/base_repr_dist.py compute {m15|m7|q2}   # GPU, fp32; writes results/base_repr_<m>_raw.json
  python scripts/base_repr_dist.py analyze               # CPU; writes results/base_repr.json
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gating_kl import FORMATS, MAX_RESP, R, SIZES, prompt  # noqa: E402

MODELS = {
    "m15": dict(base="Qwen/Qwen2.5-Math-1.5B", T="shaotmpl", own=SIZES["1p5b"]["own"],
                kl=[("1p5b_shaorec_bf16w", n) for n in ("random_s1", "random_s2", "gt_s1")]),
    "m7": dict(base="Qwen/Qwen2.5-Math-7B", T="shaotmpl", own=SIZES["7b"]["own"],
               kl=[(f"7b_bf16w_{n}", n) for n in ("random150", "gt150", "format150")]),
    "q2": dict(base="Qwen/Qwen2.5-1.5B", T="ours", own=SIZES["q2_bf16w_true"]["own"],
               kl=[("q2_bf16w_true", f"true_s{s}") for s in range(4)] + [("q2_bf16w_coin", f"coin_s{s}") for s in range(4)]),
}
N = 150


def compute(m: str) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = MODELS[m]
    problems = {json.loads(l)["unique_id"]: json.loads(l)["problem"]
                for l in (ROOT / "data/math500_test.jsonl").read_text().splitlines() if l.strip()}
    fixed = {}
    for line in (R / cfg["own"]["ours"]).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            fixed[r["unique_id"]] = r["samples"][0]["text"]
    ids = list(fixed)[:N]
    tok = AutoTokenizer.from_pretrained(cfg["base"])
    model = AutoModelForCausalLM.from_pretrained(cfg["base"], torch_dtype=torch.float32,
                                                 attn_implementation="sdpa").cuda().eval()
    T = cfg["T"]
    out = {"model": m, "base": cfg["base"], "T": T, "ids": [], "rows": []}
    with torch.no_grad():
        for i, uid in enumerate(ids):
            rid = tok(fixed[uid], add_special_tokens=False).input_ids[:MAX_RESP]
            if len(rid) < 2:
                continue
            H = {}
            for fmt in FORMATS:
                pid = tok(prompt(problems[uid], fmt), add_special_tokens=False).input_ids
                o = model(torch.tensor([pid + rid], device="cuda"), output_hidden_states=True)
                lp = len(pid)
                H[fmt] = [h[0, lp: lp + len(rid)].float() for h in o.hidden_states[1:]]
                del o
            row = {"uid": uid, "n_resp": len(rid), "cos": {}, "rel": {}}
            for fmt in FORMATS:
                if fmt == T:
                    continue
                row["cos"][fmt] = [(1 - torch.nn.functional.cosine_similarity(a, b, dim=-1)).mean().item()
                                   for a, b in zip(H[fmt], H[T])]
                row["rel"][fmt] = [((a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-6)).mean().item()
                                   for a, b in zip(H[fmt], H[T])]
            out["ids"].append(uid)
            out["rows"].append(row)
            del H
            if i % 10 == 0:
                print(f"{i}/{len(ids)}", flush=True)
    (R / f"base_repr_{m}_raw.json").write_text(json.dumps(out) + "\n")
    print("saved", R / f"base_repr_{m}_raw.json")


def spearman(x, y):
    rk = lambda v: [sorted(v).index(a) for a in v]  # no ties expected among 5 continuous values
    rx, ry = rk(x), rk(y)
    n = len(x); mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den


def analyze() -> None:
    kl = json.loads((R / "gating_kl.json").read_text())
    res = {}
    per_problem = {}
    for m, cfg in MODELS.items():
        f = R / f"base_repr_{m}_raw.json"
        if not f.exists():
            print("missing", f); continue
        d = json.loads(f.read_text())
        T = d["T"]; others = [x for x in FORMATS if x != T]
        r = {"T": T, "n": len(d["rows"])}
        for met in ("cos", "rel"):
            D = {x: sum(sum(row[met][x]) / len(row[met][x]) for row in d["rows"]) / len(d["rows"]) for x in others}
            prof = {x: [sum(row[met][x][l] for row in d["rows"]) / len(d["rows"]) for l in range(len(d["rows"][0][met][x]))]
                    for x in others}
            r[met] = {"D": D, "profile": prof}
        per_problem[m] = {row["uid"]: sum(row["cos"]["none"]) / len(row["cos"]["none"]) for row in d["rows"]}
        # KL shares S(X) = K(X)/K(T), fixed text, geometric mean over checkpoints
        shares, per_ck = {x: [] for x in others}, {}
        for size, name in cfg["kl"]:
            mk = kl[size][name]["fixed"]["mean_K"]
            per_ck[name] = {x: mk[x] / mk[T] for x in others}
            for x in others:
                shares[x].append(math.log(mk[x] / mk[T]))
        S = {x: math.exp(sum(v) / len(v)) for x, v in shares.items()}
        r["S"] = S
        r["S_per_checkpoint"] = per_ck
        for met in ("cos", "rel"):
            D = r[met]["D"]
            r[met]["rho"] = spearman([-D[x] for x in others], [S[x] for x in others])
            r[met]["rho_per_checkpoint"] = {k: spearman([-D[x] for x in others], [v[x] for x in others])
                                            for k, v in per_ck.items()}
        res[m] = r
        print(f"\n== {m} (T={T}, n={r['n']})")
        for x in others:
            print(f"  {x:10s} D_cos {r['cos']['D'][x]:.4f}  D_rel {r['rel']['D'][x]:.4f}  KL share {S[x]:.3f}")
        print(f"  P2 rho(-D_cos, S) = {r['cos']['rho']:+.2f}  per ckpt {r['cos']['rho_per_checkpoint']}"
              f"   [rel: {r['rel']['rho']:+.2f}]")
    if "m15" in res and "m7" in res:
        a, b = per_problem["m15"], per_problem["m7"]
        shared = sorted(set(a) & set(b))
        rng = random.Random(0)
        if len(shared) >= 100:
            diff = lambda idx: sum(a[shared[i]] - b[shared[i]] for i in idx) / len(idx)
            est = diff(range(len(shared)))
            bs = sorted(diff([rng.randrange(len(shared)) for _ in shared]) for _ in range(2000))
            how = f"paired on {len(shared)} shared problems"
        else:
            av, bv = list(a.values()), list(b.values())
            est = sum(av) / len(av) - sum(bv) / len(bv)
            bs = sorted(sum(rng.choice(av) for _ in av) / len(av) - sum(rng.choice(bv) for _ in bv) / len(bv)
                        for _ in range(2000))
            how = f"independent bootstrap ({len(shared)} shared problems)"
        lo, hi = bs[50], bs[1949]
        p1 = "PASS" if est > 0 and lo > 0 else ("FAIL" if est <= 0 else "not supported")
        p2 = "PASS" if res["m15"]["cos"]["rho"] > 0 and res["m7"]["cos"]["rho"] > 0 else "FAIL"
        res["P1"] = {"D_none_m15": res["m15"]["cos"]["D"]["none"], "D_none_m7": res["m7"]["cos"]["D"]["none"],
                     "diff": est, "ci": [lo, hi], "method": how, "verdict": p1}
        res["P2"] = {"rho_m15": res["m15"]["cos"]["rho"], "rho_m7": res["m7"]["cos"]["rho"], "verdict": p2}
        res["verdict"] = "supported" if p1 == "PASS" and p2 == "PASS" else "not supported"
        print(f"\nP1 D_none m15 {res['P1']['D_none_m15']:.4f} vs m7 {res['P1']['D_none_m7']:.4f}; diff {est:+.4f} "
              f"[{lo:+.4f}, {hi:+.4f}] ({how}) -> {p1}")
        print(f"P2 rho m15 {res['P2']['rho_m15']:+.2f}, m7 {res['P2']['rho_m7']:+.2f} -> {p2}")
        print("VERDICT:", res["verdict"])
    (R / "base_repr.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    {"compute": lambda: compute(sys.argv[2]), "analyze": analyze}[sys.argv[1]]()
