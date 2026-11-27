"""Pre-registered part A (results/prereg_termination.md): anti-degeneration decoding on Base.

recovered fraction = (Base[preset] - Base[plain]) / (Edge v2[plain] - Base[plain])
Base[plain] = PRAGYA re-run; Edge v2[plain] = mean of full-text PRAGYA evals of seeds 0 and 2.
Headline preset (fixed in advance): turnstop_tmpl_rp105.
Also: problem-stratified decomposition of Edge v2 vs Base[headline] (selection control for the
"+0.03 accuracy given an answer" figure), and the additivity check on Edge v2 s0.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
PRESETS = ["plain", "turnstop", "turnstop_tmpl", "rp105", "rp110", "turnstop_tmpl_rp105", "turnstop_tmpl_rp110"]
HEADLINE = "turnstop_tmpl_rp105"
MIN_ANS = 4  # per-problem accuracy-given-answer only where both models answer >= 4/64


def load(name: str) -> dict:
    rows = [json.loads(line) for line in (RES / name).read_text().splitlines() if line.strip()]
    assert len(rows) == 150, name
    return {r["unique_id"]: r for r in rows}


def per_problem(rows: dict) -> dict:
    out = {}
    for uid, r in rows.items():
        s = r["samples"]
        ans = [x for x in s if x.get("pred") not in (None, "")]
        out[uid] = {
            "p": sum(x["correct"] for x in s) / len(s),
            "a": len(ans) / len(s),
            "n_ans": len(ans),
            "q": (sum(x["correct"] for x in ans) / len(ans)) if ans else None,
            "cap": sum(x.get("finish_reason") == "length" for x in s) / len(s),
            "tok": sum(x.get("n_tokens", 0) for x in s) / len(s),
        }
    return out


def summary(pp: dict) -> dict:
    n = len(pp)
    tot_ans = sum(v["n_ans"] for v in pp.values())
    return {
        "pass1": sum(v["p"] for v in pp.values()) / n,
        "answer_rate": sum(v["a"] for v in pp.values()) / n,
        # pooled accuracy given an answer (mixes problems: the selection-prone version)
        "acc_ans_pooled": sum(v["p"] * 64 for v in pp.values()) / tot_ans if tot_ans else None,
        "cap_rate": sum(v["cap"] for v in pp.values()) / n,
        "mean_tokens": sum(v["tok"] for v in pp.values()) / n,
    }


def stratified(new: dict, old: dict) -> dict:
    """Delta pass@1 = mean_i[(a'_i - a_i) q_i] + mean_i[a'_i (q'_i - q_i)] + rest, q from both on shared problems."""
    ids = list(old)
    n = len(ids)
    term_answer, term_acc, shared = 0.0, 0.0, 0
    for i in ids:
        o, w = old[i], new[i]
        q_ref = o["q"] if o["q"] is not None else (w["q"] or 0.0)
        term_answer += (w["a"] - o["a"]) * q_ref
        if o["n_ans"] >= MIN_ANS and w["n_ans"] >= MIN_ANS:
            term_acc += w["a"] * (w["q"] - o["q"])
            shared += 1
    total = sum(new[i]["p"] - old[i]["p"] for i in ids) / n
    a, q = term_answer / n, term_acc / n
    return {"total": total, "from_answering": a, "from_accuracy_shared": q, "residual": total - a - q,
            "n_shared_problems": shared}


def main() -> None:
    base = {p: per_problem(load(f"base_dec_{p}_150.jsonl")) for p in PRESETS}
    edge_plain = [per_problem(load(f"grpo_edge_v2_s{s}_pragya_150_full.jsonl")) for s in (0, 2)]
    bs = {p: summary(v) for p, v in base.items()}
    es = [summary(v) for v in edge_plain]
    e_pass = sum(x["pass1"] for x in es) / 2
    gap = e_pass - bs["plain"]["pass1"]
    colab = sum(json.loads(l)["n_correct"] / 64 for l in (RES / "base.jsonl").read_text().splitlines() if l.strip()) / 150

    print(f"Base pass@1: Colab {colab:.4f}, PRAGYA plain {bs['plain']['pass1']:.4f}")
    print(f"Edge v2 plain (mean s0,s2) {e_pass:.4f}; gap to PRAGYA Base = {gap:+.4f}\n")
    hdr = f"{'preset':22s}{'pass@1':>8s}{'gain':>8s}{'recovered':>10s}{'answer':>8s}{'acc|ans':>8s}{'cap':>7s}{'tokens':>8s}"
    print("Base under each decoding preset")
    print(hdr)
    out = {"colab_base": colab, "edge_plain": e_pass, "gap": gap, "base": {}, "edge_s0": {}}
    for p in PRESETS:
        s = bs[p]
        g = s["pass1"] - bs["plain"]["pass1"]
        rec = g / gap
        tag = "  <- headline" if p == HEADLINE else ""
        print(f"{p:22s}{s['pass1']:8.4f}{g:+8.4f}{rec:10.1%}{s['answer_rate']:8.3f}{s['acc_ans_pooled']:8.3f}"
              f"{s['cap_rate']:7.3f}{s['mean_tokens']:8.0f}{tag}")
        out["base"][p] = {**s, "gain_vs_plain": g, "recovered_fraction": rec}
    for k, s in zip(("Edge v2 s0", "Edge v2 s2"), es):
        print(f"{k:22s}{s['pass1']:8.4f}{s['pass1'] - bs['plain']['pass1']:+8.4f}{'':>10s}{s['answer_rate']:8.3f}"
              f"{s['acc_ans_pooled']:8.3f}{s['cap_rate']:7.3f}{s['mean_tokens']:8.0f}")

    # additivity: decoding fixes applied to Edge v2 s0
    print("\nEdge v2 s0 under decoding presets (additivity check)")
    print(hdr)
    e0 = summary(edge_plain[0])
    for p in ["plain", "turnstop", "turnstop_tmpl", "turnstop_tmpl_rp105", "turnstop_tmpl_rp110"]:
        s = e0 if p == "plain" else summary(per_problem(load(f"grpo_edge_v2_s0_pragya_dec_{p}_150.jsonl")))
        g = s["pass1"] - e0["pass1"]
        print(f"{p:22s}{s['pass1']:8.4f}{g:+8.4f}{'':>10s}{s['answer_rate']:8.3f}{s['acc_ans_pooled']:8.3f}"
              f"{s['cap_rate']:7.3f}{s['mean_tokens']:8.0f}")
        out["edge_s0"][p] = {**s, "gain_vs_edge_plain": g}

    # selection control
    print("\nProblem-stratified decomposition (per-problem answer rate a_i, accuracy given an answer q_i)")
    out["decomp"] = {}
    for label, ref in [("vs Base plain", base["plain"]), (f"vs Base {HEADLINE}", base[HEADLINE])]:
        for s_idx, e in zip((0, 2), edge_plain):
            d = stratified(e, ref)
            print(f"  Edge v2 s{s_idx} {label:28s} total {d['total']:+.4f} = answering {d['from_answering']:+.4f}"
                  f" + accuracy {d['from_accuracy_shared']:+.4f} + residual {d['residual']:+.4f}"
                  f"  (accuracy term on {d['n_shared_problems']} problems)")
            out["decomp"][f"edge_s{s_idx} {label}"] = d
    d = stratified(base[HEADLINE], base["plain"])
    print(f"  Base {HEADLINE} vs Base plain        total {d['total']:+.4f} = answering {d['from_answering']:+.4f}"
          f" + accuracy {d['from_accuracy_shared']:+.4f} + residual {d['residual']:+.4f}")
    out["decomp"]["base_headline vs base_plain"] = d
    (RES / "decode_control.json").write_text(json.dumps(out, indent=2) + "\n")
    print("\nsaved results/decode_control.json")


if __name__ == "__main__":
    main()
