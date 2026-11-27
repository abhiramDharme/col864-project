"""Sanity check 2b (tracker 6.15): is the 1.5B no-template null real, or hidden by the fallback grader?

For 1.5B Base and the true-reward runs (Edge v2 s0, s2 trained with qwen-boxed; s17, s18 trained
with Shao's template), under `none` (and `ours` for contrast), on the 150-problem subset:
  pass@1 lenient / boxed-only, answer rate, boxed rate, cap rate, mean tokens, code rate,
  mean |per-problem pass@1 change| vs the sampling-noise floor (Base half vs half),
  and the stratified decomposition (answering term + accuracy term).
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from col864_eval.grade import answers_equal, extract_boxed  # noqa: E402
from template_sweep import lenient_pred  # noqa: E402

R = ROOT / "results"
BASE = {"none": "base15_none_150.jsonl", "ours": "base_dec_plain_150.jsonl", "shaotmpl": "base15_shaotmpl_150.jsonl"}
RUNS = {
    "edge_v2_s0": {"none": "grpo_edge_v2_s0_pragya_none_150.jsonl", "ours": "grpo_edge_v2_s0_pragya_150_full.jsonl",
                   "shaotmpl": "grpo_edge_v2_s0_pragya_shaotmpl_150.jsonl"},
    "edge_v2_s2": {"none": "grpo_edge_v2_s2_pragya_none_150.jsonl", "ours": "grpo_edge_v2_s2_pragya_150_full.jsonl",
                   "shaotmpl": "grpo_edge_v2_s2_pragya_shaotmpl_150.jsonl"},
    "edge_v2_s17_shaot": {"none": "grpo_edge_v2_s17_shaot_pragya_none_150.jsonl",
                          "ours": "grpo_edge_v2_s17_shaot_pragya_150.jsonl",
                          "shaotmpl": "grpo_edge_v2_s17_shaot_pragya_shaotmpl_150.jsonl"},
    "edge_v2_s18_shaot": {"none": "grpo_edge_v2_s18_shaot_pragya_none_150.jsonl",
                          "ours": "grpo_edge_v2_s18_shaot_pragya_150.jsonl",
                          "shaotmpl": "grpo_edge_v2_s18_shaot_pragya_shaotmpl_150.jsonl"},
}


def load(fn: str) -> dict:
    out = {}
    for line in (R / fn).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        per = []
        for s in r["samples"]:
            t = s["text"]
            lp = lenient_pred(t)
            bp = extract_boxed(t)
            per.append(dict(
                len_ok=lp is not None and bool(answers_equal(lp, r["answer"])),
                box_ok=bp is not None and bool(answers_equal(bp, r["answer"])),
                ans=lp is not None, box=bp is not None,
                cap=s.get("finish_reason") == "length", tok=s.get("n_tokens", 0),
                code="```python" in t, text=t))
        out[r["unique_id"]] = per
    return out


def m(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def summ(d: dict) -> dict:
    S = [s for v in d.values() for s in v]
    return dict(pass1_lenient=m(m(s["len_ok"] for s in v) for v in d.values()),
                pass1_boxed=m(m(s["box_ok"] for s in v) for v in d.values()),
                answer_rate=m(s["ans"] for s in S), boxed_rate=m(s["box"] for s in S),
                cap_rate=m(s["cap"] for s in S), mean_tokens=m(s["tok"] for s in S),
                code_rate=m(s["code"] for s in S))


def decomp(b: dict, x: dict, min_ans: int = 4) -> dict:
    ans_t, acc_t, absd = [], [], []
    for k in b:
        a0 = m(s["ans"] for s in b[k]); a1 = m(s["ans"] for s in x[k])
        n0 = sum(s["ans"] for s in b[k]); n1 = sum(s["ans"] for s in x[k])
        q0 = sum(s["len_ok"] for s in b[k]) / n0 if n0 else 0.0
        q1 = sum(s["len_ok"] for s in x[k]) / n1 if n1 else 0.0
        ans_t.append((a1 - a0) * q0)
        acc_t.append(a1 * (q1 - q0) if (n0 >= min_ans and n1 >= min_ans) else 0.0)
        absd.append(abs(m(s["len_ok"] for s in x[k]) - m(s["len_ok"] for s in b[k])))
    return dict(answering_term=m(ans_t), accuracy_term=m(acc_t), mean_abs_problem_change=m(absd))


def noise_floor(b: dict, reps: int = 200) -> float:
    """Expected mean |per-problem pass@1 change| between two independent 64-sample draws,
    estimated from Base's own samples: split 64 into 32+32, scale by sqrt(1/2) (32-vs-32 -> 64-vs-64)."""
    rng = random.Random(0)
    vals = []
    for _ in range(reps):
        d = []
        for v in b.values():
            idx = list(range(len(v))); rng.shuffle(idx)
            h = len(v) // 2
            d.append(abs(m(v[i]["len_ok"] for i in idx[:h]) - m(v[i]["len_ok"] for i in idx[h:])))
        vals.append(m(d))
    return m(vals) * (0.5 ** 0.5)


def main() -> None:
    out = {}
    for t in ["none", "ours", "shaotmpl"]:
        b = load(BASE[t])
        out[t] = {"base": summ(b), "noise_floor_abs_change": noise_floor(b)}
        print(f"\n== template {t}   (noise floor of mean |problem change|: {out[t]['noise_floor_abs_change']:.3f})")
        print(f"  {'model':20s} {'p@1 len':>8s} {'p@1 box':>8s} {'ans':>6s} {'boxed':>6s} {'cap':>6s} {'tokens':>7s} {'code':>6s}"
              f"   {'d_ans':>7s} {'d_acc':>7s} {'|chg|':>6s} {'same txt':>8s}")
        s = out[t]["base"]
        print(f"  {'base':20s} {s['pass1_lenient']:8.3f} {s['pass1_boxed']:8.3f} {s['answer_rate']:6.3f} {s['boxed_rate']:6.3f}"
              f" {s['cap_rate']:6.3f} {s['mean_tokens']:7.0f} {s['code_rate']:6.3f}")
        for name, files in RUNS.items():
            if not (R / files[t]).exists():
                continue
            x = load(files[t])
            s = summ(x); dc = decomp(b, x)
            same = m(xs["text"] == bs["text"] for k in b for xs, bs in zip(x[k], b[k]))
            out[t][name] = dict(**s, **dc, frac_identical_text=same)
            print(f"  {name:20s} {s['pass1_lenient']:8.3f} {s['pass1_boxed']:8.3f} {s['answer_rate']:6.3f} {s['boxed_rate']:6.3f}"
                  f" {s['cap_rate']:6.3f} {s['mean_tokens']:7.0f} {s['code_rate']:6.3f}"
                  f"   {dc['answering_term']:+7.3f} {dc['accuracy_term']:+7.3f} {dc['mean_abs_problem_change']:6.3f} {same:8.3f}")
    (R / "notemplate_null_check.json").write_text(json.dumps(out, indent=1) + "\n")
    print("\nsaved results/notemplate_null_check.json")


if __name__ == "__main__":
    main()
