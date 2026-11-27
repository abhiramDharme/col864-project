"""Amendment 3 (results/prereg_gating_recipe.md): gate for the second model family, OLMo-2-0425-1B base.

  python scripts/olmo_gate.py pool     # GPU: score math_train_pool.jsonl at N=8 under olmo-native
                                       #      -> results/olmo_pool_scored_n8.jsonl
  python scripts/olmo_gate.py report   # CPU: gate decision from the pool file and the 150-problem Base evals

Pool scoring matches the Qwen pool scoring (stage_score_pool): N=8, T 0.7, top-p 0.95, 2,048 tokens, boxed grading.
Gate: Base pass@1 >= 0.15 (lenient) under at least one of olmo-native / olmo-raw / olmo-none / olmo-fewshot4, and
>= 150 sibling-free pool problems with 1 <= c <= 3 of 8.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
R = ROOT / "results"
# GATE_FAMILY=olmo (Amendment 3) or qwen15gen (Amendment 5, Q2: Qwen2.5-1.5B general)
FAMILY = os.environ.get("GATE_FAMILY", "olmo")
_F = {"olmo": dict(model="allenai/OLMo-2-0425-1B", prefix="olmo1b", pool_tmpl="olmo-native",
                   templates=["olmo-native", "olmo-raw", "olmo-none", "olmo-fewshot4"]),
      "qwen15gen": dict(model="Qwen/Qwen2.5-1.5B", prefix="qwen15gen", pool_tmpl="qwen-boxed",
                        templates=["qwen-boxed", "none", "qwen25-math-cot", "qwen-fewshot4"])}[FAMILY]
MODEL = _F["model"]
POOL_OUT = R / ("olmo_pool_scored_n8.jsonl" if FAMILY == "olmo" else f"{_F['prefix']}_pool_scored_n8.jsonl")
TEMPLATES = _F["templates"]


def pool() -> None:
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from vllm import SamplingParams

    from col864_eval.generate import STOP_TOKENS, load_vllm
    from col864_eval.grade import grade_completion
    from col864_eval.prompts import OLMO_STOP, render_prompt

    rows = [json.loads(l) for l in (R / "math_train_pool.jsonl").read_text().splitlines() if l.strip()]
    done = set()
    if POOL_OUT.exists():
        done = {json.loads(l)["problem"].strip() for l in POOL_OUT.read_text().splitlines() if l.strip()}
    todo = [r for r in rows if r["problem"].strip() not in done]
    print(f"OLMO_POOL total={len(rows)} done={len(done)} todo={len(todo)}", flush=True)
    if not todo:
        return
    llm = load_vllm(MODEL, seed=0, gpu_memory_utilization=0.90)
    params = SamplingParams(n=8, temperature=0.7, top_p=0.95, max_tokens=2048, seed=0,
                            stop=list(STOP_TOKENS) + (OLMO_STOP if FAMILY == "olmo" else []))
    for start in range(0, len(todo), 64):
        chunk = todo[start: start + 64]
        outs = llm.generate([render_prompt(r["problem"], _F["pool_tmpl"]) for r in chunk], params)
        with POOL_OUT.open("a") as h:
            for r, o in zip(chunk, outs):
                c = sum(int(grade_completion(ch.text, r["answer"])[0]) for ch in o.outputs)
                h.write(json.dumps({**r, "n_correct_filter": c,
                                    "n_boxed": sum("\\boxed" in ch.text for ch in o.outputs),
                                    "n_capped": sum(ch.finish_reason == "length" for ch in o.outputs)},
                                   ensure_ascii=False) + "\n")
        print(f"scored {min(start + 64, len(todo))}/{len(todo)}", flush=True)


def report() -> None:
    from phase_bc_nov3 import _sibling_free_problems
    from template_sweep import load, mean

    res = {"base_pass1": {}, "base_answer_rate": {}, "base_cap_rate": {}}
    for t in TEMPLATES:
        d = load(R / f"{_F['prefix']}_{t}_150.jsonl", 150)
        if d is None:
            print(f"  {t}: missing or incomplete"); continue
        res["base_pass1"][t] = mean(v["p"] for v in d.values())
        res["base_answer_rate"][t] = mean(v["a"] for v in d.values())
        res["base_cap_rate"][t] = mean(v["cap"] for v in d.values())
        print(f"  Base {t:14s} pass@1 {res['base_pass1'][t]:.3f}  answered {res['base_answer_rate'][t]:.3f}  "
              f"capped {res['base_cap_rate'][t]:.3f}")
    rows = [json.loads(l) for l in POOL_OUT.read_text().splitlines() if l.strip()]
    clean = _sibling_free_problems(ROOT, rows)
    hist = Counter(r["n_correct_filter"] for r in clean)
    edge = [r for r in clean if 1 <= r["n_correct_filter"] <= 3]
    res.update(pool_n=len(rows), pool_clean=len(clean), pool_hist={str(k): v for k, v in sorted(hist.items())},
               pool_edge_1_3=len(edge), pool_pass1=sum(r["n_correct_filter"] for r in rows) / (8 * len(rows)),
               pool_boxed_rate=sum(r["n_boxed"] for r in rows) / (8 * len(rows)))
    best = max(res["base_pass1"].values()) if res["base_pass1"] else 0.0
    res["gate_pass"] = best >= 0.15 and len(edge) >= 150
    print(f"  pool: {len(rows)} scored, {len(clean)} sibling-free, pass@1 {res['pool_pass1']:.3f}, "
          f"boxed {res['pool_boxed_rate']:.3f}; histogram {dict(sorted(hist.items()))}")
    print(f"  GATE: best Base pass@1 {best:.3f} (>= 0.15), edge 1-3/8 problems {len(edge)} (>= 150) -> "
          f"{'PASS' if res['gate_pass'] else 'FAIL'}")
    (R / ("olmo_gate.json" if FAMILY == "olmo" else f"{_F['prefix']}_gate.json")).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    {"pool": pool, "report": report}[sys.argv[1]]()
