"""Best-template gain for the 1.5B Shao-recipe checkpoints (same method as the 7B template sweep, Q1).

For each checkpoint: on a random half of the problems pick Base's best template and the checkpoint's best template,
score both on the other half; average over 1,000 splits. Also prints per-template pass@1.
Inputs: results/base_dec_plain_150.jsonl, results/base15_{shaotmpl,none,sober,fs4}_150.jsonl,
        results/shao15_<run>_step150[_<tmpl>]_150.jsonl.  Writes results/best_template_shaorec.json.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "results"
sys.path.insert(0, str(ROOT / "scripts"))
from template_cost import load  # noqa: E402

SUF = {"ours": "", "cot": "_shaotmpl", "none": "_none", "sober": "_sober", "fs4": "_fs4"}
BASE = {"ours": "base_dec_plain_150.jsonl", "cot": "base15_shaotmpl_150.jsonl", "none": "base15_none_150.jsonl",
        "sober": "base15_sober_150.jsonl", "fs4": "base15_fs4_150.jsonl"}
RUNS = ["shao15_random_s1_step150", "shao15_random_s2_step150", "shao15_gt_s1_step150"]


def main() -> None:
    base = {t: load(f) for t, f in BASE.items()}
    rng = np.random.default_rng(0)
    out = {}
    for run in RUNS:
        r = {t: load(f"{run}{SUF[t]}_150.jsonl") for t in SUF}
        ids = sorted(set.intersection(*[set(base[t]) for t in SUF], *[set(r[t]) for t in SUF]))
        B = {t: np.array([base[t][u].mean() for u in ids]) for t in SUF}
        T = {t: np.array([r[t][u].mean() for u in ids]) for t in SUF}
        n = len(ids); gs = []
        for _ in range(1000):
            p = rng.permutation(n); a, b = p[: n // 2], p[n // 2:]
            tb = max(SUF, key=lambda t: B[t][a].mean()); tr = max(SUF, key=lambda t: T[t][a].mean())
            gs.append(T[tr][b].mean() - B[tb][b].mean())
        out[run] = {"n": n, "base_pass1": {t: float(B[t].mean()) for t in SUF},
                    "run_pass1": {t: float(T[t].mean()) for t in SUF}, "best_template_gain": float(np.mean(gs))}
        print(run, n, "base", {t: round(float(B[t].mean()), 3) for t in SUF}, "run",
              {t: round(float(T[t].mean()), 3) for t in SUF}, "best-template gain", round(float(np.mean(gs)), 3))
    (R / "best_template_shaorec.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
