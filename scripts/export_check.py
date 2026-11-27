"""Amendment 2, R1 export check: is an exported checkpoint really the trained model?

Shao et al.'s export loads with load_state_dict(strict=False), so a key mismatch would silently leave Base weights.
For each checkpoint dir: relative change ||W - W_base|| / ||W_base|| over all tensors (fp64 accumulation), the
number of tensors that are exactly equal to Base, and missing / extra tensor names. Pass: 1e-5 <= rel <= 1e-2 and
no missing tensors.

  python scripts/export_check.py DIR [DIR ...]        (CPU; writes results/export_check.json, merged)
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
BASE = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-Math-1.5B/snapshots/*"))[0]


def tensors(d: str) -> dict:
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        h = safe_open(f, "pt")
        for k in h.keys():
            out[k] = (f, k)
    return out


def get(ref):
    with safe_open(ref[0], "pt") as h:
        return h.get_tensor(ref[1])


def check(d: str) -> dict:
    b, t = tensors(BASE), tensors(d)
    tied = "lm_head.weight" not in b
    missing = sorted(set(b) - set(t))
    extra = sorted(k for k in set(t) - set(b) if not (tied and k == "lm_head.weight"))
    dsq = bsq = 0.0
    n_equal = 0
    for k in sorted(set(b) & set(t)):
        wb, wt = get(b[k]).double(), get(t[k]).double()
        dsq += (wt - wb).pow(2).sum().item()
        bsq += wb.pow(2).sum().item()
        n_equal += int(torch.equal(wt, wb))
    rel = (dsq / bsq) ** 0.5
    ok = 1e-5 <= rel <= 1e-2 and not missing
    return {"rel_change": rel, "n_tensors": len(set(b) & set(t)), "n_equal_to_base": n_equal,
            "missing": missing, "extra": extra, "dtype": str(get(next(iter(t.values()))).dtype), "pass": ok}


def main() -> None:
    out_f = ROOT / "results/export_check.json"
    res = json.loads(out_f.read_text()) if out_f.exists() else {}
    for d in sys.argv[1:]:
        r = check(d)
        res[Path(d).name] = r
        print(f"{Path(d).name:35s} rel {r['rel_change']:.3e}  tensors {r['n_tensors']} (equal to Base {r['n_equal_to_base']})"
              f"  missing {len(r['missing'])} extra {len(r['extra'])}  {r['dtype']}  -> {'PASS' if r['pass'] else 'FAIL'}",
              flush=True)
    out_f.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
