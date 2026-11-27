"""Recover a GRPO arm whose training process crashed after its final checkpoint was written.

The crash (segfault in vLLM teardown at `del trainer`) happened after `trainer.save_model` and the final
ckpts/<arm>/step_XXXX/DONE, but before results/train_stats_<arm>.json and the weight delta were written.
This rebuilds train_stats from the metric dicts the Trainer printed to the PBS log every logging_steps
(5) steps, and saves the weight delta from the final model. Counters kept only in the reward callback
(zero-std groups, ground-truth accuracy during training) are not in the log and are left as None.

Usage: python scripts/recover_arm.py <arm tag> [--seed S --reward-seed R --max-steps N --num-iterations K --epsilon E]
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def parse_log(log: Path, logging_steps: int = 5) -> list[dict]:
    hist = []
    for line in log.read_text(errors="replace").splitlines():
        line = line.strip()
        if not (line.startswith("{'loss'") and line.endswith("}")):
            continue
        d = ast.literal_eval(line)
        rec = {}
        for k, v in d.items():
            try:
                rec[k] = float(v)
            except (TypeError, ValueError):
                rec[k] = v
        rec["step"] = logging_steps * (len(hist) + 1)
        hist.append(rec)
    return hist


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("arm")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--reward-seed", type=int, required=True)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--num-iterations", type=int, default=1)
    ap.add_argument("--epsilon", type=float, default=0.2)
    a = ap.parse_args()

    arm = a.arm
    final = ROOT / "ckpts" / arm / f"step_{a.max_steps:04d}" / "DONE"
    model = ROOT / arm / "model.safetensors"
    if not (final.exists() and model.exists()):
        sys.exit(f"{arm}: final checkpoint or model missing; training did not finish - rerun instead")
    log = ROOT / "logs" / f"{arm}.pbs.crashed.log"
    hist = parse_log(log)
    expected = a.max_steps // 5
    if len(hist) != expected:
        sys.exit(f"{arm}: parsed {len(hist)} log records, expected {expected}; not reconstructing")
    if re.search(r"resume_step=(?!0\b)\d+", log.read_text(errors="replace")):
        sys.exit(f"{arm}: training was resumed mid-run; step numbering of console records would be wrong")

    stats_path = ROOT / "results" / f"train_stats_{arm}.json"
    if stats_path.exists():
        print(f"{stats_path.name} already exists; leaving it", flush=True)
    else:
        info = {
            "arm": arm, "reward_mode": "random", "n_train_rows": None, "groups_total": None,
            "zero_std_groups": None, "frac_zero_std_groups": None, "mean_gt_accuracy_during_train": None,
            "mean_train_reward": None, "resumed_from": 0, "seed": a.seed, "reward_seed": a.reward_seed,
            "max_steps": a.max_steps, "num_iterations": a.num_iterations, "epsilon": a.epsilon,
            "param_dtype": None, "log_history": hist,
            "reconstructed_from_console_log": True,
        }
        stats_path.write_text(json.dumps(info, indent=2) + "\n")
        print(f"RECOVERED_STATS {arm} records={len(hist)}", flush=True)

    delta = ROOT / "results" / "deltas" / f"{arm}.safetensors"
    if delta.exists():
        print(f"{delta.name} already exists", flush=True)
    else:
        import phase_bc_nov3

        phase_bc_nov3._save_weight_delta(ROOT, arm, ROOT / arm)
        print(f"RECOVERED_DELTA {arm}", flush=True)


if __name__ == "__main__":
    main()
