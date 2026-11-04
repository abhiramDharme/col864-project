"""Aggregate graded rollouts into the pass@k curve, the problem partition, and Figure 1."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from col864_eval.partition import count_reflection_markers, label_problem
from col864_eval.passk import pass_at_k_curve

DEFAULT_KS = [1, 2, 4, 8, 16, 32, 64]


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def curve_for(rows: list[dict], ks: list[int]) -> dict[int, float]:
    if not rows:
        raise ValueError("no rows")
    n = rows[0]["n_samples"]
    if any(row["n_samples"] != n for row in rows):
        raise ValueError("mixed n_samples in one file")
    usable = [k for k in ks if k <= n]
    counts = [row["n_correct"] for row in rows]
    return pass_at_k_curve(counts, n, usable)


def align_by_id(base_rows: list[dict], rl_rows: list[dict]) -> list[tuple[dict, dict]]:
    rl_by_id = {row["unique_id"]: row for row in rl_rows}
    pairs = []
    missing = []
    for base in base_rows:
        rl = rl_by_id.get(base["unique_id"])
        if rl is None:
            missing.append(base["unique_id"])
        else:
            pairs.append((base, rl))
    if missing:
        raise ValueError(f"{len(missing)} base problems have no RL rollout, e.g. {missing[:3]}")
    return pairs


def partition_table(pairs: list[tuple[dict, dict]]) -> dict:
    counts = {"shared": 0, "edge": 0, "frontier": 0, "n": len(pairs)}
    reflection = {
        "base": defaultdict(int),
        "rl": defaultdict(int),
    }
    per_problem = []
    for base, rl in pairs:
        labels = label_problem(base["n_correct"], rl["n_correct"], base["n_samples"])
        for key, flag in labels.items():
            counts[key] += int(flag)
        base_hits = _marker_totals(base)
        rl_hits = _marker_totals(rl)
        for marker, value in base_hits.items():
            reflection["base"][marker] += value
        for marker, value in rl_hits.items():
            reflection["rl"][marker] += value
        per_problem.append(
            {
                "unique_id": base["unique_id"],
                "level": base["level"],
                "c_base": base["n_correct"],
                "c_rl": rl["n_correct"],
                **labels,
            }
        )
    return {
        "counts": counts,
        "reflection_completions": {tag: dict(vals) for tag, vals in reflection.items()},
        "problems": per_problem,
    }


def _marker_totals(row: dict) -> dict[str, int]:
    totals: dict[str, int] = defaultdict(int)
    for sample in row["samples"]:
        for marker, value in count_reflection_markers(sample["text"]).items():
            totals[marker] += value
    return totals


def write_figure(curves: dict[str, dict[int, float]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for label, curve in curves.items():
        ks = sorted(curve)
        ax.plot(ks, [curve[k] for k in ks], marker="o", label=label)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("k")
    ax.set_ylabel("unbiased pass@k")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True, which="both", linewidth=0.4, alpha=0.6)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
