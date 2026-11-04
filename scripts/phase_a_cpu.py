"""Phase A CPU checks. Run from project/.

Reads the saved eval jsonl files. Writes:
  results/phase_a_summary.json
  results/gained_chains/<arm>__<id>.txt
  results/edge_train_v2.jsonl
  results/uniform_train_v2.jsonl
"""
from __future__ import annotations

import json
import math
import random
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from col864_eval.partition import REFLECTION_MARKERS, count_reflection_markers
from col864_eval.passk import pass_at_k

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
DATA = ROOT / "data" / "math500_test.jsonl"

GAINS = {
    "edge": [
        "test/prealgebra/1187.json",
        "test/geometry/347.json",
        "test/geometry/65.json",
        "test/prealgebra/874.json",
        "test/geometry/561.json",
        "test/precalculus/768.json",
    ],
    "uniform": [
        "test/intermediate_algebra/1166.json",
        "test/precalculus/768.json",
    ],
}


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def norm(s: str) -> list[str]:
    s = s.lower()
    s = re.sub(r"\\[a-z]+", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return s.split()


def ngrams(toks: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def is_loop(text: str, span: int = 20, repeats: int = 5) -> bool:
    toks = text.split()
    if len(toks) < span:
        return False
    counts: Counter[tuple[str, ...]] = Counter()
    for i in range(len(toks) - span + 1):
        key = tuple(toks[i : i + span])
        counts[key] += 1
        if counts[key] > repeats:
            return True
    return False


def reflection(rows: list[dict], drop_loops: bool) -> dict:
    totals = {m: 0 for m in REFLECTION_MARKERS}
    totals["any_completion"] = 0
    totals["completions"] = 0
    totals["loops_dropped"] = 0
    totals["wait_case_sensitive"] = 0
    for row in rows:
        for sample in row["samples"]:
            text = sample["text"]
            if drop_loops and is_loop(text):
                totals["loops_dropped"] += 1
                continue
            totals["completions"] += 1
            counts = count_reflection_markers(text)
            for marker in REFLECTION_MARKERS:
                totals[marker] += counts[marker]
            totals["any_completion"] += counts["any"]
            totals["wait_case_sensitive"] += text.count("Wait")
    return totals


def bootstrap(curves: dict[str, list[int]], ks: list[int], n_boot: int = 10000, seed: int = 0) -> dict:
    arms = list(curves)
    n = len(curves[arms[0]])
    rng = random.Random(seed)
    point = {}
    for arm in arms:
        point[arm] = {str(k): sum(pass_at_k(64, c, k) for c in curves[arm]) / n for k in ks}
    point["edge_minus_uniform"] = {
        str(k): point["edge"][str(k)] - point["uniform"][str(k)] for k in ks
    }
    point["edge_minus_base"] = {
        str(k): point["edge"][str(k)] - point["base"][str(k)] for k in ks
    }
    stores = {arm: {k: [] for k in ks} for arm in arms}
    stores["edge_minus_uniform"] = {k: [] for k in ks}
    stores["edge_minus_base"] = {k: [] for k in ks}
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        means = {}
        for arm in arms:
            means[arm] = {}
            for k in ks:
                means[arm][k] = sum(pass_at_k(64, curves[arm][i], k) for i in idx) / n
                stores[arm][k].append(means[arm][k])
        for k in ks:
            stores["edge_minus_uniform"][k].append(means["edge"][k] - means["uniform"][k])
            stores["edge_minus_base"][k].append(means["edge"][k] - means["base"][k])

    def ci(values: list[float]) -> dict:
        ordered = sorted(values)
        lo = ordered[int(0.025 * (len(ordered) - 1))]
        hi = ordered[int(0.975 * (len(ordered) - 1))]
        return {"lo": lo, "hi": hi}

    out = {}
    for name, by_k in stores.items():
        out[name] = {}
        for k, values in by_k.items():
            interval = ci(values)
            estimate = point[name][str(k)]
            out[name][str(k)] = {
                "estimate": estimate,
                "ci95": [interval["lo"], interval["hi"]],
                "covers_zero": interval["lo"] <= 0.0 <= interval["hi"],
            }
    return out


def main() -> None:
    runs = {
        "base": load_jsonl(R / "base.jsonl"),
        "instruct": load_jsonl(R / "instruct.jsonl"),
        "edge": load_jsonl(R / "grpo.jsonl"),
        "uniform": load_jsonl(R / "grpo_uniform.jsonl"),
    }
    by_id = {arm: {row["unique_id"]: row for row in rows} for arm, rows in runs.items()}

    chain_dir = R / "gained_chains"
    chain_dir.mkdir(exist_ok=True)
    chain_index = []
    for arm, ids in GAINS.items():
        for uid in ids:
            row = by_id[arm][uid]
            correct = [s for s in row["samples"] if s.get("correct")]
            sample = correct[0]
            slug = uid.replace("/", "_")
            path = chain_dir / f"{arm}__{slug}.txt"
            path.write_text(
                f"arm: {arm}\n"
                f"id: {uid}\n"
                f"level: {row.get('level')} subject: {row.get('subject')}\n"
                f"n_correct: {row['n_correct']}/64\n"
                f"gold: {row['answer']}\n"
                f"pred: {sample.get('pred')}\n"
                f"problem:\n{row['problem']}\n\n"
                f"completion:\n{sample['text']}\n"
            )
            chain_index.append(
                {
                    "arm": arm,
                    "id": uid,
                    "level": row.get("level"),
                    "subject": row.get("subject"),
                    "n_correct": row["n_correct"],
                    "gold": row["answer"],
                    "pred": sample.get("pred"),
                    "chars": len(sample["text"]),
                    "file": str(path.relative_to(ROOT)),
                }
            )

    reflection_report = {}
    for arm, rows in runs.items():
        reflection_report[arm] = {
            "all": reflection(rows, drop_loops=False),
            "loops_removed": reflection(rows, drop_loops=True),
        }

    ids = [row["unique_id"] for row in runs["base"]]
    curves = {
        arm: [by_id[arm][uid]["n_correct"] for uid in ids] for arm in runs
    }
    boot = bootstrap(curves, [1, 16, 64])

    m500 = load_jsonl(DATA)
    test_tok = [
        (row["unique_id"], norm(row["problem"]), str(row["answer"]).strip()) for row in m500
    ]
    test_ng = [(uid, ngrams(tk, 8), ans) for uid, tk, ans in test_tok]
    sibling_train_keys = {"edge": set(), "uniform": set()}
    sibling_pairs = []
    for arm, path in (("edge", R / "edge_train.jsonl"), ("uniform", R / "uniform_train.jsonl")):
        for row in load_jsonl(path):
            tk = norm(row["problem"])
            ng = ngrams(tk, 8)
            if not ng:
                continue
            for uid, tng, tans in test_ng:
                if not tng:
                    continue
                jac = len(ng & tng) / len(ng | tng)
                if jac >= 0.2:
                    sibling_train_keys[arm].add(row["problem"].strip())
                    sibling_pairs.append(
                        {
                            "arm": arm,
                            "test_id": uid,
                            "jaccard": round(jac, 3),
                            "ratio": round(
                                SequenceMatcher(None, " ".join(tk), " ".join(norm(
                                    next(r["problem"] for r in m500 if r["unique_id"] == uid)
                                ))).ratio(),
                                3,
                            ),
                            "same_answer": str(row["answer"]).strip() == tans,
                            "train_answer": str(row["answer"]).strip(),
                            "test_answer": tans,
                            "train_head": row["problem"][:140],
                        }
                    )

    def write_v2(src: Path, dest: Path, arm: str) -> int:
        kept = []
        for row in load_jsonl(src):
            if row["problem"].strip() in sibling_train_keys[arm]:
                continue
            kept.append(row)
        with dest.open("w") as f:
            for row in kept:
                f.write(json.dumps(row) + "\n")
        return len(kept)

    edge_n = write_v2(R / "edge_train.jsonl", R / "edge_train_v2.jsonl", "edge")
    uniform_n = write_v2(R / "uniform_train.jsonl", R / "uniform_train_v2.jsonl", "uniform")

    summary = {
        "chains": chain_index,
        "reflection": reflection_report,
        "bootstrap_n": 10000,
        "bootstrap": boot,
        "siblings_removed": {
            "pairs": len(sibling_pairs),
            "edge_removed": 225 - edge_n,
            "uniform_removed": 225 - uniform_n,
            "edge_v2": edge_n,
            "uniform_v2": uniform_n,
            "pairs_detail": sibling_pairs,
        },
    }
    (R / "phase_a_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({
        "chains": len(chain_index),
        "edge_v2": edge_n,
        "uniform_v2": uniform_n,
        "siblings": len(sibling_pairs),
        "boot_edge_minus_uniform": boot["edge_minus_uniform"],
        "refl_base_loops": reflection_report["base"]["loops_removed"]["loops_dropped"],
        "refl_base_wait_cs_all": reflection_report["base"]["all"]["wait_case_sensitive"],
        "refl_base_wait_cs_clean": reflection_report["base"]["loops_removed"]["wait_case_sensitive"],
        "refl_any": {
            arm: {
                "all": reflection_report[arm]["all"]["any_completion"],
                "clean": reflection_report[arm]["loops_removed"]["any_completion"],
                "dropped": reflection_report[arm]["loops_removed"]["loops_dropped"],
            }
            for arm in runs
        },
    }, indent=2))


if __name__ == "__main__":
    main()
