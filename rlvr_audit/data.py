"""Dataset loading and deterministic stratified splitting utilities."""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _normalize_row(row: dict, index: int, prefix: str = "item") -> dict:
    level = row.get("level", 0)
    if isinstance(level, str) and level.lower().startswith("level"):
        level_num = int(level.split()[-1])
    else:
        try:
            level_num = int(level)
        except (TypeError, ValueError):
            level_num = 0
    return {
        "unique_id": str(row.get("unique_id", row.get("id", f"{prefix}_{index}"))),
        "problem": row["problem"],
        "answer": str(row["answer"]),
        "subject": row.get("subject", ""),
        "level": level_num,
        "solution": row.get("solution", ""),
    }


def load_jsonl(path: str | Path, prefix: str = "item") -> list[dict]:
    """Load a JSONL or JSON array dataset into normalized problem dicts."""
    p = Path(path)
    if p.suffix == ".jsonl":
        raw = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    else:
        raw = json.loads(p.read_text())
    return [_normalize_row(row, i, prefix=prefix) for i, row in enumerate(raw)]


def load_math500(path: str | Path | None = None) -> list[dict]:
    """Load the 500-problem MATH-500 evaluation benchmark."""
    target = Path(path) if path is not None else DATA_DIR / "math500_test.jsonl"
    return load_jsonl(target, prefix="math500")


def stratified_subset(rows: list[dict], n: int, seed: int = 42) -> list[dict]:
    """Draw a deterministic level-stratified subset using largest-remainder allocation."""
    if n <= 0 or n >= len(rows):
        return sorted(rows, key=lambda r: r["unique_id"])

    by_level: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        by_level[row["level"]].append(row)
    levels = sorted(by_level)
    if n < len(levels):
        raise ValueError(f"Requested subset size n={n} is smaller than level count ({len(levels)})")

    rng = random.Random(seed)
    alloc = {lv: 1 for lv in levels}
    remaining = n - len(levels)
    caps = {lv: len(by_level[lv]) - 1 for lv in levels}
    total_extra = sum(caps.values())
    raw = {lv: remaining * caps[lv] / total_extra for lv in levels}
    floors = {lv: int(raw[lv]) for lv in levels}
    for lv in levels:
        alloc[lv] += floors[lv]
    leftover = remaining - sum(floors.values())
    for lv in sorted(levels, key=lambda k: (raw[k] - floors[k], k), reverse=True)[:leftover]:
        alloc[lv] += 1

    chosen: list[dict] = []
    for lv in levels:
        pool = list(by_level[lv])
        rng.shuffle(pool)
        chosen.extend(pool[: min(alloc[lv], len(pool))])
    chosen.sort(key=lambda r: (r["level"], r["unique_id"]))
    return chosen
