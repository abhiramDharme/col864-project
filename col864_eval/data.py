"""Load MATH-500 and draw a level-stratified subset.

The Hugging Face split ``HuggingFaceH4/MATH-500`` (test, 500 rows) is the
Lightman et al. subset used by Yue et al. Rows keep ``problem``, ``answer``,
``subject``, ``level``, and ``unique_id``.
"""

from __future__ import annotations

import json
import random
import urllib.request
from collections import defaultdict
from pathlib import Path

MATH500_URL = "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl"
CACHE = Path(__file__).resolve().parents[1] / "data" / "math500_test.jsonl"


def load_math500(path: str | None = None) -> list[dict]:
    if path:
        return _load_local(Path(path))
    if not CACHE.exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MATH500_URL, CACHE)
    return _load_local(CACHE)


def _load_local(path: Path) -> list[dict]:
    if path.suffix == ".jsonl":
        raw = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    else:
        raw = json.loads(path.read_text())
    return [_normalize_row(row, i) for i, row in enumerate(raw)]


def _normalize_row(row: dict, index: int) -> dict:
    level = row.get("level", "")
    if isinstance(level, str) and level.lower().startswith("level"):
        level_num = int(level.split()[-1])
    else:
        level_num = int(level)
    return {
        "unique_id": str(row.get("unique_id", index)),
        "problem": row["problem"],
        "answer": str(row["answer"]),
        "subject": row.get("subject", ""),
        "level": level_num,
        "solution": row.get("solution", ""),
    }


def stratified_subset(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Proportional sample across MATH levels, at least one row per occupied level.

    ``n <= 0`` or ``n >= len(rows)`` returns every row, sorted by id.
    """
    if n <= 0 or n >= len(rows):
        return sorted(rows, key=lambda r: r["unique_id"])
    by_level: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        by_level[row["level"]].append(row)
    levels = sorted(by_level)
    if n < len(levels):
        raise ValueError(f"n={n} is smaller than the number of levels ({len(levels)})")

    rng = random.Random(seed)
    alloc = {level: 1 for level in levels}
    remaining = n - len(levels)
    sizes = {level: len(by_level[level]) - 1 for level in levels}
    total_extra = sum(sizes.values())
    # Largest remainder so the subset tracks the full-set difficulty mix.
    raw = {level: remaining * sizes[level] / total_extra for level in levels}
    floors = {level: int(raw[level]) for level in levels}
    for level in levels:
        alloc[level] += floors[level]
    leftover = remaining - sum(floors.values())
    order = sorted(levels, key=lambda lv: (raw[lv] - floors[lv], lv), reverse=True)
    for level in order[:leftover]:
        alloc[level] += 1

    chosen: list[dict] = []
    for level in levels:
        pool = list(by_level[level])
        rng.shuffle(pool)
        take = min(alloc[level], len(pool))
        chosen.extend(pool[:take])
    chosen.sort(key=lambda r: (r["level"], r["unique_id"]))
    return chosen
