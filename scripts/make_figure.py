#!/usr/bin/env python3
"""Build Figure 1 and the problem-partition table from graded jsonl files.

Pass ``--run`` once per checkpoint. With exactly two runs, the first is the
base model and the second is the post-trained model. That order defines
``c_base`` and ``c_rl`` in the partition.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from col864_eval.report import align_by_id, curve_for, load_jsonl, partition_table, write_figure

KS = [1, 2, 4, 8, 16, 32, 64]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", nargs=2, metavar=("LABEL", "JSONL"), required=True)
    parser.add_argument("--figure", type=Path, default=Path("results/fig1_passk.pdf"))
    parser.add_argument("--table", type=Path, default=Path("results/table1_partition.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    loaded = {label: load_jsonl(Path(path)) for label, path in args.run}
    curves = {label: curve_for(rows, KS) for label, rows in loaded.items()}
    write_figure(curves, args.figure)
    print(f"wrote {args.figure}")
    for label, curve in curves.items():
        pretty = ", ".join(f"@{k}={curve[k]:.3f}" for k in sorted(curve))
        print(f"{label}: {pretty}")

    labels = [label for label, _ in args.run]
    if len(labels) == 2:
        pairs = align_by_id(loaded[labels[0]], loaded[labels[1]])
        table = partition_table(pairs)
        table["base_tag"] = labels[0]
        table["rl_tag"] = labels[1]
        args.table.parent.mkdir(parents=True, exist_ok=True)
        args.table.write_text(json.dumps({k: v for k, v in table.items() if k != "problems"}, indent=2))
        problems_path = args.table.with_name(args.table.stem + "_problems.jsonl")
        with problems_path.open("w") as handle:
            for row in table["problems"]:
                handle.write(json.dumps(row) + "\n")
        print(f"wrote {args.table}")
        print(table["counts"])


if __name__ == "__main__":
    main()
