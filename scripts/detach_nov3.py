"""Short Colab cell: start the pipeline in its own session and return.

The training process is not a child of this cell, so closing the laptop does
not deliver SIGHUP to it and does not depend on this websocket staying up.
"""
import os
import subprocess
import sys
from pathlib import Path

os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["HF_HOME"] = "/content/hf"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

root = Path("/content/col864")
tar = Path("/content/col864_project.tgz")
root.mkdir(parents=True, exist_ok=True)
if not (root / "scripts" / "phase_bc_nov3.py").exists():
    subprocess.check_call(["tar", "-xzf", str(tar), "-C", str(root)])

results = root / "results"
results.mkdir(parents=True, exist_ok=True)
for name in (
    "edge_train_v2.jsonl",
    "uniform_train_v2.jsonl",
    "edge_train.jsonl",
    "uniform_scored.jsonl",
    "math_train_pool.jsonl",
    "boundary_ids.json",
    "boundary_base.jsonl",
    "boundary_edge.jsonl",
    "boundary_uniform.jsonl",
    "contamination_probe.jsonl",
    "pool_scored_n8.jsonl",
    "uniform_filtered_v2.jsonl",
):
    src = Path("/content") / name
    if src.exists():
        dest = results / name
        dest.write_bytes(src.read_bytes())
        print(f"COPIED {name} {dest.stat().st_size}", flush=True)

already = subprocess.run(["pgrep", "-f", "phase_bc_nov3.py"], capture_output=True, text=True)
if already.returncode == 0 and already.stdout.strip():
    print(f"ALREADY_RUNNING {already.stdout.strip()}", flush=True)
    raise SystemExit(0)

log = open("/content/progress_nov3.txt", "a", buffering=1)
proc = subprocess.Popen(
    [sys.executable, "-u", str(root / "scripts" / "phase_bc_nov3.py"), str(root), "all"],
    stdout=log,
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
print(f"DETACHED_PID {proc.pid}", flush=True)
