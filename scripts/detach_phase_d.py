"""Detached Colab launcher for phase_d_workshop.py."""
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
subprocess.check_call(["tar", "-xzf", str(tar), "-C", str(root)])

results = root / "results"
results.mkdir(parents=True, exist_ok=True)
for name in (
    "edge_train_v2.jsonl",
    "uniform_train_v2.jsonl",
    "uniform_filtered_v2.jsonl",
    "boundary_ids.json",
    "boundary_uniform_filtered.jsonl",
):
    src = Path("/content") / name
    if src.exists():
        (results / name).write_bytes(src.read_bytes())

already = subprocess.run(["pgrep", "-f", "phase_d_workshop.py"], capture_output=True, text=True)
if already.returncode == 0 and already.stdout.strip():
    print(f"ALREADY_RUNNING {already.stdout.strip()}", flush=True)
    raise SystemExit(0)

stage = os.environ.get("COL864_STAGE", "all")
log = open("/content/progress_phase_d.txt", "a", buffering=1)
proc = subprocess.Popen(
    [sys.executable, "-u", str(root / "scripts" / "phase_d_workshop.py"), str(root), stage],
    stdout=log,
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
print(f"DETACHED_PID {proc.pid} stage={stage}", flush=True)
