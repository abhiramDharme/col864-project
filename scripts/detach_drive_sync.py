import subprocess
import sys
from pathlib import Path

already = subprocess.run(["pgrep", "-f", "drive_sync_phase_d.py"], capture_output=True, text=True)
if already.returncode == 0 and already.stdout.strip():
    print(f"SYNC_ALREADY {already.stdout.strip()}", flush=True)
    raise SystemExit(0)

script = Path("/content/col864/scripts/drive_sync_phase_d.py")
if not script.exists():
    script = Path("/content/drive_sync_phase_d.py")
log = open("/content/drive_sync_phase_d.log", "a", buffering=1)
proc = subprocess.Popen(
    [sys.executable, "-u", str(script)],
    stdout=log,
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
print(f"SYNC_PID {proc.pid}", flush=True)
