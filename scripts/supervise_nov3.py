#!/usr/bin/env python3
"""Keep the Nov 3 Colab pipeline alive and copy checkpoints to the Mac.

This process does not stop the VM when it exits. The remote training is
detached, and each 40-step weight snapshot is copied here so a dead VM can
be resumed.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

COLAB = str(Path.home() / ".local/bin/colab")
SESSION = "col864-a100"
ROOT = Path("/Users/abhiramdharme/COL/COL864/project")
DEST = ROOT / "results"
RESUME = DEST / "resume"
LOG = Path("/tmp/col864_nov3_exec.log")
KEY = str(Path.home() / ".ssh/id_ed25519")
PROXY = f"{COLAB} ssh --proxy-mode -s {SESSION}"

DATA_FILES = [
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
]
SMALL_RESULTS = [
    "contamination_summary.json",
    "train_stats_grpo_edge_v2.json",
    "train_stats_grpo_uniform_v2.json",
    "train_stats_grpo_uniform_filtered_v2.json",
    "train_stats_grpo_edge_random_v2.json",
    "weight_drift.json",
    "boundary_uniform.jsonl",
    "boundary_uniform_filtered.jsonl",
    "boundary_edge_random.jsonl",
    "grpo_edge_random_v2_150.jsonl",
    "grpo_uniform_filtered_v2_150.jsonl",
    "grpo_edge_v2_150.jsonl",
    "grpo_uniform_v2_150.jsonl",
    "crosscoder_edge_summary.json",
    "live_step.txt",
    "nov3_error.txt",
]


def run(cmd: list[str], timeout: int = 180) -> subprocess.CompletedProcess:
    print("CMD", " ".join(cmd[:6]), flush=True)
    return subprocess.run(cmd, text=True, capture_output=True, timeout=timeout)


def session_alive() -> bool:
    result = run([COLAB, "status"], timeout=60)
    text = result.stdout + result.stderr
    return SESSION in text and "not found" not in text and "No active sessions" not in text


def ensure_session() -> None:
    if session_alive():
        print("SESSION_UP", flush=True)
        return
    for attempt in range(1, 7):
        print(f"SESSION_ATTEMPT {attempt}", flush=True)
        result = run([COLAB, "new", "-s", SESSION, "--gpu", "A100", "--high-mem"], timeout=180)
        print(result.stdout, result.stderr, flush=True)
        if result.returncode == 0 and session_alive():
            return
        time.sleep(20)
    raise SystemExit("could not create a Colab session")


def ssh(remote_cmd: str, timeout: int = 120) -> subprocess.CompletedProcess:
    return run(
        [
            "ssh",
            "-i",
            KEY,
            "-o",
            f"ProxyCommand={PROXY}",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "LogLevel=ERROR",
            "root@colab-runtime",
            remote_cmd,
        ],
        timeout=timeout,
    )


def scp(source: str, dest: str, timeout: int = 3600) -> subprocess.CompletedProcess:
    return run(
        [
            "scp",
            "-r",
            "-i",
            KEY,
            "-o",
            f"ProxyCommand={PROXY}",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "LogLevel=ERROR",
            source,
            dest,
        ],
        timeout=timeout,
    )


def upload_inputs() -> None:
    tar = Path("/tmp/col864_project.tgz")
    subprocess.check_call(
        [
            "tar",
            "-C",
            str(ROOT),
            "-czf",
            str(tar),
            "--exclude",
            "__pycache__",
            "--exclude",
            "*.pyc",
            "--exclude",
            ".pytest_cache",
            "col864_eval",
            "scripts",
            "data",
        ]
    )
    run([COLAB, "upload", "-s", SESSION, str(tar), "/content/col864_project.tgz"], timeout=180)
    for name in DATA_FILES:
        path = DEST / name
        if path.exists():
            run([COLAB, "upload", "-s", SESSION, str(path), f"/content/{name}"], timeout=180)
    # Push the newest local weight snapshot for each arm back onto a fresh VM.
    if not RESUME.exists():
        return
    for arm_dir in RESUME.iterdir():
        if not arm_dir.is_dir():
            continue
        steps = sorted(p for p in arm_dir.glob("step_*") if (p / "DONE").exists())
        if not steps:
            continue
        latest = steps[-1]
        remote = f"/content/col864/ckpts/{arm_dir.name}/{latest.name}"
        print(f"UPLOAD_CKPT {latest}", flush=True)
        ssh(f"mkdir -p /content/col864/ckpts/{arm_dir.name}")
        copied = scp(str(latest), f"root@colab-runtime:{remote}")
        if copied.returncode == 0:
            step = (latest / "DONE").read_text().strip()
            ssh(
                f"printf '%s\\n%s\\n' {step} {remote} > /content/col864/ckpts/{arm_dir.name}/latest.txt"
            )


def ensure_install() -> None:
    probe = run(
        [COLAB, "exec", "-s", SESSION, "-f", "/tmp/col864_deps.py", "--timeout", "120"],
        timeout=180,
    )
    if "DEPS_OK" in probe.stdout:
        print("DEPS_OK", flush=True)
        return
    install = Path("/tmp/col864_install.py")
    result = run([COLAB, "exec", "-s", SESSION, "-f", str(install), "--timeout", "1800"], timeout=1900)
    print(result.stdout[-500:], result.stderr[-500:], flush=True)
    if result.returncode != 0:
        raise SystemExit("install failed")


def remote_running() -> bool:
    result = ssh("pgrep -f phase_bc_nov3.py || true")
    return "phase_bc_nov3.py" in (result.stdout or "")


def launch() -> None:
    if remote_running():
        print("REMOTE_ALREADY_RUNNING", flush=True)
        return
    result = run(
        [COLAB, "exec", "-s", SESSION, "-f", str(ROOT / "scripts/detach_nov3.py"), "--timeout", "180"],
        timeout=240,
    )
    print(result.stdout, result.stderr, flush=True)
    if result.returncode != 0:
        raise SystemExit("detach failed")


def pull_small() -> None:
    run([COLAB, "download", "-s", SESSION, "/content/progress_nov3.txt", str(LOG)], timeout=120)
    for name in SMALL_RESULTS:
        run(
            [COLAB, "download", "-s", SESSION, f"/content/col864/results/{name}", str(DEST / name)],
            timeout=180,
        )


def pull_checkpoints() -> None:
    listed = ssh("find /content/col864/ckpts -name DONE -printf '%p\\n' 2>/dev/null || true")
    newest: dict[str, str] = {}
    for remote_done in (listed.stdout or "").splitlines():
        remote_done = remote_done.strip()
        if not remote_done:
            continue
        arm = Path(remote_done).parent.parent.name
        if remote_done > newest.get(arm, ""):
            newest[arm] = remote_done
    for remote_done in newest.values():
        remote_done = remote_done.strip()
        if not remote_done:
            continue
        remote_dir = str(Path(remote_done).parent)
        arm = Path(remote_dir).parent.name
        step_name = Path(remote_dir).name
        local_dir = RESUME / arm / step_name
        if (local_dir / "DONE").exists():
            continue
        partial = Path(str(local_dir) + ".partial")
        partial.parent.mkdir(parents=True, exist_ok=True)
        if partial.exists():
            subprocess.run(["rm", "-rf", str(partial)], check=False)
        print(f"SCP_CKPT {remote_dir}", flush=True)
        copied = scp(f"root@colab-runtime:{remote_dir}", str(partial))
        if copied.returncode != 0 or not (partial / "DONE").exists():
            print(f"SCP_FAIL {remote_dir} {copied.stderr[-300:]}", flush=True)
            continue
        local_dir.parent.mkdir(parents=True, exist_ok=True)
        partial.rename(local_dir)
        print(f"CKPT_LOCAL {local_dir}", flush=True)
        for old in local_dir.parent.glob("step_*"):
            if old != local_dir:
                subprocess.run(["rm", "-rf", str(old)], check=False)


def pipeline_done() -> bool:
    if not LOG.exists():
        return False
    return "NOV3_PIPELINE_DONE" in LOG.read_text(errors="replace")


def main() -> None:
    RESUME.mkdir(parents=True, exist_ok=True)
    while not pipeline_done():
        try:
            ensure_session()
            if not remote_running():
                upload_inputs()
                ensure_install()
                launch()
            pull_small()
            pull_checkpoints()
        except subprocess.TimeoutExpired as exc:
            print(f"TIMEOUT {exc}", flush=True)
        except Exception as exc:
            print(f"SUPERVISOR_ERROR {exc}", flush=True)
        time.sleep(90)
    print("SUPERVISOR_DONE", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("SUPERVISOR_STOPPED_LOCALLY session left running", flush=True)
        sys.exit(0)
