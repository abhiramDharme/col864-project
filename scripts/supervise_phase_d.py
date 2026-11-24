#!/usr/bin/env python3
"""Colab A100 High-RAM supervisor for Phase D workshop experiments.

Creates/reuses `col864-a100`, streams any already-saved step-200 checkpoints from
the local 39GB tar over SSH without duplicating them on Mac disk, installs deps,
launches detached `phase_d_workshop.py`, pulls results/checkpoints, and STOPS the
VM automatically once `PHASE_D_ALL_DONE` (or target stage done) is reached.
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
HPC_TAR = Path("/Users/abhiramdharme/COL/COL864/from_hpc/col864_results_2026-11-11.tar")
LOG = Path("/tmp/col864_phase_d_exec.log")
KEY = str(Path.home() / ".ssh/id_ed25519")
PROXY = f"{COLAB} ssh --proxy-mode -s {SESSION}"

DATA_FILES = [
    "edge_train_v2.jsonl",
    "uniform_train_v2.jsonl",
    "uniform_filtered_v2.jsonl",
    "boundary_ids.json",
    "boundary_uniform_filtered.jsonl",
]

SAVED_ARMS = [
    "grpo_edge_v2",
    "grpo_uniform_filtered_v2",
    "grpo_edge_random_v2",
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
    raise SystemExit("could not create a Colab A100 High-RAM session")


def ssh(remote_cmd: str, timeout: int = 180) -> subprocess.CompletedProcess:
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
    run([COLAB, "upload", "-s", SESSION, str(tar), "/content/col864_project.tgz"], timeout=300)
    for name in DATA_FILES:
        path = DEST / name
        if path.exists():
            run([COLAB, "upload", "-s", SESSION, str(path), f"/content/{name}"], timeout=180)

    # Stream saved step_0200 checkpoints from HPC_TAR directly to Colab over SSH (0 extra Mac disk)
    if HPC_TAR.exists():
        for arm in SAVED_ARMS:
            check = ssh(f"test -f /content/col864/{arm}/config.json && echo PRESENT || echo MISSING")
            if "PRESENT" in (check.stdout or ""):
                continue
            print(f"STREAM_CKPT {arm} from {HPC_TAR.name}", flush=True)
            prefix = f"results/resume/{arm}/step_0200"
            stream_cmd = (
                f"tar -xOf '{HPC_TAR}' '{prefix}/model.safetensors' | "
                f"ssh -i '{KEY}' -o 'ProxyCommand={PROXY}' -o StrictHostKeyChecking=no "
                f"-o UserKnownHostsFile=/dev/null -o LogLevel=ERROR root@colab-runtime "
                f"'mkdir -p /content/col864/{arm} && cat > /content/col864/{arm}/model.safetensors'"
            )
            r1 = subprocess.run(["zsh", "-c", stream_cmd], timeout=1800, text=True, capture_output=True)
            if r1.returncode != 0:
                print(f"STREAM_WARN {arm} weights rc={r1.returncode} {r1.stderr[-200:]}", flush=True)
                continue
            for meta in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "DONE"):
                mc = (
                    f"tar -xOf '{HPC_TAR}' '{prefix}/{meta}' | "
                    f"ssh -i '{KEY}' -o 'ProxyCommand={PROXY}' -o StrictHostKeyChecking=no "
                    f"-o UserKnownHostsFile=/dev/null -o LogLevel=ERROR root@colab-runtime "
                    f"'cat > /content/col864/{arm}/{meta}'"
                )
                subprocess.run(["zsh", "-c", mc], timeout=120, check=False)
            print(f"STREAM_OK {arm}", flush=True)


def ensure_install() -> None:
    probe = run(
        [COLAB, "exec", "-s", SESSION, "-f", str(ROOT / "scripts/col864_deps.py"), "--timeout", "120"],
        timeout=180,
    )
    if "DEPS_OK" in probe.stdout:
        print("DEPS_OK", flush=True)
        return
    result = run(
        [COLAB, "exec", "-s", SESSION, "-f", str(ROOT / "scripts/col864_install.py"), "--timeout", "1800"],
        timeout=1900,
    )
    print(result.stdout[-500:], result.stderr[-500:], flush=True)
    if result.returncode != 0:
        raise SystemExit("install failed")


def remote_running() -> bool:
    result = ssh("pgrep -f phase_d_workshop.py || true")
    return "phase_d_workshop.py" in (result.stdout or "")


def launch() -> None:
    if remote_running():
        print("REMOTE_ALREADY_RUNNING", flush=True)
        return
    result = run(
        [COLAB, "exec", "-s", SESSION, "-f", str(ROOT / "scripts/detach_phase_d.py"), "--timeout", "180"],
        timeout=240,
    )
    print(result.stdout, result.stderr, flush=True)
    if result.returncode != 0:
        raise SystemExit("detach failed")


def pull_small() -> None:
    run([COLAB, "download", "-s", SESSION, "/content/progress_phase_d.txt", str(LOG)], timeout=120)
    listed = ssh("ls -1 /content/col864/results/phase_d_* /content/col864/results/train_stats_* /content/col864/results/boundary_* /content/col864/results/live_step.txt 2>/dev/null || true")
    for remote_p in (listed.stdout or "").splitlines():
        remote_p = remote_p.strip()
        if not remote_p:
            continue
        fname = Path(remote_p).name
        run([COLAB, "download", "-s", SESSION, remote_p, str(DEST / fname)], timeout=180)


def pipeline_done() -> bool:
    if not LOG.exists():
        return False
    return "PHASE_D_ALL_DONE" in LOG.read_text(errors="replace")


def main() -> None:
    while not pipeline_done():
        try:
            ensure_session()
            if not remote_running():
                upload_inputs()
                ensure_install()
                launch()
            pull_small()
        except subprocess.TimeoutExpired as exc:
            print(f"TIMEOUT {exc}", flush=True)
        except Exception as exc:
            print(f"SUPERVISOR_ERROR {exc}", flush=True)
        if pipeline_done():
            break
        time.sleep(90)
    pull_small()
    print("STOPPING_SESSION_ON_COMPLETION", flush=True)
    run([COLAB, "stop", "-s", SESSION], timeout=120)
    print("SUPERVISOR_DONE", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("SUPERVISOR_STOPPED_LOCALLY", flush=True)
        sys.exit(0)
