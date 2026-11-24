"""Copy Phase D outputs to Google Drive from the Colab VM.

Runs detached. Small result files are refreshed every cycle. Each finished
checkpoint is copied once, newest step per arm only.
"""
import shutil
import time
from pathlib import Path

SRC = Path("/content/col864")
DST = Path("/content/drive/MyDrive/col864_phase_d")
LOG = Path("/content/drive_sync_phase_d.log")


def log(msg: str) -> None:
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as handle:
        handle.write(line + "\n")


def copy_file(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    shutil.copy2(src, tmp)
    tmp.replace(dest)


def sync_small() -> int:
    n = 0
    results = SRC / "results"
    if results.exists():
        for path in results.iterdir():
            if not path.is_file() or path.stat().st_size > 200_000_000:
                continue
            dest = DST / "results" / path.name
            if dest.exists() and dest.stat().st_size == path.stat().st_size:
                continue
            copy_file(path, dest)
            n += 1
    progress = Path("/content/progress_phase_d.txt")
    if progress.exists():
        copy_file(progress, DST / "progress_phase_d.txt")
        n += 1
    return n


def newest_done_steps() -> list[Path]:
    found = []
    roots = [SRC / "ckpts", SRC]
    seen = set()
    for root in roots:
        if not root.exists():
            continue
        for done in root.glob("*/step_*/DONE"):
            step = done.parent
            arm = step.parent.name
            if arm in seen:
                continue
            # keep scanning; pick max step below
        by_arm: dict[str, Path] = {}
        for done in root.glob("*/step_*/DONE"):
            step = done.parent
            arm = step.parent.name
            prev = by_arm.get(arm)
            if prev is None or step.name > prev.name:
                by_arm[arm] = step
        for arm, step in by_arm.items():
            key = f"{arm}/{step.name}"
            if key not in seen:
                seen.add(key)
                found.append(step)
    return found


def sync_checkpoints() -> None:
    for step in newest_done_steps():
        arm = step.parent.name
        dest = DST / "ckpts" / arm / step.name
        marker = dest / "COPIED"
        if marker.exists():
            continue
        weights = step / "model.safetensors"
        if not weights.exists() or weights.stat().st_size < 1_000_000_000:
            continue
        log(f"CKPT_START {arm}/{step.name}")
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(step, dest)
        marker.write_text("ok\n")
        log(f"CKPT_DONE {arm}/{step.name}")


def main() -> None:
    DST.mkdir(parents=True, exist_ok=True)
    log("SYNC_START")
    while True:
        try:
            n = sync_small()
            if n:
                log(f"SMALL {n}")
            sync_checkpoints()
        except Exception as exc:
            log(f"SYNC_ERROR {exc}")
        time.sleep(120)


if __name__ == "__main__":
    main()
