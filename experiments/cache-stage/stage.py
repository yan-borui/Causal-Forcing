"""Bounded stage driver. All GPU work is delegated to the foreground lock wrapper."""

from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback
from zoneinfo import ZoneInfo

from protocol import BASE, ROOT, read, save
from summarize import SINGLES, SIZE, export

ZONE = ZoneInfo("Asia/Shanghai")
QUEUE = Path("/data/course-queue-20261207-0045")
DONE = QUEUE / "1.done"
FIRST = datetime(2026, 12, 7, 3, 15, tzinfo=ZONE).timestamp()
END = datetime(2026, 12, 7, 5, 14, 45, tzinfo=ZONE).timestamp()
LOGS = BASE / "logs"
LAUNCH = BASE / "src/launch.sh"


def stamp(message):
    print(datetime.now(ZONE).isoformat(timespec="seconds"), message, flush=True)


def failed(label, details):
    # Logs contain only the course project, relative filenames and worker messages.
    details = re.sub(
        r"(?i)(password|token|api_key|secret)=\S+", r"\1=[redacted]", details
    )
    details = details.replace(str(ROOT), "$CF_ROOT").replace(str(BASE), "$RUN")
    with (BASE / "FAILED.md").open("a", encoding="utf-8") as f:
        f.write(f"\n## {label}\n\n```text\n{details.rstrip()}\n```\n")
    stamp("SKIP " + label)


def job(phase, split, arm, count):
    label = f"{phase}-{split}-{arm}-{count}"
    limit = FIRST if phase in ("first", "check") else END
    if time.time() >= limit:
        failed(label, "Time budget exhausted before admission. Saved files retained.")
        return False
    logfile = LOGS / f"{label}.log"
    stamp("START " + label)
    with logfile.open("a", encoding="utf-8") as stream:
        rc = subprocess.call(
            ["bash", str(LAUNCH), phase, split, arm, str(count)],
            cwd=ROOT,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    stamp(f"EXIT {label} {rc}")
    if rc:
        failed(f"{label} exit {rc}", logfile.read_text(errors="replace"))
        return False
    return True


def handoff(status):
    # No worker is live here. Do not publish an early release while an invocation
    # still owns this stage's lock, even if waiting for the shared course lock.
    with (BASE / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not DONE.exists():
            save(
                QUEUE / "1.done",
                dict(
                    stage=1,
                    status=status,
                    time=datetime.now(ZONE).isoformat(timespec="seconds"),
                ),
            )
        stamp("HANDOFF " + status)


def main():
    jobs = []
    first_order = list(SINGLES)
    if sys.argv[1:] == ["--d2-first"]:
        first_order = ["D2", "S2", "C1", "D1"]
    if not any((BASE / "metrics").glob("001-D*.json")):
        raise RuntimeError("Complete the locked single-sample startup check first.")
    if not job("first", "dev", "attention", 12):
        return "baseline_failed"
    for arm in first_order:
        if job("first", "dev", arm, 12):
            jobs.append(("dev", arm))
            export(BASE, jobs)
            save(BASE / "completed.json", jobs)
    if not jobs:
        return "no_complete_arms"
    decision = export(BASE, jobs)
    decision["screened"] = [a for s, a in jobs if s == "dev"]
    save(BASE / "decision.json", decision)
    stamp("DECISION " + json.dumps(decision))
    held_ready = False
    for split, arm in decision["plan"]:
        if time.time() >= END:
            break
        if split == "heldout" and not held_ready:
            held_ready = job("next", split, "attention", SIZE[split])
            if not held_ready:
                break
        if job("next", split, arm, SIZE[split]):
            jobs.append((split, arm))
            save(BASE / "completed.json", jobs)
    return (
        "complete" if len(jobs) == len(SINGLES) + len(decision["plan"]) else "partial"
    )


if __name__ == "__main__":
    lock = (BASE / "driver.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
    if DONE.exists():
        sys.exit("Stage already handed off")
    (BASE / "driver.pid").write_text(str(os.getpid()))
    status = "failed"
    try:
        status = main()
    except Exception:
        failed("Driver", traceback.format_exc())
        raise
    finally:
        handoff(status)
    if (BASE / "completed.json").exists():
        export(BASE, read(BASE / "completed.json"))
    stamp("FINISHED " + status)
