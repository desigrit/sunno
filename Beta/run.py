"""Isolated, sequential replay. A missing or failed method cannot become a different test."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import threading
import time

import psutil
from server.paths import data_dir
from . import report
from .engines import METHODS, VERSION


def metadata(keys, suite, interviews, repeat):
    reviewed = False
    if interviews:
        from .interviews import read_set
        _, reviewed = read_set(interviews, suite)
    return dict(methods=keys, version=VERSION, date=datetime.now().astimezone().isoformat(timespec="seconds"),
                hardware=platform.machine(), ram=round(psutil.virtual_memory().total / 2**30),
                os=platform.version(), suite=suite, repeat=repeat, interviews=bool(interviews), reviewed=reviewed)


def save(folder, meta, rows):
    gpu = next((r["gpu"]["name"] for r in rows if r.get("gpu", {}).get("name")), None)
    return report.write(folder, dict(meta, hardware=gpu or meta["hardware"]), rows)


def send(kind, message="", **values):
    print(json.dumps(dict(type=kind, message=message, **values)), flush=True)


def trial(key, suite, path, interviews, label, cancelled):
    args = [sys.executable, "-B", "-u", "-m", "Beta.worker", key, suite, str(path), "", interviews or ""]
    env = dict(os.environ, PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2")
    with subprocess.Popen(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          stdin=subprocess.DEVNULL, encoding="utf8", errors="replace",
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as p:
        expired = threading.Event()
        finished = threading.Event()
        last = time.monotonic()

        def watch():
            while not finished.wait(.25):
                if cancelled.is_set() or time.monotonic() - last > 1800:
                    if not cancelled.is_set():
                        expired.set()
                    if p.poll() is None:
                        p.kill()
                    return

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        message = ""
        try:
            for line in p.stdout:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                last = time.monotonic()
                if event["type"] == "failure":
                    message = event["message"]
                else:
                    send("progress", label + " · " + event["message"])
            code = p.wait()
        finally:
            finished.set()
            watcher.join()
        if cancelled.is_set():
            return dict(status="cancelled", message="Stopped")
        if expired.is_set():
            return dict(status="failed", message="No progress for 30 minutes")
        if code or not path.is_file():
            return dict(status="failed", message=message or f"Worker exited with code {code}")
        return json.loads(path.read_bytes())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["smoke", "quick", "full", "endurance"], default="quick")
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--interviews")
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    keys = list(dict.fromkeys(args.methods.split(",")))
    if not set(keys).issubset(METHODS):
        raise ValueError("Choose at least one available method.")
    repeat = 2 if args.repeat else 1
    meta = metadata(keys, args.suite, args.interviews, repeat)
    folder = args.out or data_dir() / "Reports" / datetime.now().strftime("%Y-%m-%d %H-%M-%S-%f")
    folder.mkdir(exist_ok=True, parents=True)
    if any((folder/name).exists() for name in ["results.json", "Report.html"]):
        raise ValueError("Choose an empty report folder.")
    cancelled = threading.Event()
    if args.interactive:
        def controls():
            for line in sys.stdin:
                if line.strip() == "stop":
                    break
            cancelled.set()
        threading.Thread(target=controls, daemon=True).start()
    rows = []
    plan = [(k, n+1) for n in range(repeat) for k in (keys if not n else reversed(keys))]
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        for index, (key, number) in enumerate(plan, 1):
            label = f"{index}/{len(plan)} · {METHODS[key]['name']}"
            send("progress", label)
            try:
                row = trial(key, args.suite, Path(temp)/f"{index}.json", args.interviews, label, cancelled)
            except Exception as exc:
                row = dict(status="failed", message=str(exc)[:500])
            rows.append(dict(id=key, trial=number, **row))
            path = save(folder, meta, rows)
            send("saved", label, path=str(path), completed=index, total=len(plan))
            if cancelled.is_set():
                break
    errors = sum(r["status"] == "failed" for r in rows)
    result = ("Stopped" if cancelled.is_set() else
              f"{errors} of {len(rows)} runs failed. See the report." if errors else "Comparison complete")
    send("done", result)
    return 1 if errors else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        send("failure", str(exc)[:500])
        sys.exit(1)
