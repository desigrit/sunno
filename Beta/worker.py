"""One fresh worker per method. The parent owns this process group and its helpers."""
import json
import os
import sys
import threading
from pathlib import Path


def main():
    protocol = os.fdopen(os.dup(1), "w", encoding="utf8", newline="\n")
    os.dup2(2, 1)
    lock = threading.Lock()

    def send(payload):
        with lock:
            print(json.dumps(payload, ensure_ascii=False), file=protocol, flush=True)

    def status(message):
        send(dict(type="progress", message=message))

    try:
        from .engines import METHODS, load_engine
        key, mode, path, custom, interviews = sys.argv[1:]
        method = METHODS[key]
        if not mode.startswith("live:"):
            from .bench import evaluate
            result = evaluate(method, mode, status, custom or None, interviews or None)
            Path(path).write_text(json.dumps(result, ensure_ascii=False), encoding="utf8")
            return
        from server.capture import CaptureManager
        from server.capture_target import AudioTarget
        from .pipeline import CaptionPipeline, SessionController
        engine = load_engine(method, status)
        controller = SessionController()
        target = AudioTarget(mode.split(":")[1], follow_default=True)

        def forward(event):
            if event["type"] in ("partial", "final", "discard", "correction", "status", "error", "input"):
                send({k: event[k] for k in ("type", "id", "state", "message", "text", "running") if k in event})

        capture = CaptureManager(target, controller, forward, key)
        pipeline = CaptionPipeline(engine.settings, engine, forward, should_run=lambda: controller.is_running)

        def controls():
            for command in sys.stdin:
                if command.strip() == "pause":
                    controller.pause()
                elif command.strip() == "resume":
                    controller.start()
                    capture.retry()
                elif command.strip() == "retry":
                    capture.retry()
            controller.shutdown()

        threading.Thread(target=controls, daemon=True).start()
        try:
            capture.run(pipeline)
        finally:
            if pipeline._worker_started:
                pipeline.close()
            else:
                engine.shutdown()
    except Exception as exc:
        send(dict(type="failure", message=(str(exc) or type(exc).__name__)[:550]))
        sys.exit(1)


if __name__ == "__main__":
    main()
