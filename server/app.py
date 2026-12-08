"""Entry point: mic -> VAD -> Whisper -> WebSocket, with the UI served over HTTP."""

from __future__ import annotations

from .startup import startup

import argparse
import asyncio
import functools
import http.server
import json
import socket
import threading
import time
from pathlib import Path

# These are where a broken native dependency shows up, and until 1.0.80 the failure took
# the diagnosis down with it: the traceback named the first failing library and said
# nothing about the ones behind it, on a machine the developer does not own. Reporting
# here and re-raising turns one crash report into the whole picture. A healthy start never
# enters the handler, so this costs nothing.
try:
    from . import cuda_setup  # noqa: F401  (must precede ctranslate2 import)
except Exception:
    # The traceback is captured and printed by the reporter rather than left to a bare
    # re-raise: the frontend keeps only the last three diagnostic lines, so anything
    # printed after the summary would push the summary out of the one window that reaches
    # the user. SystemExit(1) then ends the process exactly as the propagating exception
    # would have, without the interpreter printing the traceback a second time.
    import traceback as _traceback

    _detail = _traceback.format_exc()
    try:
        from .native import print_startup_failure

        print_startup_failure(_detail)
    except Exception:
        print(_detail, flush=True)  # diagnostics must never replace the real traceback
    raise SystemExit(1)

from .config import Settings
from .paths import bundled_model, data_dir, speaker_profiles_path, ui_dir
from .pipeline import CaptionPipeline, SessionController

startup.mark("imports_ready")

UI_DIR = ui_dir()


def _local_ip() -> str:
    """Best-effort LAN address, so the UI can be opened from another device."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))  # no packets sent; just picks the route
        return sock.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        sock.close()


def _fresh_devices() -> list[dict] | None:
    """Re-read the device list in a child process, or None if that could not be done.

    PortAudio fixes its device list at Pa_Initialize, so this process cannot see anything
    plugged in since it started, and it cannot simply look again: re-initialising while a
    capture stream is open invalidates that stream and the next read fails. A child process
    starts its own PortAudio, reads the current hardware, and exits without ever touching
    this one's capture.

    Returning None rather than raising, because the caller's answer to "the refresh did not
    work" is to serve the cached list, which is still usable.
    """
    import os
    import subprocess
    import sys

    root = str(Path(__file__).resolve().parents[1])
    # cwd alone would work here, because Python puts the working directory on sys.path for
    # -m. It is not worth depending on: an embeddable interpreter with a ._pth file does not,
    # and the failure is a ModuleNotFoundError inside a child whose only visible symptom is a
    # refresh button that quietly does nothing. PYTHONPATH says it outright. Prepended rather
    # than assigned so an interpreter that needs its own entries keeps them.
    env = dict(os.environ)
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    env["SUNNO_AUDIO_CHILD"] = "1"

    try:
        proc = subprocess.run(
            [sys.executable, "-m", "server.enum_devices"],
            capture_output=True,
            text=True,
            timeout=4,
            cwd=root,
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception as exc:  # noqa: BLE001  (spawn failure, timeout, missing interpreter)
        print(f"[devices] refresh could not run ({type(exc).__name__}), serving cached list",
              flush=True)
        return None

    if proc.returncode != 0:
        # stderr carries the child's traceback, and also its own diagnostics, so only the
        # last line goes to the log. Device names are never in either.
        tail = (proc.stderr or "").strip().splitlines()[-1:] or ["no detail"]
        print(f"[devices] refresh failed (exit {proc.returncode}): {tail[0]}", flush=True)
        return None

    try:
        payload = json.loads(proc.stdout)
        devices = payload["devices"]
    except Exception as exc:  # noqa: BLE001
        print(f"[devices] refresh returned unreadable output ({type(exc).__name__})", flush=True)
        return None

    if not isinstance(devices, list):
        print("[devices] refresh returned the wrong shape", flush=True)
        return None
    return devices


class _UiRequestHandler(http.server.SimpleHTTPRequestHandler):
    ws_port: int = 8766
    _devices_cache: list[dict] | None = None
    _devices_lock = threading.Lock()

    def end_headers(self) -> None:
        # The UI is served from disk and edited in place; browser caching would silently
        # serve a stale page after every change.
        self.send_header("Cache-Control", "no-store, must-revalidate")
        super().end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?")[0]
        if path == "/config.json":
            self._json({"wsPort": self.ws_port})
            return
        if path == "/devices.json":
            # Fresh enumeration is bounded and isolated from capture and inference.
            fresh = "fresh=1" in self.path.partition("?")[2].split("&")
            with self._devices_lock:
                cached = self._devices_cache
            if fresh or cached is None:
                devices = _fresh_devices()
                if devices is not None:
                    with self._devices_lock:
                        type(self)._devices_cache = devices
                    self._json({"devices": devices})
                    return
                # Falling through to the cached list rather than erroring: a slightly stale
                # picker still lets someone choose a microphone, and an empty one does not.
                # Flagged so the UI can say so in its log instead of quietly believing this
                # was a real refresh.

            payload = {"devices": cached or []}
            if fresh or cached is None:
                payload["stale"] = True
            self._json(payload)
            return
        super().do_GET()

    def _json(self, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:  # silence per-request logging
        pass


def _serve_ui(host: str, port: int, ws_port: int) -> None:
    handler = functools.partial(_UiRequestHandler, directory=str(UI_DIR))
    _UiRequestHandler.ws_port = ws_port
    httpd = http.server.ThreadingHTTPServer((host, port), handler)
    threading.Thread(target=httpd.serve_forever, name="ui-http", daemon=True).start()


def parse_args() -> tuple[Settings, argparse.Namespace]:
    parser = argparse.ArgumentParser(description="Offline live captioning server")
    parser.add_argument("--list-devices", action="store_true", help="list input devices and exit")
    parser.add_argument("--device", default=None, help="input device index or name substring")
    parser.add_argument("--input-kind", choices=("microphone", "loopback", "combined"), default=None)
    parser.add_argument("--endpoint-id", default=None, help="stable Windows audio endpoint ID")
    parser.add_argument("--device-name", default=None, help="remembered input name for migration")
    parser.add_argument("--follow-default", action="store_true", help="follow the Windows default input or output")
    parser.add_argument(
        "--loopback-device", type=int, default=None,
        help="WASAPI output endpoint index to capture instead of the microphone, so system "
             "audio (calls, video) is transcribed",
    )
    parser.add_argument("--wav", default=None, help="replay a WAV file instead of the mic")
    parser.add_argument(
        "--fast", action="store_true", help="with --wav, replay as fast as possible"
    )
    parser.add_argument("--model", default=None,
                        help="Whisper model size; defaults to the best one this hardware "
                             "can keep up with")
    parser.add_argument("--compute-type", default=None,
                        help="ctranslate2 compute type; defaults to float16 on GPU, int8 on CPU")
    parser.add_argument("--compute-device", default="auto", choices=("auto", "cuda", "cpu"),
                        help="where to run the model; 'auto' uses the GPU when one is usable")
    parser.add_argument("--translate-to", default="off", help="local translation target")
    parser.add_argument("--language", default="en", help="forced language, or 'auto'")
    parser.add_argument("--recordings-path", default=None,
                        help="where recordings are written (default: ~/Sunno/Recordings)")
    parser.add_argument("--resume-recording", default=None,
                        help="continue writing into this recording folder rather than "
                             "finalising it; used when restarting mid-recording")
    parser.add_argument("--host", default="127.0.0.1", help="bind address (0.0.0.0 for LAN)")
    parser.add_argument("--http-port", type=int, default=8765)
    parser.add_argument("--ws-port", type=int, default=8766)
    parser.add_argument("--end-silence-ms", type=int, default=520)
    parser.add_argument("--partial-interval-ms", type=int, default=450)
    parser.add_argument(
        "--echo-transcript",
        action="store_true",
        help="print recognised words to the console. Off by default, and deliberately so: "
             "the desktop app captures this process's stdout into a permanent log file, so "
             "echoing transcripts here would leave a plaintext record of every conversation "
             "the app has ever heard, including from people who never consented to it",
    )
    parser.add_argument(
        "--start-stopped",
        action="store_true",
        help="launch paused; press Start in the UI to begin capturing",
    )
    parser.add_argument(
        "--no-speakers", action="store_true", help="disable speaker labelling"
    )
    parser.add_argument("--speaker-labels", choices=("off", "automatic"), default="automatic",
                        help="initial speaker label mode; can be changed without restarting")
    parser.add_argument(
        "--vocabulary",
        default="",
        help="comma-separated names/places to bias transcription (e.g. 'Hyderabad,Priya')",
    )
    args = parser.parse_args()

    device: int | str | None = args.device
    if isinstance(device, str) and device.isdigit():
        device = int(device)

    # Resolve the compute device before anything imports CTranslate2 for real. Most Windows
    # PCs have no usable NVIDIA GPU, and this used to be hardcoded to CUDA — which turned
    # every such machine into an install that raised at startup and never captioned.
    from . import hardware, models as model_catalog

    from .distribution import startup_model

    model = startup_model(args.model)
    compute_device = ("cpu" if model and not model_catalog.uses_cuda(model)
                      else hardware.resolve_device(args.compute_device))
    compute_type = args.compute_type or hardware.compute_type_for(compute_device)
    model = model or hardware.default_model(
        [entry["id"] for entry in model_catalog.catalog_for_platform()], compute_device
    )
    from . import arm_whisper
    if arm_whisper.enabled():
        supported = {entry["id"] for entry in model_catalog.catalog_for_platform()}
        if model not in supported:
            model = hardware.default_model(list(entry["id"] for entry in arm_whisper.CATALOG), "cpu")

    settings = Settings(
        model_size=model,
        device=compute_device,
        compute_type=compute_type,
        language=None if args.language == "auto" else args.language,
        host=args.host,
        http_port=args.http_port,
        ws_port=args.ws_port,
        input_device=device,
        loopback_device=args.loopback_device,
        input_kind=args.input_kind,
        input_endpoint_id=args.endpoint_id,
        input_device_name=args.device_name,
        follow_default_input=args.follow_default,
        recordings_path=args.recordings_path,
        end_silence_ms=args.end_silence_ms,
        partial_interval_ms=args.partial_interval_ms,
        speaker_labels=args.speaker_labels == "automatic",
        vocabulary=tuple(v.strip() for v in args.vocabulary.split(",") if v.strip()),
    )
    return settings, args


async def run(settings: Settings, args: argparse.Namespace) -> None:
    from websockets.asyncio.server import serve

    startup.enable()
    loop = asyncio.get_running_loop()
    clients: set = set()
    languages = None
    desired_language = settings.language or 'auto'
    events: asyncio.Queue[dict] = asyncio.Queue()
    controller = SessionController(running=not args.start_stopped)
    optional_ready = asyncio.Event()
    catalog_ready = asyncio.Event()
    catalog_task = None
    recovering_folder = None
    recovery_folders = set()
    latest_status: dict = {"type": "status", "state": "starting", "running": False,
                           "wanted": controller.is_running}

    speaker = None

    def load_speaker():
        from .speaker import SpeakerIdentifier

        return SpeakerIdentifier(
            bundled_model(settings.speaker_model),
            threshold=settings.speaker_threshold,
            max_speakers=settings.max_speakers,
            min_identify_s=settings.speaker_min_identify_s,
            min_new_speaker_s=settings.speaker_min_new_s,
            profile_path=speaker_profiles_path(),
        )

    def emit(event: dict) -> None:
        """Thread-safe bridge from pipeline threads into the asyncio loop."""
        if event.get("type") == "status" and event.get("state") == "listening":
            startup.mark("capture_ready")
        # Finished lines go to the recording as they happen, from whichever thread produced
        # them, so a kill loses at most the sentence being spoken.
        if event.get("type") == "final" and recorder["active"] is not None:
            try:
                recorder["active"].add_line(event)
            except Exception:
                pass
        elif event.get("type") in ("speaker_label", "speaker_merged", "speaker_deleted", "roster"):
            active = recorder["active"]
            if active is not None:
                try:
                    active.add_speaker_event(event)
                except Exception:
                    pass
        loop.call_soon_threadsafe(events.put_nowait, event)
        if event.get("type") in ("final", "correction"):
            translations.submit(event)
        elif event.get("type") == "translation":
            active = recorder["active"]
            if active is not None:
                try:
                    active.add_translation(event)
                except OSError:
                    pass

    # One recording at a time, held in a dict so the closures below and the audio tap all see
    # the same object without a nonlocal chain through several nested functions.
    recorder: dict = {"active": None}
    from .translation import TranslationQueue
    translations = TranslationQueue(emit)
    if getattr(args, "translate_to", "off") != "off":
        translations.select(args.translate_to, explicit=False)
    from .speaker_labels import LiveSpeakerLabels
    labels = LiveSpeakerLabels(None, emit, settings.speaker_labels,
                               factory=load_speaker if settings.enable_speakers and not args.no_speakers else None)
    from .capture import CaptureManager
    from .capture_target import AudioTarget
    capture = CaptureManager(AudioTarget.from_settings(settings), controller, emit, settings.model_size)

    def recordings_root() -> "Path":
        from pathlib import Path

        from . import recorder as rec_mod

        chosen = getattr(settings, "recordings_path", None)
        return Path(chosen) if chosen else rec_mod.default_root()

    def recording_frame() -> dict:
        active = recorder["active"]
        return {
            "type": "recording",
            "state": "recording" if active is not None else "idle",
            "elapsed_s": round(active.elapsed_s, 1) if active is not None else 0.0,
            # Sent so the app can hand it straight back as `resume` when the backend is
            # restarted for a new microphone or model. Without it a restart mid-recording
            # would begin a second file rather than continuing the first.
            "folder": str(active.folder) if active is not None else None,
        }

    def start_recording(path: str | None = None, resume: str | None = None) -> None:
        if recorder["active"] is not None:
            return
        from pathlib import Path

        from . import recorder as rec_mod

        if resume:
            resumed = Path(resume).resolve()
            if resumed == recovering_folder:
                emit({"type": "recording", "state": "failed",
                      "message": "This recording is being recovered. Try again shortly."})
                return
            recovery_folders.discard(resumed)
        try:
            root = Path(path) if path else recordings_root()
            recorder["active"] = rec_mod.Recorder(root, resume=resume)
            verb = "Resuming" if resume else "Recording to"
            print(f"{verb} {recorder['active'].folder}", flush=True)
            emit(recording_frame())
        except Exception as exc:
            # A destination that cannot be written is the likely failure here, and it must
            # not touch captions: report it and carry on transcribing.
            print(f"[error] could not start recording: {exc}", flush=True)
            emit({"type": "recording", "state": "failed", "message": str(exc)})

    def stop_recording() -> None:
        """Finish the recording, if there is one.

        Always emits a terminal frame, even with nothing to stop. Changing microphone
        restarts the backend, and if the app still believed it was recording while this
        process had no recorder, an early return left the pill on screen with nothing behind
        it: pressing it did nothing at all, for the rest of the session, with no way back.
        """
        active = recorder["active"]
        if active is None:
            emit({"type": "recording", "state": "idle", "elapsed_s": 0.0})
            return
        recorder["active"] = None
        emit({"type": "recording", "state": "saving"})
        try:
            from . import recorder as rec_mod

            saved = active.stop()
            if saved.duration_s < 1.0 and saved.lines == 0:
                # Pressed by accident. A folder holding a second of silence is clutter, and
                # the user did not ask for a file, they asked to start and then not to.
                rec_mod.discard(saved.folder)
                print("Recording discarded (nothing captured)", flush=True)
                emit({"type": "recording", "state": "idle", "elapsed_s": 0.0})
                return
            print(f"Saved {saved.name} ({saved.duration_s:.0f}s, {saved.lines} lines)",
                  flush=True)
            emit({
                "type": "recording",
                "state": "saved",
                "name": saved.name,
                "folder": str(saved.folder),
                "duration_s": saved.duration_s,
                "lines": saved.lines,
            })
        except Exception as exc:
            print(f"[error] could not save recording: {exc}", flush=True)
            emit({"type": "recording", "state": "failed", "message": str(exc)})

    async def handler(ws) -> None:  # noqa: ANN001
        nonlocal catalog_task
        clients.add(ws)
        await ws.send(json.dumps(latest_status))
        if languages is not None:
            await ws.send(json.dumps(languages.state()))
        await ws.send(json.dumps(translations.state()))
        if capture.snapshot() is not None:
            await ws.send(json.dumps(capture.snapshot()))
        # A client that reconnects mid-recording must not show an idle button over a running
        # recording. Sent after the status frame so it cannot be overwritten by the replay.
        if recorder["active"] is not None:
            await ws.send(json.dumps(recording_frame()))
        await ws.send(json.dumps(labels.state()))
        if labels.speaker is not None:
            await ws.send(json.dumps({"type": "roster", "speakers":
                                     labels.speaker.roster() if labels.enabled else []}))
        try:
            async for raw in ws:
                try:
                    msg = json.loads(raw)
                except (TypeError, ValueError):
                    continue
                if not isinstance(msg, dict):
                    continue
                cmd = msg.get("cmd")
                if cmd == "start":
                    capture.retry()
                    controller.start()
                elif cmd == "stop":
                    controller.pause()
                elif cmd == "toggle":
                    controller.toggle()
                    if controller.is_running:
                        capture.retry()
                elif cmd == "translate_to":
                    try:
                        translations.select(msg.get("language"))
                    except ValueError as exc:
                        await ws.send(json.dumps(translations.state(message=str(exc))))
                elif cmd == "set_language" and languages is not None:
                    code = msg.get("language")
                    try:
                        if not isinstance(code, str) or code not in languages.choices:
                            raise ValueError("This speech model does not support that language.")
                        languages.select(code)
                    except (RuntimeError, ValueError) as exc:
                        await ws.send(json.dumps(languages.state(message=str(exc))))
                elif cmd == "set_input":
                    request_id = msg.get("request_id")
                    try:
                        if not isinstance(request_id, str) or not 1 <= len(request_id) <= 80:
                            raise ValueError("Invalid input request.")
                        capture.select(AudioTarget.from_dict(msg.get("target")), request_id)
                    except ValueError as exc:
                        await ws.send(json.dumps({"type": "input", "state": "rejected",
                                                 "request_id": request_id, "message": str(exc)}))
                elif cmd == "devices_changed":
                    capture.devices_changed()
                elif cmd == "start_recording":
                    start_recording(msg.get("path"), msg.get("resume"))
                elif cmd == "stop_recording":
                    stop_recording()
                elif cmd == "download_model":
                    requested = str(msg.get("model") or settings.model_size)
                    loop.create_task(ensure_model(requested))
                elif cmd == "list_models":
                    # The first-run gate only advertises the catalogue when a model is missing.
                    # The switcher needs it whenever asked, including once one is already loaded.
                    async def send_catalog() -> None:
                        await catalog_ready.wait()
                        from . import models as model_catalog

                        emit({
                            "type": "model_catalog",
                            "current": settings.model_size,
                            "device": settings.device,
                            "gpu_payload_needed": gpu_payload_needed(),
                            "gpu_payload_mb": round(cuda_bytes() / 1e6),
                            "catalog": await startup.run(
                                "catalog", model_catalog.catalog_with_status, catalog_device()
                            ),
                        })

                    if catalog_task is None or catalog_task.done():
                        catalog_task = loop.create_task(send_catalog())
                elif cmd == "set_speaker_labels" and msg.get("mode") in ("off", "automatic"):
                    labels.set_enabled(msg["mode"] == "automatic")
                elif cmd == "rename_speaker" and labels.speaker is not None:
                    labels.edit("rename", int(msg.get("id", -1)), str(msg.get("name", "")))
                elif cmd == "set_self" and labels.speaker is not None:
                    labels.edit("self", int(msg.get("id", -1)), bool(msg.get("value", True)))
                elif cmd == "merge_speakers" and labels.speaker is not None:
                    source = int(msg.get("source", -1))
                    target = int(msg.get("target", -1))
                    labels.merge(source, target)
                elif cmd == "delete_speaker" and labels.speaker is not None:
                    target_id = int(msg.get("id", -1))
                    labels.edit("delete", target_id)
                elif cmd == "reset_speakers" and labels.speaker is not None:
                    labels.edit("reset")
        finally:
            clients.discard(ws)

    async def broadcaster() -> None:
        nonlocal latest_status
        while True:
            event = await events.get()
            kind = event.get("type")
            if kind == "status":
                latest_status = event
            elif kind == "final" and event.get("text"):
                clarity = event.get("clarity")
                meta = f"{event['latency_ms']:>6.0f} ms"
                if clarity is not None:
                    meta += f", clarity {clarity:>3}%"
                if args.echo_transcript:
                    who = event.get("speaker")
                    prefix = f"{who}: " if who else ""
                    print(f"  [{meta}] {prefix}{event['text']}", flush=True)
                else:
                    # Neither the words nor the speaker's name go on stdout. The app captures
                    # this stream into %LOCALAPPDATA%\Sunno\backend.log, which has no rotation
                    # and no size cap, so anything printed here is kept forever in plaintext.
                    # That is the opposite of what this app promises the room it is sitting in.
                    # The numeric id and length still prove captions are flowing and how fast,
                    # which is all the log is for.
                    sid = event.get("speaker_id")
                    # Not `or "-"`: speaker 0 is a real speaker and is falsy.
                    print(f"  [{meta}] speaker {'-' if sid is None else sid}, "
                          f"{len(event['text'])} chars", flush=True)
            elif kind == "error":
                print(f"  [error] {event.get('message')}", flush=True)
            if not clients:
                continue
            message = json.dumps(event)
            for ws in list(clients):
                try:
                    await ws.send(message)
                except Exception:
                    clients.discard(ws)

    _serve_ui(settings.host, settings.http_port, settings.ws_port)
    ui_host = _local_ip() if settings.host == "0.0.0.0" else settings.host
    print(f"  UI:        http://{ui_host}:{settings.http_port}")
    print(f"  WebSocket: ws://{ui_host}:{settings.ws_port}")

    # Probe the selected Whisper runtime, including forced CPU and native ARM64.
    # Streaming engines do not need to import an unused Whisper runtime here.
    from . import hardware as _hw

    from .models import is_stream_model
    from .experimental_models import MODEL_IDS
    if not is_stream_model(settings.model_size) and settings.model_size not in MODEL_IDS:
        _hw.engine_importable()

    # Recorded plainly rather than as [error], because emulation is not by itself a failure:
    # Prism emulates AVX2 on recent Windows, so the x64 engine may load and run, just slowly.
    # If it does not load, engine_importable() reports the real failure with the same machine name.
    if _hw.is_emulated():
        print("  Note:      x64 engine running under ARM64 emulation; expect it to be slow")
        # IsWow64Process2's process half is contested on ARM64 and no longer carries control
        # flow (see hardware.py). Printing it here is how the first real Snapdragon launch
        # settles what it actually returns, without anyone having to run a separate tool.
        print(f"  Arch:      process {_hw.process_machine()} on host {_hw.native_machine()}"
              f"; wow64 probe {_hw.wow64_machines()}")
        # Only the cheap set, and only here: these four are imported on any real launch
        # anyway, so probing them costs ~20 ms, and this is the one platform where knowing
        # which of them loaded is worth printing unprompted.
        from .native import format_report, probe

        for _line in format_report(probe(include_heavy=False)):
            print(_line)

    model_ready = asyncio.Event()
    chosen_model = settings.model_size
    downloading = False

    def gpu_payload_needed() -> bool:
        """Whether this machine wants the CUDA libraries and does not have them.

        Both halves matter. An AMD or Intel machine must never be asked to fetch 455 MB it
        can never load, and a machine that already has them must never fetch them twice.
        """
        from . import hardware

        return hardware.gpu_capable() and not hardware.payload_ready()

    def payload_needed_for(model_id: str) -> bool:
        """Whether choosing this model should pull the CUDA libraries down.

        The streaming models pin themselves to CPU providers, so they never need it however
        good the graphics card is.
        """
        from . import models as model_catalog

        if not model_catalog.uses_cuda(model_id):
            return False
        return gpu_payload_needed()

    def cuda_bytes() -> int:
        try:
            from . import cuda_download

            return cuda_download.compressed_total()
        except Exception:
            return 0

    def catalog_device() -> str:
        """Which device the picker should quote timings for.

        Not settings.device. On a machine with an NVIDIA GPU but no libraries yet, the
        engine really is on the processor, but choosing a model installs the libraries, so
        the speed the user is deciding against is the GPU one. Quoting processor timings
        here would push a first-run RTX owner towards Whisper base and mark large-v3 as
        several seconds behind, on a machine that will run it in half a second.

        The number is wrong for one case: someone whose library download fails or is
        cancelled stays on the processor while this still promises GPU speed. Accepted
        deliberately. The alternative mis-sells every fresh install to protect a few.
        """
        from . import hardware

        return "cuda" if hardware.gpu_capable() else settings.device

    async def ensure_model(model_id: str) -> None:
        """Install whatever `model_id` needs, then release the loader.

        Two things can be missing: the model itself, and the CUDA libraries the Whisper
        engine needs on a machine that has an NVIDIA GPU. They are reported as one download
        against one total, because from the user's side it is a single act — they picked a
        model and it is being set up. Two bars, or a bar that finishes and then starts again,
        describes our packaging rather than their intent.

        Model first, then the payload. Either leg can be interrupted by the user closing the
        app, and the order decides what they are left with: model-first leaves a working
        install running on the processor, payload-first leaves 455 MB of libraries and no way
        to caption anything.

        A payload failure is deliberately not fatal and does not even mark the operation
        failed. The model is there, captions work, they are just slower. Saying "couldn't
        download that model" over a model that downloaded perfectly would be a lie, and the
        next model switch retries the payload anyway.
        """
        nonlocal chosen_model, downloading
        if downloading:
            return
        downloading = True
        chosen_model = model_id
        try:
            from . import models as model_catalog

            need_payload = payload_needed_for(model_id)
            model_missing = not model_catalog.is_available(model_id).available
            payload_bytes = cuda_bytes() if need_payload else 0
            model_bytes = 0

            if model_missing or need_payload:
                emit({"type": "download_started", "model": model_id})

            last = [0.0]

            def report(done: int, total: int, force: bool = False) -> None:
                # Throttle: the hub reports in small chunks and the UI only needs ~10 Hz.
                now = time.monotonic()
                if not force and done < total and now - last[0] < 0.1:
                    return
                last[0] = now
                emit({
                    "type": "download_progress",
                    "model": model_id,
                    "downloaded": done,
                    "total": total,
                    "percent": round(100 * done / total, 1) if total else 0.0,
                })

            if model_missing:
                print(f"Downloading {model_id} ...", flush=True)

                def on_model(done: int, total: int) -> None:
                    nonlocal model_bytes
                    model_bytes = total
                    report(done, total + payload_bytes)

                await asyncio.to_thread(model_catalog.download, model_id, on_model)
                print(f"Downloaded {model_id}", flush=True)

            if need_payload:
                # Announced to the log, not to the screen. The user asked for a model; the
                # libraries it happens to need are our business, and a second named download
                # appearing halfway through would only raise a question they cannot act on.
                print("Downloading CUDA support libraries ...", flush=True)
                base = model_bytes
                try:
                    from . import cuda_download

                    def on_payload(done: int, total: int) -> None:
                        report(base + done, base + total)

                    await asyncio.to_thread(cuda_download.download_payload, on_payload)
                    print("CUDA support libraries installed", flush=True)
                except Exception as exc:
                    print(f"[error] CUDA library download failed: {exc}", flush=True)

            emit({"type": "download_complete", "model": model_id})
            model_ready.set()
        except Exception as exc:
            emit({"type": "download_failed", "model": model_id, "message": str(exc)})
            print(f"[error] model download failed: {exc}", flush=True)
        finally:
            downloading = False

    from . import recorder as rec_mod
    try:
        recovery_folders.update(rec_mod.recovery_candidates(recordings_root(), skip=args.resume_recording))
    except OSError:
        pass

    async with serve(handler, settings.host, settings.ws_port):
        asyncio.create_task(broadcaster())

        startup.mark("control_ready")

        async def recover_recordings():
            nonlocal recovering_folder
            await optional_ready.wait()
            while recovery_folders:
                recovering_folder = recovery_folders.pop()
                try:
                    await startup.run("recording_recovery", rec_mod.recover, recordings_root(),
                                      candidates=(recovering_folder,))
                except Exception as exc:
                    print(f"[error] could not recover past recordings: {exc}", flush=True)
                finally:
                    recovering_folder = None

        recovery_task = asyncio.create_task(recover_recordings())

        # Pick the recording back up before any client connects, so the first frame a
        # reconnecting app receives already says "still recording" rather than "idle".
        if args.resume_recording:
            start_recording(None, args.resume_recording)

        # Decide up front whether we can load, or must ask the user to pick and download.
        from . import models as model_catalog

        if (await startup.run("cache_lookup", model_catalog.is_available, settings.model_size)).available:
            model_ready.set()
            # The model is on disk, so nothing above will ever ask the user to choose, which
            # means ensure_model never runs and the CUDA libraries would never be fetched.
            # That is the state every existing GPU user lands in after updating to the build
            # that stopped shipping them: cached model, vanished payload, and a permanent
            # drop from 455 ms to about 4.1 s on large-v3 — which this app's own `responsive`
            # threshold classifies as too slow to follow a conversation. Not a first-launch
            # blip; without this it never repairs itself.
            #
            # Repaired in the background, on purpose. Blocking here would hold captions
            # hostage to a 455 MB transfer on a machine that was captioning fine a minute
            # ago, and for a deaf user no captions is worse than slow ones. So the engine
            # starts on the processor immediately and the libraries land behind it.
            #
            # Silent, as the product intends: no prompt, no progress, nothing to dismiss.
            # It applies at the next launch, because the engine is already built against the
            # device resolved above and swapping it mid-conversation is a worse failure than
            # waiting for a restart.
            if payload_needed_for(settings.model_size):
                async def repair_payload() -> None:
                    from . import cuda_download

                    try:
                        print("GPU libraries are missing; fetching them in the background. "
                              "Captions run on the processor until the next restart.",
                              flush=True)
                        await asyncio.to_thread(cuda_download.download_payload, None)
                        print("GPU libraries installed; they take effect next launch.",
                              flush=True)
                    except Exception as exc:
                        # Never fatal, never surfaced. Captions are already running.
                        print(f"[error] background GPU library fetch failed: {exc}",
                              flush=True)

                asyncio.create_task(repair_payload())
        else:
            catalog_ready.set()
            optional_ready.set()
            catalog = await startup.run(
                "catalog", model_catalog.catalog_with_status, catalog_device()
            )
            latest_status = {
                "type": "model_required",
                "requested": settings.model_size,
                "device": settings.device,
                "gpu_payload_needed": gpu_payload_needed(),
                "gpu_payload_mb": round(cuda_bytes() / 1e6),
                "catalog": catalog,
            }
            emit(dict(latest_status))
            print(f"Model '{settings.model_size}' not downloaded yet; waiting for a choice.")

        await model_ready.wait()
        settings.model_size = chosen_model
        from .spoken_language import SpokenLanguage
        locales = None
        languages = SpokenLanguage(chosen_model, desired_language, emit, locales)
        selection = languages.choice().code
        settings.language = "en" if selection == "auto" else selection
        emit(languages.state())
        model_uses_cuda = model_catalog.uses_cuda(settings.model_size)
        if not model_uses_cuda:
            settings.device = "cpu"

        # Re-resolve the device now the download has finished.
        #
        # settings.device was fixed in parse_args, before anything was downloaded. On a PC
        # with an NVIDIA card and no libraries yet, that read "cpu" — correctly at the time.
        # If the user has just picked a model and we have since installed the libraries, that
        # answer is stale, and leaving it stale is the worst outcome this change can produce:
        # the machine downloads the payload and then spends the entire session on the
        # processor anyway. The picker quoted GPU speed to get them here, so a first run that
        # ends on CPU is both slow and a broken promise.
        #
        # Only ever an upgrade. args.compute_type is honoured if the user set it explicitly,
        # and a forced --compute-device cpu still resolves to cpu, so this cannot override
        # either. The create_engine/warmup guard below catches it if the upgrade is wrong.
        if model_uses_cuda and settings.device != "cuda":
            from . import hardware

            upgraded = hardware.resolve_device(args.compute_device)
            if upgraded != settings.device:
                settings.device = upgraded
                settings.compute_type = args.compute_type or hardware.compute_type_for(upgraded)
                print(f"GPU libraries are now installed; using {upgraded}", flush=True)

        # A broken CUDA payload should not be fatal: the CPU path works, just slower, and a
        # captioning app that runs behind is far better than one that refuses to start.
        # resolve_device() has already checked the payload is complete, so reaching here with
        # a fault means it broke between that check and now.
        if model_uses_cuda and settings.device == "cuda":
            from . import hardware
            from .cuda_setup import register_cuda_dlls

            try:
                register_cuda_dlls(required=True)
            except RuntimeError as exc:
                settings.device = "cpu"
                settings.compute_type = hardware.compute_type_for("cpu")
                print(f"[error] GPU unavailable ({exc}); falling back to CPU", flush=True)

        # Not every model is a Whisper checkpoint any more, and this line ends up in the
        # backend log a user attaches to a bug report, where "Loading Whisper stream-en"
        # would send whoever reads it looking for a Whisper model that does not exist.
        from .models import uses_cuda

        if not uses_cuda(settings.model_size):
            settings.device = "cpu"
            from .asr_native import NATIVE_MODELS
            execution = "through the system speech engine" if settings.model_size in NATIVE_MODELS else "on cpu"
            print(f"\nLoading {settings.model_size} {execution} ...")
        else:
            print(f"\nLoading Whisper {settings.model_size} ({settings.compute_type}) on "
                  f"{settings.device} ...")
        emit({"type": "status", "state": "loading", "model": settings.model_size})

        from .engine import create_engine

        # warmup is inside the guard, not just create_engine, and that distinction is the
        # whole point. CTranslate2 resolves cuBLAS lazily: constructing a CUDA engine with
        # no libraries present succeeds, and the failure only appears when something is
        # actually decoded. warmup is that first decode. Guarding only the constructor would
        # have caught nothing and left the backend dying here, outside every handler, on a
        # machine whose payload was incomplete.
        try:
            engine = await startup.run("model_load", create_engine, settings)
            warmup_ms = await startup.run("model_warmup", engine.warmup)
        except Exception as exc:
            if settings.device == "cpu":
                raise
            from . import hardware

            print(f"[error] GPU engine failed to start ({exc}); falling back to CPU",
                  flush=True)
            settings.device = "cpu"
            settings.compute_type = hardware.compute_type_for("cpu")
            emit({"type": "status", "state": "loading", "model": settings.model_size})
            engine = await startup.run("model_load", create_engine, settings)
            warmup_ms = await startup.run("model_warmup", engine.warmup)
        print(f"Model ready (warmup {warmup_ms:.0f} ms)")

        pipeline = await startup.run("pipeline_ready", CaptionPipeline,
            settings, engine, emit, languages=languages,
            should_run=lambda: controller.is_running,
            speaker=speaker,
            speaker_labels=labels,
            # Every frame, including silence, and only while a recording is running. The
            # lookup is per frame, which is what lets record and stop take effect without
            # rebuilding the pipeline.
            on_audio=lambda frame: (
                recorder["active"].add_audio(frame) if recorder["active"] is not None else None
            ),
        )

        def pump() -> None:
            """Recognition survives switches, stalled drivers, and missing endpoints."""
            try:
                capture.model = settings.model_size
                if not args.wav:
                    capture.run(pipeline)
                else:
                    from .audio import WavFileStream
                    while not controller.is_shutdown:
                        if not controller.is_running:
                            controller.wait_for_start(timeout=0.25)
                            continue
                        with WavFileStream(args.wav, realtime=not args.fast) as stream:
                            emit({"type": "status", "state": "listening", "running": True,
                                  "model": settings.model_size, "device": stream.device_name})
                            pipeline.run(stream.frames(lambda: controller.is_running))
                        if controller.is_running:
                            pipeline.drain()
                            break
            finally:
                # Let go of the files without finalising. This process is ending, but the
                # recording may not be: changing model restarts the backend, and the next
                # process reopens the same folder and carries on. Input switches stay here. A recording
                # ends when the user stops it or closes Sunno, and closing Sunno finalises it
                # on the next launch through recover().
                active = recorder["active"]
                if active is not None:
                    try:
                        active.detach()
                        print(f"Released {active.folder} for the next process", flush=True)
                    except Exception:
                        pass
                translations.close()
                pipeline.close()
                labels.close()

        labels.start()
        optional_ready.set()
        catalog_ready.set()
        print("Press Ctrl+C to stop.\n")
        worker = asyncio.to_thread(pump)
        try:
            await worker
        except asyncio.CancelledError:
            controller.shutdown()
            pipeline.stop()
            raise
        finally:
            if catalog_task is not None:
                catalog_task.cancel()
            recovery_task.cancel()


def main() -> None:
    with startup.measure("hardware"):
        settings, args = parse_args()
    if args.list_devices:
        from .audio import print_input_devices

        print_input_devices()
        return
    try:
        asyncio.run(run(settings, args))
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
