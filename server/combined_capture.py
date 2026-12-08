"""Mix the two independently supervised default endpoints on one 16 kHz timeline."""
from __future__ import annotations

import queue

import numpy as np

from .config import FRAME_SAMPLES, SAMPLE_RATE

PERIOD = FRAME_SAMPLES / SAMPLE_RATE
MAX_BUFFERED = 16  # also the capacity of each capture reader
JITTER_FRAMES = 2


def keep_recent(audio, count):
    for _ in range(max(0, audio.qsize() - count)):
        try:
            audio.get_nowait()
        except queue.Empty:
            break


class CombinedCapture:
    def __init__(self, target, sources, probe, clock, rollback_on_failure=False):
        self.target, self.sources = target, sources
        self.probe, self.clock = probe, clock
        # A paused choice names two defaults rather than a physical endpoint.
        self.ready = target if probe else None
        self.notice = None
        self.rollback_on_failure = rollback_on_failure
        self._issues = {}
        self._due = None

    def poll_failure(self):
        if self.probe:
            return None
        missing = []
        for source in self.sources:
            source.step()
            kind = source.target.kind
            if source.active:
                self._issues.pop(kind, None)
            else:
                missing.append(kind)
                state = source.snapshot()
                if state and state.get("code"):
                    self._issues[kind] = state

        if len(missing) == 2:
            self.notice = ("device_unavailable", "Reconnecting the default microphone and system audio.")
            self._due = None
            if not all(kind in self._issues for kind in missing):
                return None
            retryable = any(state["state"] != "blocked" for state in self._issues.values())
            if retryable and not self.rollback_on_failure:
                # Each side owns its backoff. In particular, a missing output
                # must not repeatedly reopen a microphone whose access was denied.
                return None
            problem = self._issues[missing[0]]
            return {"message": problem["message"], "code": self._code(problem, missing),
                    "retryable": retryable}

        if not missing:
            self.notice = None
        elif self.ready or missing[0] in self._issues:
            kind = missing[0]
            issue = self._issues.get(kind, {})
            if kind == "microphone":
                message = "Capturing system audio only. The default microphone is unavailable."
            else:
                message = "Capturing the microphone only. System audio is unavailable."
            if issue.get("state") == "blocked" and issue.get("message"):
                message += " " + issue["message"]
            self.notice = (self._code(issue, missing), message)
        else:
            # Keep a previous selection live while both new drivers are starting.
            return None

        if self.ready is None:
            self.keep_recent(1)
            self.ready = self.target
            self.rollback_on_failure = False
        return None

    @property
    def has_source(self):
        return any(source.active is not None for source in self.sources)

    @staticmethod
    def _code(issue, missing):
        if issue.get("code") == "capture_denied":
            return "mic_denied" if issue["target"]["kind"] == "microphone" else "output_denied"
        return issue.get("code") or ("mic_unavailable" if "microphone" in missing else "output_unavailable")

    def frame(self):
        if not self.has_source:
            return None
        now = self.clock()
        if self._due is None:
            self._due = now + PERIOD
        if now < self._due:
            return None
        # Bounded catch-up after a busy decoder. Late data cannot build up seconds
        # of delay, and a faster device cannot advance the recording clock twice.
        due = max(self._due, now - (MAX_BUFFERED - 1) * PERIOD)
        backlog = int((now - due) / PERIOD)
        self._due = due + PERIOD
        self.keep_recent(backlog + JITTER_FRAMES)
        frames = [frame for source in self.sources if source.active
                  if (frame := source.active.frame()) is not None]
        if not frames:
            return np.zeros(FRAME_SAMPLES, dtype=np.float32)
        if len(frames) == 1:
            return frames[0]
        mixed = frames[0] + frames[1]
        # Preserve the level of a lone talker and leave headroom for overlap.
        peak = np.max(np.abs(mixed))
        if peak > 1:
            mixed /= peak
        return mixed

    def keep_recent(self, count):
        for source in self.sources:
            if source.active:
                source.active.keep_recent(count)

    def retry(self):
        for source in self.sources:
            source.retry()

    def devices_changed(self):
        for source in self.sources:
            source.devices_changed()

    def close(self):
        for source in self.sources:
            source.close()
