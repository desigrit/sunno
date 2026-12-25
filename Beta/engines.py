"""Shared construction for live listening and paced replay. Never substitute another model."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from server.config import Settings, SAMPLE_RATE
from server.engine import Transcript
from server.paths import data_dir

ROOT = Path(__file__).resolve().parent
METHODS = {m["id"]: m for m in json.loads((ROOT / "methods.json").read_text(encoding="utf8"))}
VERSION = (ROOT / "version.txt").read_text().strip()


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower().replace("’", "").replace("'", ""))


def join_draft(older, previous, tail):
    """Only reuse a prefix if a unique anchor in the new window agreed in two prior drafts."""
    def tokens(text):
        return [(w, i) for i, token in enumerate(text.split()) for w in words(token)]
    a, b, c = [tokens(t) for t in (older, previous, tail)]
    stable = 0
    for x, y in zip(a, b):
        if x[0] != y[0]:
            break
        stable += 1
    prev = [w for w, _ in b]
    new = [w for w, _ in c]
    # Ignore a cut word at the leading edge. Do not join at a repeated clause.
    for i in range(min(4, len(c) - 2)):
        anchor = new[i:i+3]
        matches = [k for k in range(len(b) - 2) if prev[k:k+3] == anchor]
        if len(matches) != 1 or matches[0] + 3 > stable:
            continue
        pos = matches[0]
        if not pos or len(b) - pos > len(c) + 2 or c[i][1] == (c[i-1][1] if i else -1):
            continue
        if b[pos][1] == b[pos-1][1]:
            continue
        return " ".join(previous.split()[:b[pos][1]] + tail.split()[c[i][1]:])
    return None


class Instrument:
    """One clock for actual model calls (including failed overlap attempts) and queue delays."""
    def __init__(self, raw, trace):
        self.raw, self.trace = raw, trace
        self.uid = None
        self.settings = raw.settings

    def run(self, op, audio, final):
        start = time.monotonic()
        result = (self.raw.stream(self.uid, audio, final) if op == "stream"
                  else getattr(self.raw, op)(audio))
        if self.trace:
            self.trace("inference", self.uid, phase="review" if self.reviewer else "final" if final else "draft",
                       samples=len(audio), ms=(time.monotonic() - start) * 1000,
                       stages=getattr(self.raw, "last_stages", {}))
        return result

    reviewer = True

    def final(self, audio):
        return self.run("final", audio, True)

    def close(self):
        if hasattr(self.raw, "close"):
            self.raw.close()


@dataclass
class BetaSettings(Settings):
    adaptive_timing: bool = True
    streaming_partial_ms: int = 160
    max_partial_interval_ms: int = 1500
    correction_queue_limit: int = 2
    correction_max_age_s: float = 12.0


class LiveEngine(Instrument):
    reviewer = False
    review_empty = True

    def __init__(self, raw, corrector, trace, rolling):
        super().__init__(raw, trace)
        self.corrector = Instrument(corrector, trace) if corrector else None
        self.rolling = rolling
        self.drafts = []
        if callable(getattr(raw, "stream", None)):
            self.stream = lambda uid, audio, final: self.run("stream", audio, final)
            self.reset_stream = raw.reset_stream

    def observe_job(self, job, phase):
        if phase in ("draft", "final"):
            if self.uid != job.utterance_id:
                self.drafts.clear()
            self.uid = job.utterance_id
        if phase == "review":
            self.corrector.uid = job.utterance_id
        if self.trace:
            self.trace("job_" + phase if phase in ("draft", "final", "review") else phase,
                       job.utterance_id, age_ms=(time.monotonic() - job.queued_at) * 1000)

    def partial(self, audio):
        if not self.rolling:
            return self.run("partial", audio, False)
        result = None
        if len(audio) > SAMPLE_RATE * 6 and len(self.drafts) == 2:
            tail = self.run("partial", audio[-SAMPLE_RATE * 5:], False)
            joined = join_draft(*self.drafts, tail.text)
            if joined:
                result = replace(tail, text=joined, duration_s=len(audio) / SAMPLE_RATE)
            if self.trace:
                self.trace("reuse" if joined else "fallback", self.uid)
        if result is None:
            result = self.run("partial", audio, False)
        self.drafts = [*self.drafts[-1:], result.text]
        return result

    def shutdown(self):
        self.close()
        if self.corrector:
            self.corrector.close()



def load_engine(method, notify, trace=None):
    from .assets import ensure
    from .runtime import prepare
    prepare(method, notify)

    def load(key):
        notify(f"Checking {key}")
        root = ensure(key, notify)
        cfg = BetaSettings(enable_speakers=False, speaker_labels=False, language="en", device="cuda",
                           model_size=key, compute_type=method.get("precision", "float16"))
        if key == "zip":
            from .zipformer import Zipformer
            return Zipformer(replace(cfg, model_size="stream-en", device="cpu"), root)
        if key in ("nemotron", "eou", "tdt"):
            from .transducers import Transducer, TDT
            return (TDT if key == "tdt" else Transducer)(cfg, root)
        from server.asr import CTranslate2Engine
        raw = CTranslate2Engine(replace(cfg, model_size=str(root)))
        raw.settings.model_size = key
        impl = raw._model.model
        if impl.device != "cuda" or impl.compute_type != cfg.compute_type:
            raise RuntimeError(f"Expected CUDA {cfg.compute_type}. Got {impl.device} {impl.compute_type}.")
        raw.compute_detail = dict(engine="CTranslate2", device=impl.device, precision=impl.compute_type)
        if method.get("trt"):
            from .tensorrt_encoder import install
            install(raw, ensure("trt-turbo", notify), notify)
        return raw

    raw = load(method["engine"])
    review = None
    try:
        if method.get("review"):
            review = load(method["review"])
        notify("Warming up")
        raw.warmup()
        if review:
            review.warmup()
        return LiveEngine(raw, review, trace, method.get("rolling", False))
    except BaseException:
        for model in (raw, review):
            if hasattr(model, "close"):
                model.close()
        raise
