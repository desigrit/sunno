"""Real-time, in-memory English replay. No capture or audio playback devices involved."""
from __future__ import annotations

import json
import time
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from server.config import FRAME_SAMPLES as FRAME, SAMPLE_RATE as RATE
from .pipeline import CaptionPipeline
from .engines import ROOT, words, load_engine

CORPUS = ROOT / "Corpus"


def read_audio(path, ends=None):
    import av
    with av.open(str(path)) as container:
        converter = av.AudioResampler(format="flt", layout="mono", rate=RATE)
        chunks = [y.to_ndarray().flatten() for x in container.decode(audio=0) for y in converter.resample(x)]
        chunks.extend(y.to_ndarray().flatten() for y in converter.resample(None))
    pcm = np.concatenate(chunks)
    # Deterministic energy-based speech boundaries. The same boundaries apply to every engine.
    frames = pcm[:len(pcm)//320*320].reshape(-1, 320)
    power = np.sqrt(np.mean(frames**2, axis=1))
    active = np.flatnonzero(power >= max(0.001, np.percentile(power, 95) * 0.08))
    if not len(active):
        raise ValueError(f"Empty speech sample: {path.name}")
    if ends is not None:
        ends[:] = [ms - int(active[0])*20 for ms in ends]
    return pcm[active[0]*320:(active[-1]+1)*320]


def cases(suite, custom=None, interviews=None):
    if interviews:
        from .interviews import read_set
        yield from read_set(interviews, suite)[0]
        yield from quiet()
        return
    catalog = json.loads((CORPUS / "clips.json").read_text(encoding="utf8"))
    conversations = [s for s in catalog if s["source"].startswith("EDACC")]
    books = [s for s in catalog if s["source"] == "LibriSpeech"]
    books.sort(key=lambda s: len(words(s["text"])))
    aligned = json.loads((CORPUS / "ends.json").read_text())
    short = [s for s in books if 9 <= len(words(s["text"])) <= 16 and (CORPUS / s["file"]).stem in aligned]


    def example(s, group):
        ends = list(aligned.get(Path(s["file"]).stem, []))
        return dict(name=Path(s["file"]).stem, group=group, accent=s["accent"], reference=s["text"],
                    pcm=read_audio(CORPUS / s["file"], ends), ends=ends)

    if suite == "smoke":
        yield example(conversations[-1], "Conversation")
    else:
        for s in conversations[:4] if suite == "quick" else conversations:
            yield example(s, "Conversation")
        for s in (books if suite == "endurance" else short[:2] if suite == "quick" else books[::12]):
            yield example(s, "Reading")
        if suite != "quick":
            for name, gap in (("Back to back", 0.7), ("Continuous", 0.06)):
                parts = [example(s, "Reading") for s in short[3:11]]
                sound = [np.concatenate([part["pcm"], silence(gap)]) for part in parts]
                ends = []
                for idx, part in enumerate(parts):
                    ends.extend([t+sum(len(x) for x in sound[:idx])*1000/RATE for t in part["ends"]])
                yield dict(name=name, group="Stress", accent="Read English", ends=ends if all(p["ends"] for p in parts) else [],
                           reference=" ".join(p["reference"] for p in parts), pcm=np.concatenate(sound))
            noisy = example(conversations[-1], "Stress")
            rms = np.sqrt(np.mean(noisy["pcm"]**2))
            noisy["pcm"] += np.random.default_rng(42).normal(0, rms * 10**(-12/20), len(noisy["pcm"]))
            yield dict(noisy, name="Conversation with noise")
        if custom:
            for path in sorted(Path(custom).glob("*.wav")):
                ref = path.with_suffix(".txt").read_text(encoding="utf8").strip()
                if not words(ref):
                    raise ValueError(f"No reference words for {path.name}")
                yield dict(name=path.stem, group="Personal", accent="Personal",
                           reference=ref, pcm=read_audio(path))
    yield from quiet()


def quiet():
    yield dict(name="Silence", group="Quiet", accent="", reference="", pcm=silence(2))
    yield dict(name="Background noise", group="Quiet", accent="", reference="",
               pcm=np.random.default_rng(17).normal(0, .008, 3*RATE).astype(np.float32))


def silence(seconds):
    return np.zeros(round(RATE * seconds), dtype=np.float32)


def distance(a, b):
    previous = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(previous[j]+1, row[j-1]+1, previous[j-1]+(x != y)))
        previous = row
    return previous[-1]


def summarize(clip, events, late):
    ref = words(clip["reference"])
    duration = len(clip["pcm"]) / RATE
    visible, initial = {}, {}
    first, correct, times = None, None, []
    revised = 0
    stable = {}
    commits, review_times, errors = [], [], []
    for event in events:
        kind, uid, ms = event["type"], event.get("id"), event["ms_at"]
        if kind == "error":
            errors.append(event["message"])
        if kind in ("review_done", "correction"):
            review_times.append(ms)
        if kind in ("review_expired", "review_overflow", "review_empty"):
            errors.append(kind)
        if kind not in ("partial", "final", "correction", "discard"):
            continue
        text = event.get("text", "")
        old, new = words(visible.get(uid, "")), words(text)
        if old != new:
            revised += len(old) - sum(m.size for m in SequenceMatcher(None, old, new, autojunk=False).get_matching_blocks())
            if new:
                times.append(ms)
        visible[uid] = text
        if clip.get("ends"):
            # Keep the first occurrence in the *last uninterrupted* run of each
            # matched reference position. Removed words lose their clock.
            shown = words(" ".join(visible[k] for k in sorted(visible)))
            matches = SequenceMatcher(None, ref, shown, autojunk=False).get_matching_blocks()
            stable = {i: stable.get(i, ms) for m in matches for i in range(m.a, m.a+m.size)}
        if kind == "final":
            initial[uid] = text
            commits.append(ms)
        if new and first is None:
            first = ms
        if new and correct is None and set(new[:4]).intersection(ref[:4]):
            correct = ms
    def combine(items):
        return " ".join(items[k] for k in sorted(items) if items[k]).strip()
    # A partial left on the screen after a failed final must not count as a successful final.
    output = combine({k: visible[k] for k in initial})
    accepted = words(output)
    if ref and not accepted:
        errors.append("Missing final")
    if not ref and first is not None:
        errors.append("Text in quiet audio")
    duration_ms = duration * 1000
    settled = max(commits + review_times, default=None)
    before = combine(initial)
    calls = [e for e in events if e["type"] == "inference"]
    return dict(name=clip["name"], group=clip["group"], accent=clip["accent"], reference=clip["reference"],
                duration_s=round(duration, 3), initial=before, final=output, words=len(ref),
                errors=distance(ref, accepted), initial_errors=distance(ref, words(before)),
                word_lags_ms=[round(max(0, ms-clip["ends"][i]), 2) for i, ms in stable.items()],
                first_ms=first, matching_ms=correct,
                final_ms=max(0, max(commits)-duration_ms) if commits else None,
                settled_ms=max(0, settled-duration_ms) if settled is not None else None,
                gap_ms=max([b-a for a, b in zip(times, times[1:])] + [0]),
                retracted=revised, pacing_ms=round(late, 2), issues=errors,
                processed_s=sum(e["samples"] for e in calls)/RATE,
                work_ms=sum(e["ms"] for e in calls), events=events)


def evaluate(method, suite, progress, custom=None, interviews=None):
    # Decode the corpus up front. Reads, resampling, and warm-up stay out of caption timings.
    clips = list(cases(suite, custom, interviews))
    events = []
    origin = time.monotonic()

    def observe(kind, uid, **values):
        events.append(dict(type=kind, id=uid, ms_at=round(1000*(time.monotonic()-origin), 2), **values))

    def emit(event):
        if event["type"] in ("partial", "final", "correction", "error", "speech_start", "discard"):
            observe(event["type"], event.get("id"), **{k: event[k] for k in ("text","message") if k in event})

    start = time.monotonic()
    engine = load_engine(method, progress, observe)
    # Widen only the CI smoke deadline.
    # All user benchmarks and live captions retain the actual review deadline.
    drain_seconds = 300 if suite == "smoke" else 90
    if suite == "smoke":
        from dataclasses import replace
        engine.settings = replace(engine.settings, correction_max_age_s=drain_seconds)
    setup = time.monotonic() - start
    results = []
    pipeline = None
    try:
        pipeline = CaptionPipeline(engine.settings, engine, emit)
        from .measure import Meter
        meter = Meter()
        for index, clip in enumerate(clips, 1):
            progress(f"{index}/{len(clips)} · {clip['name']}")
            events = []
            pcm = np.concatenate([silence(.32), clip["pcm"], silence(.96)])
            pcm = np.pad(pcm, (0, -len(pcm) % FRAME))
            late = 0

            def source():
                nonlocal late
                for offset in range(0, len(pcm), FRAME):
                    deadline = origin + (offset + FRAME) / RATE - .32
                    time.sleep(max(0, deadline-time.monotonic()))
                    late = max(late, (time.monotonic()-deadline)*1000)
                    yield pcm[offset:offset+FRAME]

            origin = time.monotonic() + .32
            pipeline.run(source())
            if not pipeline.drain(timeout=drain_seconds):
                raise RuntimeError(f"More than {drain_seconds} seconds of unfinished work after " + clip["name"])
            results.append(summarize(clip, events, late))
        return dict(status="ok", **meter.finish(), setup_s=round(setup, 2), clips=results,
                    compute=getattr(engine.raw, "compute_detail", {}),
                    reviewer=getattr(engine.corrector.raw, "compute_detail", {}) if engine.corrector else {})
    finally:
        if pipeline and pipeline._worker_started:
            pipeline.close()
        else:
            engine.shutdown()
