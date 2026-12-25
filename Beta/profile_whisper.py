"""Measure warm Whisper stage costs separately from paced playback, without saving text."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from .bench import FRAME, cases, silence
from .pipeline import CaptionPipeline
from .engines import METHODS, load_engine


def profile(key, interviews=None):
    method = METHODS[key]
    if method["engine"] not in ("large", "turbo", "distil") or method.get("rolling"):
        raise ValueError("Choose a full-phrase Whisper method.")
    engine = load_engine(method, lambda _: None)
    pipeline = CaptionPipeline(engine.settings, engine, lambda _: None)
    jobs = []
    first, final = [], []
    pipeline._worker.submit_partial = first.append
    pipeline._worker.submit_final = final.append
    try:
        for clip in cases("full", interviews=interviews):
            if clip["group"] == "Quiet":
                continue
            first.clear()
            final.clear()
            pcm = np.concatenate([silence(.32), clip["pcm"], silence(.96)])
            pcm = np.pad(pcm, (0, -len(pcm) % FRAME))
            pipeline.run(pcm.reshape(-1, FRAME))
            if first:
                jobs.append(("partial", first[0].audio))
            jobs.extend(("final", j.audio) for j in final)
        model = engine.raw._model
        stage = {}

        def timed(name, original):
            def call(*args, **kwargs):
                start = perf_counter()
                result = original(*args, **kwargs)
                stage[name] += 1000 * (perf_counter() - start)
                if name == "generation_ms":
                    stage["tokens"] += len(result[0].sequences_ids[0])
                return result
            return call

        for name, attr in [("encoder_ms", "encode"), ("generation_ms", "generate_with_fallback"),
                           ("timestamps_ms", "add_word_timestamps")]:
            setattr(model, attr, timed(name, getattr(model, attr)))
        samples = []
        for mode, audio in jobs:
            stage = dict(encoder_ms=0, generation_ms=0, timestamps_ms=0, tokens=0)
            result = getattr(engine.raw, mode)(audio)
            samples.append(dict(**stage, kind=mode, frames=len(audio), overall_ms=result.latency_ms))
        summary = {}
        for mode in ("partial", "final"):
            records = [s for s in samples if s["kind"] == mode]
            summary[mode] = dict(count=len(records), **{
                name: round(median(r[name] for r in records), 2)
                for name in ("encoder_ms", "generation_ms", "timestamps_ms", "tokens", "overall_ms")})
        return dict(id=key, summary=summary, samples=samples)
    finally:
        pipeline.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["control", "turbo", "distil", "int8", "trt"])
    parser.add_argument("--interviews")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    data = profile(args.method, args.interviews)
    print(json.dumps(data["summary"]))
    if args.out:
        args.out.write_text(json.dumps(data, indent=2), encoding="utf8")
