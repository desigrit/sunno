"""CPU Zipformer baseline, using the Mac trial parameters."""
from __future__ import annotations

import time

import numpy as np

from server.config import SAMPLE_RATE, Settings
from server.engine import Transcript


class Zipformer:
    """A streaming transducer, used one utterance at a time."""

    def __init__(self, settings: Settings, root) -> None:
        import sherpa_onnx



        self.settings = settings
        self._sherpa = sherpa_onnx
        self._cased = False
        self.compute_detail = dict(engine="sherpa-onnx", device="CPU")

        paths = {p.name.split("-")[0]: p for p in root.glob("*.onnx")}
        paths["tokens"] = root/"tokens.txt"
        self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(paths["tokens"]),
            encoder=str(paths["encoder"]),
            decoder=str(paths["decoder"]),
            joiner=str(paths["joiner"]),
            num_threads=_threads(),
            provider="cpu",
            decoding_method="greedy_search",
        )
        self.reset_stream()

    def reset_stream(self) -> None:
        self._stream = None
        self._stream_id = None
        self._samples = 0

    def stream(self, utterance_id: int, audio: np.ndarray, is_final: bool) -> Transcript:
        """Accept only new, immutably conditioned samples for this utterance."""
        started = time.perf_counter()
        if self._stream is None or self._stream_id != utterance_id:
            self._stream = self._recognizer.create_stream()
            self._stream_id = utterance_id
            self._samples = 0
        self._stream.accept_waveform(SAMPLE_RATE, audio)
        self._samples += len(audio)
        if is_final:
            # Flush the transducer's right context without counting padding as speech.
            self._stream.accept_waveform(SAMPLE_RATE, np.zeros(int(.3 * SAMPLE_RATE), np.float32))
            self._stream.input_finished()
        while self._recognizer.is_ready(self._stream):
            self._recognizer.decode_stream(self._stream)
        text = self._readable(self._recognizer.get_result(self._stream).strip())
        result = Transcript(text, self._samples / SAMPLE_RATE,
                            (time.perf_counter() - started) * 1000, is_final)
        if is_final:
            self.reset_stream()
        return result

    # --- context -------------------------------------------------------
    # A transducer takes no prompt, so previous text cannot bias it and a custom vocabulary
    # has nowhere to go. Both are no-ops here, and both are called by this engine's own
    # decode paths in the other implementations rather than by the pipeline, so they exist
    # to keep the three engines interchangeable.
    def add_context(self, text: str) -> None:
        return None

    def clear_context(self) -> None:
        return None

    # --- decoding ------------------------------------------------------
    def _run(self, audio: np.ndarray, is_final: bool) -> Transcript:
        started = time.perf_counter()

        stream = self._recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, audio)
        stream.input_finished()
        while self._recognizer.is_ready(stream):
            self._recognizer.decode_stream(stream)
        text = self._recognizer.get_result(stream).strip()

        return Transcript(
            text=self._readable(text),
            duration_s=len(audio) / SAMPLE_RATE,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            is_final=is_final,
            # See the module docstring. Reported as absent rather than invented.
            clarity=None,
            words=[],
        )

    def _readable(self, text: str) -> str:
        """Lower-case, for the models that emit unbroken upper case.

        A whole conversation in capitals is legible but tiring, and this app exists to be
        read for the length of a conversation. Models that write their own capitals and
        punctuation are left alone: lower-casing Kroko would discard the thing that makes
        it worth choosing.

        Restoring sentence case on a model that has none needs a second model, and the one
        that fits has no clear licence and no clean download path, so it is left out. See
        the note in models.py. Doing it here without a model is not an option worth taking:
        capitalising after every full stop requires knowing where the full stops are, which
        is the thing that is missing.

        Applied identically to provisional and final text, on purpose, in both directions.
        Anything that depends on later words rewrites text already on screen: an earlier
        version ran a punctuation model over each growing partial and the opening words
        changed on 13 of 31 refreshes, cycling between "lazy dog. We", "lazy dog. we" and
        "lazy dog we". Neither lower-casing nor passing text through unchanged can do that,
        because neither looks beyond the character in front of it.

        Streaming state reduces repeated computation, not uncertainty: the recognizer can
        still revise its provisional output as more context arrives.
        """
        return text if self._cased else text.lower()

    def partial(self, audio: np.ndarray) -> Transcript:
        return self._run(audio, is_final=False)

    def final(self, audio: np.ndarray) -> Transcript:
        return self._run(audio, is_final=True)

    def warmup(self) -> float:
        """One real decode, so the first thing anyone says does not pay the load cost."""
        started = time.perf_counter()
        self._run(np.zeros(SAMPLE_RATE, dtype=np.float32), is_final=True)
        return (time.perf_counter() - started) * 1000.0


def _threads() -> int:
    """Threads for the recogniser.

    Capped low on purpose, and the cap is not a guess. These models are measurably worse
    with more threads, because the work per chunk is too small to spread and the
    coordination costs more than it returns. So this is not "four is enough", it is "four is
    better", on top of not taking cores the rest of the machine is using.

    hardware.py depends on this cap: it files one figure for these models in both the four
    and sixteen thread tables, on the grounds that the sixteen thread column is unreachable.
    Raising this number without remeasuring those rows makes the picker quote a latency the
    app does not deliver, so tests/test_stream_engine.py asserts the two stay in step.
    """
    import os

    return max(1, min(4, os.cpu_count() or 4))
