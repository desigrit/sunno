"""Deterministic tests. No audio hardware or GPU needed."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile

import numpy as np

from .bench import cases
from .engines import METHODS, join_draft
from .measure import summarize as telemetry
from .report import coverage, write
from .transducers import Transducer
from .interviews import read_set
from .assets import CATALOG
from .dependencies import unpack
from server.capture_target import AudioTarget


class Tests(unittest.TestCase):
    def test_catalog(self):
        self.assertEqual(len(METHODS), 17)
        for key, method in METHODS.items():
            self.assertIn(method["engine"], CATALOG)
            if method.get("review"):
                self.assertIn(method["review"], CATALOG)
        for spec in CATALOG.values():
            self.assertEqual(len(spec["revision"]), 40)
            for size, digest in spec["files"].values():
                self.assertGreater(size, 0)
                self.assertEqual(len(digest), 64)

    def test_blank_gpu_is_an_error(self):
        from types import SimpleNamespace
        engine = Transducer.__new__(Transducer)
        engine.tdt = False
        engine.stream = lambda *_: SimpleNamespace(text="")
        engine.reset_stream = lambda: None
        with self.assertRaisesRegex(RuntimeError, "GPU speech check"):
            engine.warmup()

    def test_sources(self):
        for source in ("loopback", "microphone", "combined"):
            self.assertTrue(AudioTarget.from_dict(dict(kind=source, follow_default=True)).follow_default)

    def test_replay(self):
        for suite, size in [("quick", 8), ("full", 29), ("endurance", 121)]:
            self.assertEqual(sum(1 for _ in cases(suite)), size)

    def test_partial_correction(self):
        clip = dict(reference="hi hi there", duration_s=1,
                    events=[dict(type="partial", id=1, text="hi there", ms_at=500),
                            dict(type="final", id=1, text="hi hi there", ms_at=1100),
                            dict(type="discard", id=1, ms_at=1800)])
        self.assertAlmostEqual(coverage([clip], 0), 200/3)
        self.assertEqual(coverage([clip], 100), 100)
        self.assertEqual(coverage([clip], 1000), 0)

    def test_energy(self):
        values = telemetry([(0, 100, 30, 2048, 30), (1, 200, 20, 2000, 31), (3, 200, 20, 1024, 30)])
        self.assertAlmostEqual(values["mean_watts"], 183.33)
        self.assertAlmostEqual(values["watt_hours"], .1528)

    def test_rolling(self):
        self.assertIsNone(join_draft("one two three", "a b c", "one two three"))
        self.assertEqual(join_draft("the best way to do this", "the best way to do this",
                                   "way to do it"), "the best way to do it")

    def test_reject_paths(self):
        with TemporaryDirectory() as tmp:
            wheel = Path(tmp)/"test.zip"
            with zipfile.ZipFile(wheel, "w") as z:
                z.writestr("nvidia/../../unwanted.dll", b"abc")
                z.writestr("interviews.json", json.dumps(dict(format=1, clips=[dict(id="../path")])))
            with self.assertRaises(ValueError):
                unpack(wheel, Path(tmp))
            with self.assertRaises(ValueError):
                read_set(wheel, "quick")

    def test_mel_cache(self):
        rng = np.random.default_rng(3)
        source = rng.normal(size=26013).astype(np.float32)
        for size in (16, 56):
            def run(parts):
                class Encoder:
                    seen = []
                    def run(self, _, inputs):
                        self.seen.append(inputs["audio_signal"])
                        return [None, None, None, None, None]
                tr = Transducer.__new__(Transducer)
                tr.eou = size == 16
                tr.blank = 1026 if tr.eou else 1024
                tr.frames = size
                tr.chunk = 160 * size
                tr.window = np.pad(np.hanning(400).astype(np.float32), 56)
                tr.filters = np.ones((128, 257), np.float32)
                tr.encoder = Encoder()
                tr.decode = lambda *_: ""
                tr.reset_stream()
                for i, frames in enumerate(parts):
                    result = tr.stream(1, frames, i == len(parts)-1)
                self.assertEqual(result.duration_s, len(source)/16000)
                return np.concatenate(tr.encoder.seen, 0)
            whole = run([source])
            split = run(np.array_split(source, 27))
            np.testing.assert_allclose(whole, split)
            np.testing.assert_array_equal(whole[1:, :, :9], whole[:-1, :, -9:])

    def test_crash_report(self):
        with TemporaryDirectory() as tmp:
            meta = dict(methods=["control"], suite="quick", repeat=1, hardware="x64", ram=16, version="test",
                        os="11", date="today")
            report = write(Path(tmp), meta, [dict(status="failed", id="control", message="<bad>")])
            self.assertIn("&lt;bad&gt;", report.read_text(encoding="utf8"))


if __name__ == "__main__":
    unittest.main()
