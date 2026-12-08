"""Exercise the production capture supervisors and mixer with two independent endpoints."""
from dataclasses import replace
from pathlib import Path
import queue
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server.capture import CaptureManager
from server.capture_target import AudioTarget
from server.combined_capture import MAX_BUFFERED, PERIOD, keep_recent
from server.config import FRAME_SAMPLES, SAMPLE_RATE
from server.recorder import PCM_NAME, Recorder

BOTH = AudioTarget("combined", follow_default=True)


class Endpoint:
    def __init__(self, target, probe, clock):
        self.target, self.probe = target, probe
        self.ready = self.failure = None
        self.audio = queue.Queue()
        self.closed = False

    def frame(self):
        return None if self.audio.empty() else self.audio.get_nowait()

    def keep_recent(self, count):
        keep_recent(self.audio, count)

    def poll_failure(self):
        return self.failure

    def close(self):
        self.closed = True

    def fail(self, denied=False):
        self.failure = {"code": "capture_denied" if denied else "device_unavailable",
                        "retryable": not denied, "message": "Access denied." if denied else "Disconnected."}


class CombinedTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.
        self.controller = SimpleNamespace(is_running=True, is_shutdown=False)
        self.workers = []
        self.defaults = {"microphone": "mic-a", "loopback": "speakers-a"}

        def open_endpoint(target, **kwargs):
            self.assertIn(target.kind, self.defaults)
            worker = Endpoint(target, **kwargs)
            self.workers.append(worker)
            return worker

        self.manager = CaptureManager(BOTH, self.controller, lambda _: None, "test",
                                      open_endpoint, lambda: self.now, self.defaults.get)
        self.addCleanup(self.manager.close)

    def ready(self, worker):
        worker.ready = replace(worker.target, endpoint_id=self.defaults[worker.target.kind])

    def start(self):
        self.manager.step()
        mic, output = self.workers
        self.ready(mic)
        self.ready(output)
        self.manager.step()
        self.assertEqual(self.manager.snapshot()["state"], "ready")
        self.assertIsNone(self.manager.active.frame())
        return mic, output

    def tick(self):
        self.now += PERIOD + 0.0000001
        return self.manager.active.frame()

    def test_both_tones_enter_the_same_recording_at_real_time(self):
        mic, output = self.start()
        t = np.arange(FRAME_SAMPLES) / SAMPLE_RATE
        a = (.25 * np.sin(2 * np.pi * 500 * t)).astype(np.float32)
        b = (.20 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
        with tempfile.TemporaryDirectory() as directory:
            recorder = Recorder(Path(directory))
            try:
                for _ in range(32):
                    mic.audio.put(a)
                    output.audio.put(b)
                    self.now += PERIOD + 0.0000001
                    frame = next(self.manager.frames(self.manager.session))
                    np.testing.assert_allclose(frame, a + b)
                    recorder.add_audio(frame)
                    self.assertIsNone(self.manager.active.frame())
                elapsed = recorder.elapsed_s
                self.assertAlmostEqual(elapsed, 32 * PERIOD)
            finally:
                recorder.detach()
            recorded = np.fromfile(recorder.folder / PCM_NAME, dtype="<i2").astype(float) / 32767
            spectrum = 2 * np.abs(np.fft.rfft(recorded)) / recorded.size
            for hz, level in ((500, .25), (1000, .20)):
                self.assertAlmostEqual(spectrum[round(hz * elapsed)], level, places=3)

    def test_silence_solo_level_and_overlap_headroom(self):
        mic, output = self.start()
        samples = np.full(FRAME_SAMPLES, .8, np.float32)
        np.testing.assert_array_equal(self.tick(), np.zeros_like(samples))
        mic.audio.put(samples)
        np.testing.assert_array_equal(self.tick(), samples)
        output.audio.put(-samples)
        np.testing.assert_array_equal(self.tick(), -samples)
        mic.audio.put(samples)
        output.audio.put(samples)
        np.testing.assert_allclose(self.tick(), np.ones_like(samples))
        np.testing.assert_allclose(samples, .8)

    def test_slow_consumer_discards_stale_audio_and_bounds_catch_up(self):
        mic, _ = self.start()
        for i in range(64):
            mic.audio.put(np.full(FRAME_SAMPLES, i / 64, np.float32))
        self.now += 10
        frames = []
        while (frame := self.manager.active.frame()) is not None:
            frames.append(frame)
            self.assertLessEqual(len(frames), MAX_BUFFERED)
        self.assertGreater(len(frames), 1)
        self.assertGreater(frames[0][0], .65)
        self.assertGreaterEqual(frames[-1][0], .95)

    def test_each_default_can_change_without_restarting_the_other_or_the_session(self):
        self.start()
        session = self.manager.session
        for index, kind in enumerate(("microphone", "loopback")):
            previous = self.manager.active.sources[index].active
            healthy = self.manager.active.sources[1 - index].active
            self.defaults[kind] += "-new"
            self.manager.devices_changed()
            self.manager.step()
            self.assertTrue(previous.closed)
            self.assertFalse(healthy.closed)
            self.assertEqual(self.manager.snapshot()["state"], "partial")
            np.testing.assert_array_equal(self.tick(), np.zeros(FRAME_SAMPLES, np.float32))
            self.ready(self.workers[-1])
            self.manager.step()
            self.assertEqual(self.manager.snapshot()["state"], "ready")
            self.assertEqual(self.manager.session, session)

    def test_start_with_one_denied_source_and_repair_without_interrupting_the_other(self):
        for kind, code in (("microphone", "mic_denied"), ("loopback", "output_denied")):
            with self.subTest(kind=kind):
                self.manager.step()
                pair = self.workers[-2:]
                failed, healthy = sorted(pair, key=lambda w: w.target.kind != kind)
                self.ready(healthy)
                self.manager.step()
                self.assertIsNone(self.manager.active)
                failed.fail(denied=True)
                self.manager.step()
                self.assertEqual(self.manager.snapshot()["code"], code)
                self.assertTrue(self.manager.snapshot()["running"])
                self.assertEqual(self.manager.snapshot()["target"], BOTH.to_dict())
                session = self.manager.session
                self.manager.devices_changed()
                self.manager.step()
                self.assertIs(self.workers[-1], pair[-1])
                self.manager.retry()
                self.manager.step()
                self.ready(self.workers[-1])
                self.manager.step()
                self.assertEqual(self.manager.snapshot()["state"], "ready")
                self.assertEqual(self.manager.session, session)
                self.assertFalse(healthy.closed)
                self.controller.is_running = False
                self.manager.step()
                self.controller.is_running = True

    def test_both_missing_retry_only_the_retryable_side(self):
        self.manager.step()
        mic, output = self.workers
        mic.fail(denied=True)
        output.fail()
        self.manager.step()
        self.assertFalse(self.manager.snapshot()["running"])
        self.now += 2
        self.manager.step()
        self.assertEqual([w.target.kind for w in self.workers], ["microphone", "loopback", "loopback"])
        self.ready(self.workers[-1])
        self.manager.step()
        self.assertEqual(self.manager.snapshot()["state"], "partial")
        self.assertEqual(self.manager.snapshot()["code"], "mic_denied")

    def test_failed_combined_switch_rolls_back_the_previous_capture(self):
        pinned = AudioTarget("microphone", endpoint_id="pinned")
        self.manager.select(pinned, "first")
        self.manager.step()
        old = self.workers[0]
        old.ready = pinned
        self.manager.step()
        self.manager.select(BOTH, "both")
        self.manager.step()
        self.workers[-1].fail()
        self.workers[-2].fail()
        self.manager.step()
        self.assertIs(self.manager.active, old)
        self.assertFalse(old.closed)
        self.assertEqual(self.manager.snapshot()["state"], "failed")
        self.assertEqual(self.manager.target, pinned)

    def test_pause_does_not_open_devices_and_switching_away_closes_both(self):
        self.controller.is_running = False
        self.manager.step()
        self.assertEqual(self.manager.snapshot()["state"], "selected")
        self.assertFalse(self.workers)
        self.controller.is_running = True
        first = self.start()
        self.controller.is_running = False
        self.manager.step()
        self.assertTrue(all(worker.closed for worker in first))
        self.controller.is_running = True
        self.manager.step()
        second = self.workers[-2:]
        for worker in second:
            self.ready(worker)
        self.manager.step()
        self.manager.select(AudioTarget("loopback", endpoint_id="b"), "output-only")
        self.manager.step()
        self.assertFalse(any(worker.closed for worker in second))
        self.workers[-1].ready = self.workers[-1].target
        self.manager.step()
        self.assertTrue(all(worker.closed for worker in second))
        self.assertEqual(self.manager.active.ready.endpoint_id, "b")

    def test_wire_and_persisted_combined_targets_always_follow_both_defaults(self):
        self.assertEqual(AudioTarget.from_dict({"kind": "combined"}), BOTH)
        self.assertEqual(AudioTarget.from_dict(BOTH.to_dict()), BOTH)
        self.assertEqual(AudioTarget.from_settings(SimpleNamespace(input_kind="combined")), BOTH)
        for key, value in (("name", "old"), ("index", 0), ("endpoint_id", "old")):
            with self.assertRaises(ValueError):
                AudioTarget.from_dict({"kind": "combined", key: value})


if __name__ == "__main__":
    unittest.main()
