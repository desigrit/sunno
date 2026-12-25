"""Greedy English RNN-T and token-duration decoding with the same CUDA provider."""
import time

import numpy as np
import onnxruntime as ort

from server.engine import Transcript


def session(path, gpu=True):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    # On Turing, ORT 1.23.2's extended CUDA optimizations can turn both
    # Parakeet exports into blank-only recognizers. Basic passes preserve speech.
    if gpu and path.parent.name in ("tdt", "onnx"):
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    providers = ["CPUExecutionProvider"]
    if gpu:
        providers.insert(0, ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}))
    model = ort.InferenceSession(str(path), sess_options=options, providers=providers)
    if gpu and model.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("CUDA failed to load. Check your NVIDIA driver and the downloaded runtime.")
    model.disable_fallback()
    return model


class Decoder:
    def __init__(self, settings, root):
        self.settings = settings
        key = settings.model_size
        self.tdt = key == "tdt"
        self.eou = key == "eou"
        self.blank = 1026 if self.eou else 1024
        if self.eou:
            enc, dec, vocab = "onnx/encoder_fp16.onnx", "onnx/decoder_joint_fp16.onnx", "vocab.txt"
        elif self.tdt:
            enc, dec, vocab = "encoder-model.fp16.onnx", "decoder_joint-model.fp16.onnx", "vocab.txt"
        else:
            enc, dec, vocab = "fp16/encoder_model.onnx", "fp16/decoder_model.onnx", "shared/tokens.txt"
        lines = (root / vocab).read_text(encoding="utf8").splitlines()
        self.tokens = lines if self.eou else [line.rsplit(" ", 1)[0] for line in lines]
        if len(lines) < self.blank:
            raise ValueError("Incomplete token list")
        self.encoder = session(root / enc)
        self.decoder = session(root / dec)
        self.compute_detail = dict(engine="ONNX Runtime", device="cuda", precision="FP16 weights",
                                   model=key, providers=self.encoder.get_providers())

    def reset_predictor(self):
        self.pieces = []
        self.last = np.array([[self.blank]], np.int32)
        self.states = [np.zeros((1 if self.eou else 2, 1, 640), np.float32) for _ in range(2)]

    def decode(self, encoded, length):
        i = emitted = 0
        one = np.array([1], np.int32)
        while i < min(int(length[0]), encoded.shape[-1]):
            output, _, h, c = self.decoder.run(None, dict(
                encoder_outputs=np.ascontiguousarray(encoded[:, :, i:i+1]), targets=self.last,
                target_length=one, input_states_1=self.states[0], input_states_2=self.states[1]))
            logits = output.reshape(-1)
            token = logits[:self.blank+1].argmax()
            step = int(logits[self.blank+1:].argmax()) if self.tdt else 0
            if token != self.blank:
                self.states = [h, c]
                self.last[0, 0] = token
                emitted += 1
                if token < 1024:
                    self.pieces.append(self.tokens[token])
            if step or token == self.blank or emitted >= 10:
                i += max(1, step)
                emitted = 0
        return "".join(self.pieces).replace("▁", " ").strip()

    def close(self):
        self.encoder = self.decoder = None

    def warmup(self):
        from .bench import cases
        from .engines import words
        sample = next(cases("smoke"))
        if self.tdt:
            result = self.final(sample["pcm"])
        else:
            result = self.stream(0, sample["pcm"], True)
            self.reset_stream()
        if len(set(words(result.text)) & set(words(sample["reference"]))) < 4:
            raise RuntimeError("The GPU speech check failed. Try another method or update the NVIDIA driver.")


class TDT(Decoder):
    def __init__(self, settings, root):
        super().__init__(settings, root)
        self.pre = session(root / "nemo128.onnx", False)

    def recognize(self, audio, final):
        start = time.monotonic()
        self.reset_predictor()
        signal, length = self.pre.run(None, dict(waveforms=audio[None, :],
                                                 waveforms_lens=np.array([len(audio)], np.int64)))
        encoded, count = self.encoder.run(None, dict(audio_signal=signal, length=length))
        text = self.decode(encoded, count)
        return Transcript(text, len(audio)/16000, (time.monotonic()-start)*1000, final)

    def partial(self, audio):
        return self.recognize(audio, False)

    def final(self, audio):
        return self.recognize(audio, True)


class Transducer(Decoder):
    def __init__(self, settings, root):
        super().__init__(settings, root)
        self.frames = 16 if self.eou else 56
        self.chunk = self.frames * 160
        self.filters = (np.load(root / "mel_filters.npy").astype(np.float32) if self.eou else
                        np.fromfile(root / "shared/filterbank.bin", np.float32).reshape(128, 257))
        self.window = np.pad(np.hanning(400).astype(np.float32), 56)
        self.compute_detail["chunk_ms"] = self.frames * 10
        self.reset_stream()

    def reset_stream(self):
        self.reset_predictor()
        layers, width = (17, 512) if self.eou else (24, 1024)
        self.cache = (np.zeros((1, layers, 70, width), np.float32),
                      np.zeros((1, layers, width, 8), np.float32), np.zeros(1, np.int64))
        self.mel_history = np.zeros((128, 9), np.float32)
        # Left context includes one extra sample for the pre-emphasis filter.
        self.samples = np.zeros(257, np.float32)
        self.count = 0

    def push(self):
        x = self.samples[:257+self.chunk+96]
        y = x[1:] - 0.97*x[:-1]
        windows = np.lib.stride_tricks.sliding_window_view(y, 512)[::160]
        power = np.abs(np.fft.rfft(windows * self.window, axis=1)) ** 2
        mel = np.log(self.filters @ power.T + 2.0**-24).astype(np.float32)
        signal = np.concatenate((self.mel_history, mel), axis=1)
        encoded, count, *self.cache = self.encoder.run(None, dict(
            audio_signal=signal[None, :, :], length=np.array([signal.shape[-1]], np.int64),
            cache_last_channel=self.cache[0], cache_last_time=self.cache[1],
            cache_last_channel_len=self.cache[2]))
        self.mel_history = mel[:, -9:]
        self.samples = self.samples[self.chunk:]
        self.decode(encoded, count)

    def stream(self, uid, audio, final):
        start = time.monotonic()
        self.count += len(audio)
        self.samples = np.concatenate((self.samples, audio))
        if final:
            remaining = len(self.samples) - 257
            tail = 10240 if self.eou else 5120
            padding = tail + (-(remaining+tail) % self.chunk) + 96
            self.samples = np.pad(self.samples, (0, padding))
        while len(self.samples) >= 257+self.chunk+96:
            self.push()
        text = "".join(self.pieces).replace("▁", " ").strip()
        return Transcript(text, self.count/16000, (time.monotonic()-start)*1000, final)
