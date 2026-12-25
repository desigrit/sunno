# Sunno speech benchmarks

[Windows](https://github.com/desigrit/sunno#interview-benchmarks) ·
[macOS](https://github.com/desigrit/sunno-macos#interview-benchmarks) ·
[Aggregate results for all 32 runs](interview-results.csv)

## Interview replay

Sunno Beta 1.0.100.0-beta.1 delivered audio at real-time speed to each warmed engine.
The full suite ran once per method with the same 18 English interview excerpts and
two silence checks. Ten methods ran on both machines, seven more on Windows and five
more on Mac. The machines ran independently.

- **Windows x64** used a Quadro RTX 8000 with 48 GB of VRAM and 64 GB of system RAM.
  The Whisper baseline used CTranslate2 on CUDA with FP16.
- **macOS** used an Apple M1 Max with 32 GB of unified memory. The WhisperKit baseline
  allowed the CPU and Neural Engine for audio encoding and text decoding. Core ML
  schedules individual operations.

### Reading the results

The [CSV](interview-results.csv) contains one row per method and machine. Times are in
milliseconds. The charts round to the nearest millisecond. The median (p50) describes
a typical result. The 95th percentile (p95) makes longer waits visible.

- **First text** starts at detected speech onset and stops at the first nonempty caption,
  even if that caption later changes. A clip with no caption has no first-text time.
- **Word lag** starts at the aligned end of each spoken word and stops at its last
  uninterrupted appearance in Sunno's caption events. A word that stays visible before
  it finishes scores zero. Display rendering and model startup are outside this interval.
- **Matched words** counts the timed words that could be matched to the output. Six
  clips supplied 101 timed words. Missing words have no lag value, so compare this
  count alongside both latency percentiles.
- **Withdrawals per 100** counts how many words disappeared during revisions, normalized
  by the 503 words in the reference drafts. Multiple revisions can remove a word more
  than once. The reference drafts came from Whisper and have not been human-scored.
  The interview results measure latency and revision behavior. They cannot establish
  an accuracy ranking.
- **Reliability** has separate counts for empty reviews, expired reviews and missing final
  captions. Sunno keeps the live wording when a reviewer returns no text.

### What changed between methods

**Whisper** processes growing speech while the speaker talks. Rolling reuses text where
successive drafts agree and checks the full phrase at the end. Turbo and Distil-Whisper
use smaller decoders. On Windows, the TensorRT variant moves Turbo's encoder to TensorRT
and leaves the decoder in CTranslate2. INT8 uses 8-bit weights with FP16 computation.

**Mac compute settings** change which hardware Core ML can use. Split allows the Neural
Engine for audio encoding and the GPU for text decoding. GPU allows the GPU for both.
Both also permit the CPU. On the M1 Max, the GPU setting reduced large-v3 median word
lag from 5,495 to 3,164 ms with 101 matches in both runs.

**Streaming** carries state from one update to the next. Parakeet Live uses 160 ms chunks,
Nemotron Live uses 560 ms chunks and Zipformer runs on the CPU. Apple Speech Fast requests
earlier provisional results from the system recognizer.

**Two-model methods** use the first model for live text and the second to check the phrase.
Parakeet TDT, Whisper Turbo and Whisper large-v3 can serve as reviewers. A late replacement
can move the last stable appearance of a word many seconds past its first appearance.

For the implementation and test controls, see the
[Windows test guide](https://github.com/desigrit/sunno/blob/v1.0.100.0-beta.1/Beta/README.md)
and [macOS test guide](https://github.com/desigrit/sunno-macos/blob/v1.0.100.0-beta.1/docs/SUNNO-BETA.md).

## Model specifications

Sunno supports [Windows 10 build 18362 or later](https://github.com/desigrit/sunno/blob/master/app/Package.appxmanifest)
and [Apple silicon with macOS 13.3 or later](https://github.com/desigrit/sunno-macos#installing).
Apple Speech needs macOS 26 or later. Windows AI Speech needs a supported PC and a non-Store
build. Moonshine and Windows AI Speech are experimental.

The regular model picker lists the following approximate downloads, excluding runtime
libraries and translation. M and B stand for millions and billions of model parameters.
A blank parameter count means the guide has no count for that model.

| Model | Parameters | Download | Spoken languages | Supported builds |
|---|---:|---:|---|---|
| Whisper large-v3 | 1.55B | 3.09 GB | 100 + Auto | Windows x64, Mac |
| Distil-Whisper large-v3 | 756M | 1.52 GB | English | Windows x64, Mac |
| Whisper medium | 769M | 1.53 GB | 99 + Auto | Windows x64, Mac |
| Whisper small | 244M | 490 MB | 99 + Auto | Windows x64, Mac |
| Whisper base | 74M | 145 MB | 99 + Auto | Windows x64, Mac |
| Whisper base on ONNX | 74M | 202 MB | 99 + Auto | Windows ARM64 |
| Whisper tiny on ONNX | 39M | 129 MB | 99 + Auto | Windows ARM64 |
| Zipformer | | 69 MB | English | Windows x64, Windows ARM64, Mac |
| Kroko | | 68 MB | English | Windows x64, Windows ARM64, Mac |
| Moonshine Tiny Streaming | 34M | 43 MB | English | Windows x64 |
| Moonshine Small Streaming | 123M | 136 MB | English | Windows x64 |
| Moonshine Medium Streaming | 245M | 257 MB | English | Windows x64 |
| Windows AI Speech | | Windows-managed | English | Windows x64, Windows ARM64 |
| Apple Speech | | macOS-managed | Apple locales | Mac |
| Apple Speech + Whisper | | Apple Speech + 3.09 GB | Locales supported by both | Mac |

The [Windows catalog](https://github.com/desigrit/sunno/blob/master/server/models.py),
[native ARM64 catalog](https://github.com/desigrit/sunno/blob/master/server/arm_whisper.py),
[experimental options](https://github.com/desigrit/sunno/blob/master/server/experimental_models.py)
and [Mac catalog](https://github.com/desigrit/sunno-macos/blob/main/server/models.py) define
the entries. Parameter counts come from [Whisper](https://github.com/openai/whisper#available-models-and-languages),
[Distil-Whisper](https://huggingface.co/distil-whisper/distil-large-v3) and
[Moonshine](https://github.com/moonshine-ai/moonshine/blob/main/docs/models/available-models.md).

## Reference tests

These earlier tests use separate datasets and settings. A single decode measures the work
of one model call. Live word lag includes the time between calls and later corrections.

### Single-pass Whisper decoding

| Model | Windows CPU | Windows GPU | Mac CPU | Mac WhisperKit |
|---|---:|---:|---:|---:|
| Whisper large-v3 | 4,400 ms | 650 ms | 4,684 ms | 2,497 ms |
| Distil-Whisper large-v3 | 3,610 ms | 500 ms | No data | No data |
| Whisper medium | 2,260 ms | 550 ms | 2,683 ms | 1,362 ms |
| Whisper small | 810 ms | 250 ms | 1,177 ms | 370 ms |
| Whisper base | 405 ms | 55 ms | 698 ms | 136 ms |

- [Windows reference times](https://github.com/desigrit/sunno/blob/master/server/hardware.py) come from the model picker. They use a Core i9-14900K (16 threads, INT8) and a Quadro RTX 8000 (CUDA, FP16) with clips lasting 2, 4 and 8 seconds. The base CPU time is an estimate.
- [Mac measurements](https://github.com/desigrit/sunno-macos/blob/main/docs/MACOS-PORT.md#whisperkit-measured) use the same six seconds of speech on an M1 Max for both CTranslate2 on the CPU and WhisperKit with the GPU and Neural Engine.

The [Snapdragon X Elite test](https://github.com/desigrit/sunno/blob/master/bench/results/README.md#mean-decode-ms-budget-1000-ms)
measured mean decode time under two CPU power settings.

| Snapdragon X Elite | Balanced | Best Performance |
|---|---:|---:|
| Whisper base | 519 ms | 297 ms |
| Whisper tiny | 203 ms | 132 ms |

### Earlier speech and memory tests

The [public speech test](https://github.com/desigrit/sunno/blob/master/bench/results/README.md#accuracy-and-memory-sanity-checks) uses
200 words read by one speaker. Each word error changes the score by half a percentage point.
Windows peak memory covers the speech recognition process alone. The app, speaker labels and GPU
memory add to that figure.

| Model | Peak process RAM | Word error rate |
|---|---:|---:|
| Whisper large-v3 | 3,332 MiB | 5.0% |
| Distil-Whisper large-v3 | 1,828 MiB | 7.5% |
| Whisper small | 745 MiB | 9.5% |
| Whisper base | 356 MiB | 10.5% |
| Zipformer | 225 MiB | 5.0% |
| Kroko | 248 MiB | 9.5% |
| Moonshine Tiny | 255 MiB | 12.5% |
| Moonshine Small | 431 MiB | 6.5% |
| Moonshine Medium | 595 MiB | 5.5% |

The [Moonshine replay](https://github.com/desigrit/sunno/blob/master/bench/results/README.md#2026-10-05-moonshine-caption-processing-delay)
ran three English clips three times each on a Core i9-14900K and an M1 Max after warm-up.
Both ran on CPU. The Mac used a preview build. The regular Mac release does not include
Moonshine. The two medians measure the wait for the first caption after speech starts and
the wait for the final caption after speech ends.

| Model | Windows first | Windows final | Mac first | Mac final |
|---|---:|---:|---:|---:|
| Moonshine Tiny | 0.64 s | 1.64 s | 0.51 s | 0.55 s |
| Moonshine Small | 1.10 s | 3.94 s | 0.54 s | 0.57 s |
| Moonshine Medium | 1.53 s | 6.07 s | 0.56 s | 0.62 s |

## Rebuild the figures

[render.py](render.py) reads the aggregate CSV and the specification and timing tables
on this page. Run it from this directory with Python 3.12 and Matplotlib 3.10.8.

```sh
python render.py
```

Add `--png` to export high-resolution PNGs alongside the five SVGs.
