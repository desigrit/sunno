# Sunno

**Live captions for conversations, calls and videos on Windows.**

Choose your microphone, the audio playing on your PC, or both.
Once you download a speech model, captioning works offline. Your audio stays on your PC.

[Install](#install) · [Mac latency](#caption-latency-on-macos) · [Model guide](#speech-models) · [Interview benchmarks](#interview-benchmarks) · [Mac app](https://github.com/desigrit/sunno-macos)

![Sunno captioning a four-person conversation, with each speaker labelled](docs/screenshot.png)

## Why this exists

I kept missing things.

The end of a sentence when someone turned their head.
The name of the restaurant. The punchline everyone else laughed at. If you’ve ever nodded
along and hoped nobody would ask a follow-up question, you know why I built Sunno.

Sunno means “listen” in Hindi and Urdu.

## What it does

- **Follow a conversation.** Read the words as people speak. Turn on speaker labels to see who said what.
- **Caption both sides of a call.** Choose **Windows default (Input + Output)** to combine your microphone and playback in one transcript.
- **Watch a video.** Keep a strip of captions above the video in compact mode. Adjust the text size or copy a passage.
- **Read in another language.** Choose [Translate to](#spoken-language-and-translation) to translate each phrase as the speaker finishes it.
- **Save a conversation.** Start a [recording](#recording) to keep the audio and a transcript with timestamps.

## Caption latency on macOS

A few seconds of lag can cost me my turn to reply. With Whisper large-v3 on the [same interview clips](#interview-benchmarks),
the median delay from the end of a spoken word to its final appearance in the captions was
**5.5 seconds** on my M1 Max and **0.58 seconds** on my Windows PC with a Quadro RTX 8000.
I’m testing whether a streaming model can keep up with the speaker while Whisper corrects
mistakes without making me reread whole lines.

## Speech models

I started with **Whisper large-v3** for [accented speech](docs/ENGINEERING.md#why-these-choices).
On a PC without a dedicated GPU, **Kroko** and **Zipformer** stream English on the CPU.
Each download is under 70 MB.

![Sunno model guide. Windows x64 and Apple silicon offer Whisper base through large-v3. Windows ARM64 offers base and tiny. All three support Zipformer and Kroko.](docs/benchmarks/model-guide.svg)

**Kroko** adds punctuation and capitalization. **Zipformer** produces lowercase text.
Multilingual **Whisper** models let you select a language or use **Auto** to detect it.

[Model specifications and platform requirements](docs/benchmarks/README.md#model-specifications) · [Whisper processing time](#whisper-processing-time)

## Interview benchmarks

Sunno Beta replayed 18 English interview clips and two silence checks in real time, once
per method after warm-up. I tested 17 methods on Windows and 15 on macOS, including
experimental engines. The chart compares the ten methods that ran on both systems.

I measured **word latency** for 101 time-stamped words across six clips. The clock starts
when the speaker finishes a word and stops when that word appears and stays in the caption.
Only matched words count toward the median.

![Median word latency for ten shared methods. Whisper large-v3 matched 101 timed words on both systems. Nemotron Live took 672 ms on Windows and 675 ms on Mac, matching 96 and 97 words respectively.](docs/benchmarks/interview-comparison.svg)

With **Nemotron Live**, median word latency was almost identical on Windows (672 ms)
and Mac (675 ms). It matched 96 of the 101 timed words on Windows and 97 on Mac.
**Whisper large-v3** matched all 101 on both.

<details>
<summary>All 32 runs by platform</summary>

The rust bars show median word latency. The p95 column shows the 95th percentile.
The green bars show how many of the 101 timed words matched. In paired methods,
the first model supplies live captions and the second reviews completed phrases.

![All 17 Windows results ordered by median word latency. Distil-Whisper recorded 297 ms median latency and 683 ms at p95, matching 100 of 101 words.](docs/benchmarks/windows-runs.svg)

On Windows, Turbo + TensorRT had the lowest median word latency at 284 ms.
Parakeet + Turbo recorded 328 ms with fewer revisions, withdrawing 29 words per
100 reference words compared with 55 for Turbo + TensorRT.

![All 15 Mac results ordered by median word latency. Parakeet Live had the lowest median at 299 ms, with 79 matched words and one missing final caption.](docs/benchmarks/mac-runs.svg)

On the M1 Max, Parakeet + Whisper and Nemotron + Whisper both matched all 101 timed words.
Parakeet had lower median latency (381 vs 636 ms) and higher p95 latency (12.43 vs 1.28 seconds).
Both had two review timeouts.

</details>

[Methodology](docs/benchmarks/README.md) · [Aggregate results (CSV)](docs/benchmarks/interview-results.csv)

### Whisper processing time

<details>
<summary>Single-pass decoding on Intel, NVIDIA, Snapdragon and Apple silicon</summary>

These tests measure a single decode. The Windows and Mac tests used different clips and
settings, so compare models within each test. The interview benchmark above uses identical
audio across systems.

![Single-pass Whisper results. Small took 810 ms on a Core i9, 250 ms on a Quadro RTX 8000 and 370 ms through WhisperKit on an M1 Max. Snapdragon X Elite ran base in 519 ms in Balanced mode.](docs/benchmarks/whisper-decode.svg)

[Decode settings, memory measurements and Moonshine results](docs/benchmarks/README.md#reference-tests)

</details>

[Product decisions](#product-decisions-and-model-judgment) · [How I worked with AI](#how-i-worked-with-ai) · [What I pushed back on](#what-i-pushed-back-on)

## Install

<a href="https://get.microsoft.com/installer/download/9msv0v6jv8hk?referrer=appbadge&amp;cid=sunno-github"><picture><source media="(prefers-color-scheme: dark)" srcset="https://get.microsoft.com/images/en-us%20light.svg" width="200"><img alt="Get Sunno from the Microsoft Store" src="https://get.microsoft.com/images/en-us%20dark.svg" width="200"></picture></a>

You can also [build Sunno from source](#building).

Choose a model on first launch. Whisper large-v3 is about 3 GB. Zipformer and Kroko
are each under 70 MB. On a PC with an NVIDIA GPU, Sunno also downloads about 450 MB
of CUDA libraries once. You’ll need an internet connection for downloads and update checks.

For macOS, [download the Mac app](https://github.com/desigrit/sunno-macos).

## Using Sunno

### Spoken language and translation

In the sidebar, expand **Language** and choose **Spoken language** to search by name. English is the default.
Choose a language to keep captions in it, or choose **Auto** on a multilingual Whisper model.
Auto shows the language it detects and waits for sustained speech before switching. English-only
models show English. Sunno remembers your preference when you return to a compatible model.

Choose **Translate to** to read completed phrases in another language. The first use downloads
a 638 MB translation model. Recognition and translation run on your device. Saved transcripts
keep the original words and timestamps alongside completed translations.

<details>
<summary>Speaker labels, scrolling, appearance, updates and speech engines</summary>

### Everyday use

**Windows default (Input + Output)** follows both default devices. Recordings include
the same mix. In **Settings > Captions**, choose **Automatic (Experimental)** for speaker
labels or **Off** for just the words. Labels can change as more speech arrives.

Scroll up to read earlier captions. Scroll back near the bottom or choose **Skip to current**
to resume following live speech. Pauses and corrections preserve your place.

### Appearance

Choose **System**, **Light** or **Dark** in Settings > Appearance. The default follows
Windows. Switching themes leaves captioning running. Windows contrast themes take precedence.

### Updates

In **Settings > Updates**, choose **Check for updates** to look for stable releases on GitHub.
**Download update** shows progress and supports cancellation. **Install update** opens
Windows App Installer. Finish any recording first. Updating closes Sunno and clears the
live transcript. Settings and downloaded speech models stay in place.

### Windows speech engines

Windows x64 runs Whisper on the CPU or an NVIDIA GPU. Native ARM64 runs Whisper base and
tiny through ONNX Runtime GenAI. Both builds support Zipformer and Kroko. Moonshine Tiny,
Small and Medium Streaming are English options on x64.

Windows AI Speech is available on supported PCs in non-Store builds. Windows manages
model setup. Moonshine and Windows AI Speech provide line-level captions without word
confidence, clarity scores or word-level recording navigation. ARM64 Whisper also provides
line-level captions.

Streaming engines process new audio as it arrives. Whisper revisits the growing phrase and
checks it again at the end. Sunno spaces out live updates when decoding takes longer.
See the [first engine tests](bench/results/README.md#2026-10-05-engine-preview-first-observational-pass).

</details>

<details>
<summary>Compact mode and model picker</summary>

<table>
<tr>
<td width="50%"><img alt="Sunno in compact mode, a small strip showing only the captions" src="docs/screenshot-compact.png"></td>
<td width="50%"><img alt="The speech model picker, listing seven models with their download size and expected delay" src="docs/screenshot-models.png"></td>
</tr>
<tr>
<td>Compact mode, for when you want the words and nothing else.</td>
<td>The model picker shows download sizes and estimated delays.</td>
</tr>
</table>

</details>

## It runs on your PC. All of it.

Sunno recognizes speech and translates captions on your PC. There’s no account or telemetry.
After setup you can turn off Wi-Fi and keep captioning. Your conversations are not being uploaded anywhere.

Sunno connects to download models, NVIDIA libraries when needed, and updates you request from GitHub.
Update checks never include your audio or captions.

If you pin a speaker, their name and voice fingerprint are written to disk so Sunno can
recognize them next time. Sunno saves audio and transcripts only when you record. See [PRIVACY.md](PRIVACY.md).

## Product decisions and model judgment

I built Sunno to help me follow a conversation as it happens. Getting the words right matters, but so do delay and how often a line changes while I am reading it.

### Tradeoffs I made

**Choose a model the computer can keep up with.** I started with Whisper large-v3 because of accented speech. Smaller models give people with slower PCs another option, with a possible loss in accuracy. We removed a fixed "Recommended" label because it could point to a model that was too slow on that person's PC. [Model choices](docs/CONTEXT.md#model-descriptions-say-what-a-model-is-never-whether-to-pick-it)

**Show words early, then correct them.** Windows Whisper makes a quick first attempt and checks the completed sentence again. This keeps one model in memory, but uses more processing and can make people reread a line. Fewer wrong words do not automatically mean easier captions. [How this works](docs/ENGINEERING.md#why-these-choices)

**Check what a fix accidentally removes.** A filter caught fake caption credits, but also deleted real speech such as "The book was translated by Tolkien himself." Review uncovered the gap. We narrowed the filter and added checks for both unwanted credits and real sentences. Those checks cover known examples; they do not tell us how often the problem happens in everyday use. [Examples](tests/test_hallucinations.py)

**Let old context expire.** Recent captions help the model recognize names, but a wrong word can influence later captions. Sunno limits how much earlier text it reuses and clears that context after silence. The cost is losing some continuity. [Recognition code](server/asr.py)

### How I worked with AI

AI helped investigate problems and write code and tests. I tried the builds in conversations and while watching videos, then brought back specific failures.

When one webinar presenter appeared as several speakers, I asked whether speaker labels should improve or go. The investigation showed that recognizing words and identifying speakers use separate systems. Changing the speech model alone would not fix the speaker labels. [Speaker matching](server/speaker.py)

### What I pushed back on

I rejected a single-speaker mode because I switch between different kinds of videos. I also wanted captions to work without confirmation prompts or saved voice profiles.

I asked for **Off** and **Automatic (Experimental)**, with labels that can be corrected as more speech arrives. Those choices are now in the Windows app. The tradeoff remains: an early label can be wrong, and changing it can distract the reader. This does not establish an improvement in speaker accuracy.

### What I would measure next

I want to check the transcripts by hand, especially names and accented speech, and measure
battery use during a full webinar. For speaker labels, I want to count how often Sunno splits
one speaker into several people or combines different voices under one name.

## Recording

Press the record button beside the compact-mode button. Sunno writes the audio and its
transcript when you stop.

```
~/Sunno/Recordings/Recording/
  audio.m4a         AAC, 16 kHz mono, about 23 MB an hour
  transcript.json   speakers, timings, per word offsets
  transcript.txt    plain text with speaker labels and timestamps
```

Change the folder in Settings. A few things worth knowing:

- **Nothing is written until you press record.** The folder is not created until the first save,
  so an install that never records leaves no trace.
- **A recording ends when you stop it or close Sunno, and not before.** Pausing, swapping
  microphone, changing speech model and a dropped USB cable are all gaps inside one recording
  rather than the end of it.
- **An interrupted recording is finished on the next launch** rather than lost. Audio is appended
  as it arrives and each line is written as it is decoded, so a process that dies mid meeting
  costs you the sentence being spoken and nothing more.
- **The audio is the recogniser's own 16 kHz mono stream**, tapped before any conditioning. Right
  for speech and not archival, but it does mean the audio and the transcript can never disagree,
  because they are the same samples.

## Honest about what it cannot do

- **Room noise and overlapping speech** make it harder to pick out individual words.
  Moving a microphone closer can help more than switching models.
  See the [microphone tests](docs/ENGINEERING.md#microphone-matters-more-than-the-model).
- **Speaker labels are experimental.** Sunno can mistake similar voices for one another,
  especially during short or overlapping turns. New installations start with labels set to **Off**.
  Updates preserve your setting. With labels off, Sunno skips speaker identification.

## Building

<details>
<summary>Run the backend, build Windows packages and run tests</summary>

Requires .NET 8, the Windows App SDK, and Python 3.12 from python.org. Not the Microsoft Store
Python build, which is sandboxed and unreliable at loading native CUDA DLLs.

```powershell
winget install --id Python.Python.3.12 --scope user
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the backend on its own, useful for testing without the desktop app:

```powershell
.\.venv\Scripts\python.exe -m server.app --list-devices
.\.venv\Scripts\python.exe -m server.app --device "Umik-1"
```

Build the Microsoft Store package:

```powershell
.\packaging\build-msix.ps1 -Store
.\packaging\build-msix.ps1 -Architecture arm64 -Store
```

Upload the versioned `_Store.msix` file in `packaging/out/store/` to Partner Center.
This build excludes the experimental Windows AI Speech API and its `systemAIModels`
capability. Whisper and the streaming models remain available, with Moonshine also included
in x64. Upload both architecture packages in the same Partner Center submission. Microsoft currently
[excludes this Windows speech API from Store publication](https://learn.microsoft.com/en-us/windows/ai/apis/speech-recognition).
For local or GitHub previews that include it, build without `-Store`; those packages go in
`packaging/out/`.

Tests are standalone scripts rather than pytest:

```powershell
.\.venv\Scripts\python.exe tests\test_biquad.py
.\.venv\Scripts\python.exe tests\test_hallucinations.py
```

</details>

## How it fits together

```
microphone ──► resample 16 kHz ──► Silero VAD ──► Whisper large-v3 ──► WebSocket ──► WinUI app
                                                   (CUDA, or CPU)
```

A Python backend does capture and recognition. A WinUI 3 desktop app displays the results and
talks to it over a local WebSocket. They are separate processes on purpose, so the display could
later move to a handheld screen while this PC keeps doing the work.

<details>
<summary>Source directories</summary>

| Directory | Contents |
|---|---|
| `server/` | Python backend: capture, VAD, recognition, speaker labelling |
| `app/` | WinUI 3 desktop app |
| `ui/` | Browser client, for the phone or handheld route |
| `packaging/` | Icon generation, CUDA trimming, MSIX build |
| `docs/CONTEXT.md` | Project context and accumulated learnings, for picking this up cold |
| `docs/ENGINEERING.md` | Why each decision was made, with the measurements behind it |

</details>

## Licence

MIT. See [LICENSE](LICENSE) and [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

Sunno is free, and the source is public so you can read exactly what it does with your
microphone rather than taking my word for it. If you find something that contradicts
[PRIVACY.md](PRIVACY.md), that is a bug and I want to know about it.
