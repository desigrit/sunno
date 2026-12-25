# Sunno

**Live captions for the conversation in front of you, running entirely on your own PC.**

[Interview benchmarks](#interview-benchmarks) · [Model guide](#speech-models) · [Whisper processing time](#whisper-processing-time) · [Mac app](https://github.com/desigrit/sunno-macos)

![Sunno captioning a four person conversation, with each speaker labelled](docs/screenshot.png)

---

## Why this exists

I kept missing things.

Not the big things. I hear those. It is the small ones that go past: the end of a sentence when
someone turns their head, the name of the restaurant, the punchline everyone else laughs at. You
nod along and hope nobody asks a follow up question. If you have done that, you already know why
this app exists.

Sunno means "listen" in Hindi and Urdu.

Read about the [product decisions and model judgment](#product-decisions-and-model-judgment),
[how I worked with AI](#how-i-worked-with-ai), and [what I pushed back on](#what-i-pushed-back-on).

## What it does

### Interview benchmarks

With **Whisper large-v3**, median word lag was **575 ms** on a Quadro RTX 8000 and
**5,495 ms** on an M1 Max, a **9.6×** difference. With **Nemotron Live**, the medians
were just **3 ms** apart.
Nemotron processes speech in 560 ms chunks and carries context from one chunk to the next.

![Median stable word lag for ten shared methods. Whisper large-v3 matched 101 timed words on both systems. Nemotron Live took 672 ms on Windows and 675 ms on Mac, matching 96 and 97 words respectively.](docs/benchmarks/interview-comparison.svg)

Sunno Beta replayed the same 18 English interview excerpts and two silence checks in real time
on both machines, once per method after warm-up. Word lag runs from the end of a spoken word
until it stays in the caption. Six excerpts supplied 101 timed words. The counts show how
many matched and contributed to each result.

<details>
<summary><strong>All 32 runs</strong> · First caption, median and p95 word lag, edits and missed reviews</summary>

#### Windows on the Quadro RTX 8000

**Whisper Turbo with TensorRT** delivered the first caption in **563 ms** and settled words
in **284 ms** at the median. **Parakeet + Turbo** settled words in **328 ms** and withdrew
29 words per 100 reference words, compared with 55 for Turbo with TensorRT.

![All 17 Windows results ordered by median word lag. Distil-Whisper recorded 297 ms median lag and 683 ms at p95, matching 100 of 101 words.](docs/benchmarks/windows-runs.svg)

#### macOS on the M1 Max

**Parakeet + Whisper** and **Nemotron + Whisper** both matched all 101 timed words.
Parakeet had the shorter median lag (**381 vs 636 ms**), but the order reversed at the
95th percentile (**12.43 vs 1.28 seconds**). Both had two reviews time out.

![All 15 Mac results ordered by median word lag. Parakeet Live had the lowest median at 299 ms, with 79 matched words and one missing final caption.](docs/benchmarks/mac-runs.svg)

In a pairing, the first model supplies live captions and the second checks completed phrases.
The p95 mark shows the delay by which 95% of matched words had settled.

</details>

[How the benchmark works](docs/benchmarks/README.md) ·
[All 32 results as CSV](docs/benchmarks/interview-results.csv)

### Speech models

Open **Speech model** in the sidebar. The regular releases offer the models below.
Sunno Beta tests additional engines and ways of combining them.

![Sunno model guide. Windows x64 and Apple silicon offer Whisper base through large-v3. Windows ARM64 offers base and tiny. All three support Zipformer and Kroko.](docs/benchmarks/model-guide.svg)

- **For multilingual speech**, choose Whisper and set a language or use **Auto**. On Windows x64,
  Whisper uses the CPU or an NVIDIA GPU. Native ARM64 uses ONNX Runtime GenAI. Apple silicon
  uses WhisperKit with Core ML.
- **For lightweight English captions**, Kroko includes capitalization and punctuation. Zipformer
  produces lowercase text. Both stream on the CPU.
- **For Apple Speech + Whisper**, Apple provides the live words and large-v3 checks completed
  phrases. Choose a language both support.

[Model specs and platform requirements in text](docs/benchmarks/README.md#model-specifications)

### Whisper processing time

<details>
<summary>Compare single-pass decoding on Intel, NVIDIA, Snapdragon and Apple silicon</summary>

A shorter decode leaves more time for the next update. Live caption delay also depends on
when Sunno starts decoding and how often it revises a phrase.

![Single-pass Whisper results. Small took 810 ms on a Core i9, 250 ms on a Quadro RTX 8000 and 370 ms through WhisperKit on an M1 Max. Snapdragon X Elite ran base in 519 ms in Balanced mode.](docs/benchmarks/whisper-decode.svg)

The Windows and Mac tests used different clips and settings. Compare models within a test.
The interview benchmark above uses identical audio across machines.

[Decode settings, memory measurements and Moonshine results](docs/benchmarks/README.md#reference-tests)

</details>

### Spoken language and translation

In the sidebar, expand **Language** and choose **Spoken language** to search by name. English is the default.
Choose a language to keep captions in it, or choose **Auto** on a multilingual Whisper model.
Auto shows the language it detects and waits for sustained speech before switching. English-only
models show English. Sunno remembers your preference when you return to a compatible model.

Choose **Translate to** to read completed phrases in another language. The first use downloads
a 638 MB translation model. Recognition and translation run on your device. Saved transcripts
keep the original words and timestamps alongside completed translations.


### Engine preview in 1.0.84

The model picker now includes Moonshine Tiny, Small and Medium Streaming for English,
plus Windows AI Speech where Windows reports support. These are opt-in experiments:
no speed or accuracy ranking has been assigned yet, and your existing model choice stays
unchanged. Windows manages its speech model download. Unsupported native engines are
disabled with an explanation, not silently replaced by a cloud recognizer.

Live audio is conditioned once as it arrives. Streaming engines keep decoder state and
receive only new samples, including any samples accumulated while a caption refresh was
skipped. Whisper still receives complete utterances for its existing two-pass decoding.
Slow decoders get fewer provisional refreshes. Pause, device changes and helper failures
reset stream state so old text cannot leak into a new capture session.

Moonshine and the native engine currently provide line-level captions, without Whisper's
word confidence, clarity scores or word-level recording navigation. Native engines do not
use Sunno's custom vocabulary hints. Recognition remains local after model setup.

Windows releases include separate x64 and native ARM64 packages. The ARM64 package runs
Whisper base and tiny through ONNX Runtime GenAI, and Zipformer and Kroko through sherpa-onnx.
Microphone capture, system audio, automatic speaker labels, recording, and the current UI
are included. Moonshine currently requires the x64 package on Windows. ARM Whisper provides
line-level captions without word confidence or clarity scores. The first observational benchmarks are recorded in
[bench/results](bench/results/README.md#2026-10-05-engine-preview-first-observational-pass).
They cover an i9-14900K desktop and M1 Max, not the older Intel or Snapdragon laptops.
The new engines remain opt-in; these limited measurements do not establish accent accuracy.

The expanded model picker is capped at three quarters of the sidebar, supports mouse-wheel
scrolling and shows the native slim scrollbar on hover. Unknown caption delays are labelled
explicitly. Windows model setup preserves the OS error and rechecks readiness after a
background installation, rather than caching an unavailable model until Sunno restarts.

### Appearance

Choose **System**, **Light** or **Dark** in Settings > Appearance.
System is the default and follows your Windows app appearance, including changes
made while Sunno is open. The choice is saved, and switching applies immediately
without restarting capture or reloading the speech model. Caption status colors
adapt to the selected appearance. Windows contrast themes take precedence.

### Everyday use

In **Settings > Updates**, choose **Check for updates** to look for newer stable releases
on GitHub. **Download update** shows progress and supports cancellation. **Install update**
opens Windows App Installer to complete the update. Settings and downloaded speech models
stay in place. Finish any recording first; updating closes Sunno and clears the live transcript.
Checks happen only when requested. No installer published on GitHub means there is no update
available through this button, even when newer source code or a local build exists.

Point it at a microphone and it writes down what people are saying, as they say it. Put it near
the table at dinner, beside you in a meeting, or pass a small mic to whoever is talking.

- **Captions as you speak.** Initial text appears while you are talking and is revised as each
  utterance ends. How quickly it arrives depends on the model and your machine.
- **Optional speaker labels.** Choose Automatic (Experimental) to show revisable speaker
  labels, or Off for just the words. Naming people is optional.
- **Caption both sides of a call.** Choose **Windows default (Input + Output)** in the audio picker
  to capture your microphone and PC playback in one transcript. Both follow your Windows defaults.
  If you record, the recording includes the same mix.
- **Handles accented speech well.** This was the whole reason for choosing Whisper large-v3 over
  faster alternatives. See [the engineering notes](docs/ENGINEERING.md#why-these-choices).
- **Shrinks to a strip** when you only want the words, and stays on top of whatever you are
  reading.
- **Runs without a graphics card.** Alongside the Whisper models there are two streaming ones,
  Zipformer and Kroko, built for machines with no GPU. Both are under 70 MB, offering a smaller
  download and an alternative to running Whisper on the processor.
- **Saves a conversation when you want one.** Press record and Sunno writes the audio and its
  transcript to your PC when you stop, with speaker labels and timestamps. Nothing is recorded
  unless you ask, the folder is not even created until the first save, and nothing is uploaded
  either way. See [Recording](#recording).
- Adjustable text size, always on top, and you can select and copy any part of the transcript.

Scroll up to read earlier captions without being pulled back down by new words. Scroll back
near the bottom, or select **Skip to current**, to resume following live captions. The subtle
floating button appears while you are reading above the latest captions. Finalizing text and
pauses in speech preserve your choice. The button scrolls smoothly for 0.2 to 1 second,
depending on the distance, and stops if you scroll yourself. Windows' animation setting is
respected. Clearing the transcript also resumes following.

<table>
<tr>
<td width="50%"><img alt="Sunno in compact mode, a small strip showing only the captions" src="docs/screenshot-compact.png"></td>
<td width="50%"><img alt="The speech model picker, listing seven models with their download size and expected delay" src="docs/screenshot-models.png"></td>
</tr>
<tr>
<td>Compact mode, for when you want the words and nothing else.</td>
<td>Pick a model. Each one shows its size and how far behind it will run on your PC.</td>
</tr>
</table>

## It runs on your PC. All of it.

This matters more than any feature.

Captioning apps usually stream your microphone to a company's servers. That means the
conversation at your dinner table, with your family in it, leaves your house. People who have not
thought about it will still feel it, and they are right to.

Sunno does the recognition on your own machine. No account, no sign in, no telemetry, no server
to send anything to. Once setup is done, turn off your Wi-Fi and it works exactly the same. The
people around you are not being uploaded anywhere, and you can tell them so honestly.

Sunno downloads speech models and, on a PC with an NVIDIA graphics card, the CUDA libraries
that card needs. It also contacts GitHub when you request an app update check or download.
Captioning works offline, and updates never send your audio or captions.

Two things get written to disk, and both are yours: a pinned speaker's name and voice
fingerprint, so Sunno recognises them next time, and any recording you deliberately make. Full
details in [PRIVACY.md](PRIVACY.md).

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

I would compare the same speech across models, microphones and computers: how quickly words appear, when they stop changing, and which words are wrong. Speaker tests need to catch both one person being split into several speakers and different people being combined.

I also want to test battery use and how tiring the captions are to follow. A fast model test is only one part of a comfortable conversation.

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

## Install

**Option A:**

<a href="https://get.microsoft.com/installer/download/9msv0v6jv8hk?referrer=appbadge&amp;cid=sunno-github"><picture><source media="(prefers-color-scheme: dark)" srcset="https://get.microsoft.com/images/en-us%20light.svg" width="200"><img alt="Get Sunno from the Microsoft Store" src="https://get.microsoft.com/images/en-us%20dark.svg" width="200"></picture></a>

**Option B: From source** - see [Building](#building) below.

On first run Sunno downloads a speech model. Whisper large-v3 is roughly 3 GB.
Zipformer and Kroko are each under 70 MB. On a PC with an NVIDIA graphics card it also fetches about 450 MB of
CUDA libraries, once, alongside the model. Those used to ship inside the installer, which
made it 828 MB larger for every PC including the ones that can never use them. Downloading
models and checking for app updates need an internet connection; captioning does not.

It runs on any modern PC: with an NVIDIA GPU captions appear almost
immediately once those libraries are in place, and without one you can either use your
processor with a Whisper model, which works
but lags further behind, or pick one of the streaming models built for exactly that case.
The app measures your machine and tells you what to expect before you commit to a download.

**Looking for Sunno on a Mac?** It is a separate app, in
[desigrit/sunno-macos](https://github.com/desigrit/sunno-macos), with its own download.

## Building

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

## Honest about what it cannot do

No captioning system is perfect, and anyone who tells you otherwise is selling something.

- **Microphone placement matters more than the model.** Moving from a distant tabletop mic to a
  close talking one is worth roughly twice the accuracy, which is more than any model change
  available. There is a table of measured numbers in
  [the engineering notes](docs/ENGINEERING.md#microphone-matters-more-than-the-model).
- **Speaker labels are experimental.** Choose Off or Automatic in Settings under Captions.
  Automatic shows provisional labels alongside the words and can correct them as more speech
  arrives, without confirmation prompts or delaying transcription. Short turns, similar voices,
  and overlapping speech can still be mislabelled. Off stops scheduling speaker inference and
  ignores any result still finishing in the background. New installations
  start with Off; updates preserve the previous Automatic behavior until you change it.
  Voice references are learned in memory during the session. Naming or saving people is optional.
- **Overlapping speech degrades badly.** When two people talk at once, single channel
  recognition of any kind struggles. Separation models fast enough for real time are not
  practical yet on this hardware.
- **Across a noisy room it will drop words.**

It is a tool for catching more of what is said, not a court transcript. Used that way, it is
genuinely useful.

## How it fits together

```
microphone ──► resample 16 kHz ──► Silero VAD ──► Whisper large-v3 ──► WebSocket ──► WinUI app
                                                   (CUDA, or CPU)
```

A Python backend does capture and recognition. A WinUI 3 desktop app displays the results and
talks to it over a local WebSocket. They are separate processes on purpose, so the display could
later move to a handheld screen while this PC keeps doing the work.

| Directory | Contents |
|---|---|
| `server/` | Python backend: capture, VAD, recognition, speaker labelling |
| `app/` | WinUI 3 desktop app |
| `ui/` | Browser client, for the phone or handheld route |
| `packaging/` | Icon generation, CUDA trimming, MSIX build |
| `docs/CONTEXT.md` | Project context and accumulated learnings, for picking this up cold |
| `docs/ENGINEERING.md` | Why each decision was made, with the measurements behind it |

## Licence

MIT. See [LICENSE](LICENSE) and [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

Sunno is free, and the source is public so you can read exactly what it does with your
microphone rather than taking my word for it. If you find something that contradicts
[PRIVACY.md](PRIVACY.md), that is a bug and I want to know about it.
