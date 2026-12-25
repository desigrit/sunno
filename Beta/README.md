# Sunno Beta for Windows

Extract the entire folder and start **Sunno Beta.exe**. This portable English captioning app runs separately from Sunno. Windows x64 and a recent NVIDIA driver are recommended. Use Zipformer on the CPU if you do not have an NVIDIA GPU.

## Listen

Pick a method, choose System audio, Microphone or Both and press Start. Pause releases the audio source and keeps the speech model ready. Scroll up to read earlier sentences. Skip to current resumes following the speaker. Live captions stay in memory.

## Compare

Choose the built-in speech set or use a Sunno interview ZIP. A file named `Sunno Interviews.zip` beside the executable is selected automatically. No playback or microphone is required. Quick samples the set. Full includes every interview. Endurance adds continuous speech blocks. Repeat runs the methods in reverse order to help separate differences between methods from changes in system load.

Each method gets its own process, warm-up and real-time replay. A failed method is listed in the report. You can stop early and keep completed runs. Select Open report to inspect captions, edits, speech-end coverage, lag, load time and board power. Reports contain text from the clips. Keep private reports with your recordings.

- The first caption measures how soon text appears. Check how quickly the first matching word appears, too.
- Word lag measures how long correctly matched words take to stay on screen. Compare the aligned word counts, the slowest 5% and coverage at the end of speech.
- For unreviewed interviews, differences from the draft need human review. The system that drafted the text may have an advantage.
- Power and VRAM readings cover the NVIDIA board during replay. Other programs can affect them.

## Engines

Whisper large-v3 is the reference. Turbo and Distil use shorter decoders. Rolling tries to reuse a stable prefix and uses the complete phrase for final captions. INT8 changes the weight precision. TensorRT compiles the Turbo audio encoder locally and uses CTranslate2 for the words.

Parakeet Live and Nemotron Live retain their model state between chunks, consuming new audio once. Parakeet TDT decodes complete phrases. The paired methods use the second model to review completed phrases while streaming continues. Zipformer uses the CPU.

## Inspect the bottleneck

For a separate, unpaced stage breakdown, run `python\python.exe -B -m Beta.profile_whisper control --interviews "C:\Samples\Sunno Interviews.zip" --out stages.json` from the engine folder. This times the first provisional pass and all final phrases with a warm model, including the encoder, text generation and word timing calls. It stores durations and counts without speech or caption text. Choose control, turbo, distil, int8 or trt.

## Files

Models and NVIDIA libraries download on demand over HTTPS and are checked against pinned SHA-256 digests. Leave 22 GB free for all methods. The private offline kit includes the files in the Offline folder. The first TensorRT build can take several minutes. Keep the app open while it prepares.

The cache, compiled engines and reports are in `%LOCALAPPDATA%\Sunno Beta`. Audio and transcripts stay on the PC. See `engine/Beta/Corpus/LICENSE.md` for speech credits, `engine/Beta/models.json` for exact Hugging Face repositories and revisions, and the package license files in `engine/python/Lib/site-packages`. NVIDIA models and libraries retain their respective licenses.

## Reproduce the tests

From the engine folder in an extracted release, run `python\python.exe -B -m Beta.run --suite full --methods control,distil,eou-whisper --interviews "C:\Samples\Sunno Interviews.zip"`. Omit methods for the whole registry. Omit interviews for built-in clips. Add `--repeat` for the reverse pass. From the source repository, use Python 3.12 x64, .NET SDK 9 and `python Beta/package.py dist/app` to create a new portable ZIP. Use a new output folder for each build.
