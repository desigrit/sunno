"""Private, portable interview samples. No extraction, playback, network or source filenames in reports."""
from __future__ import annotations

import hashlib
import io
import json
import re
import wave
import zipfile
from pathlib import Path

import numpy as np

from .engines import words


def read_set(location, suite):
    source = Path(location)
    if not source.exists():
        raise ValueError("Select the interview ZIP or its unzipped folder again.")
    archive = None
    if source.is_dir():
        def get(name, limit):
            path = source / name
            if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
                raise ValueError(f"Invalid or missing interview file {name}.")
            return path.read_bytes()
    else:
        archive = zipfile.ZipFile(source)
        prefixes = [s[:-len("interviews.json")] for s in archive.namelist()
                    if s == "interviews.json" or s.endswith("/interviews.json")]
        if len(prefixes) != 1:
            archive.close()
            raise ValueError("Select a ZIP containing one interviews.json file.")

        def get(name, limit):
            member = archive.getinfo(prefixes[0] + name)
            if member.file_size > limit:
                raise ValueError("The selected interview file is too large.")
            return archive.read(member)

    try:
        manifest = json.loads(get("interviews.json", 512_000))
        entries = manifest["clips"]
        if manifest["format"] != 1 or not 1 <= len(entries) <= 48:
            raise ValueError("Choose a compatible Sunno interview set.")
        clips = []
        seen = set()
        for entry in (entries[:6] if suite == "quick" else entries):
            uid = entry["id"]
            if uid in seen or not re.fullmatch(r"clip-[0-9]{2,3}", uid):
                raise ValueError("Invalid or duplicate interview clip number.")
            seen.add(uid)
            group = entry["source"]
            if group not in ("Microphone", "Remote", "Exchange"):
                raise ValueError("Unknown interview channel.")
            ref = get(uid + ".txt", 8192).decode("utf-8-sig").strip()
            if not 1 <= len(words(ref)) <= 400:
                raise ValueError(f"Check the reference for {uid}.")
            with wave.open(io.BytesIO(get(uid + ".wav", 1_520_000))) as f:
                if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, 16000):
                    raise ValueError("Interview audio must be 16 kHz mono, 16-bit PCM.")
                samples = f.readframes(f.getnframes())
                if len(samples) != f.getnframes() * 2:
                    raise ValueError(f"Audio is incomplete in {uid}.")
                pcm = np.frombuffer(samples, dtype="<i2").astype(np.float32) / 32768
            if len(pcm) < 4800:
                raise ValueError(f"Interview clip {uid} is too short.")
            ends = entry.get("ends_ms") or []
            if (hashlib.sha256(ref.encode()).hexdigest() != entry.get("reference_sha256")
                    or len(ends) != len(words(ref)) or not all(isinstance(t, int) for t in ends)
                    or ends != sorted(ends) or min(ends) < 0 or max(ends) > len(pcm) / 16):
                ends = []
            # Match the built-in onset convention. Source audio already has extra room at both edges.
            frames = pcm[:len(pcm)//320*320].reshape(-1, 320)
            power = np.sqrt(np.mean(frames**2, axis=1))
            active = np.flatnonzero(power >= max(0.001, np.percentile(power, 95) * .08))
            if not len(active):
                raise ValueError(f"No speech energy found in {uid}.")
            pcm = pcm[active[0]*320:(active[-1]+1)*320]
            ends = [t - 20 * int(active[0]) for t in ends]
            clips.append(dict(name=uid, group=group, accent="Interviews", reference=ref, pcm=pcm, ends=ends))
        if suite == "endurance":
            # Force sustained pressure on the streaming and review queues with short gaps.
            for i in range(0, len(clips), 6):
                parts = clips[i:min(i+6, len(entries))]
                pcm = np.concatenate([x for p in parts for x in (p["pcm"], np.zeros(3840, np.float32))])
                clips.append(dict(name=f"Continuous block {i//6+1}", group="Continuous",
                                  accent="Interviews", reference=" ".join(p["reference"] for p in parts),
                                  pcm=pcm, ends=[]))
        return clips, manifest.get("reviewed") is True
    finally:
        if archive is not None:
            archive.close()
