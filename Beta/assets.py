"""Only the public model files named in the pinned manifest cross the network."""
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

from server.paths import data_dir

CATALOG = json.loads(Path(__file__).with_name("models.json").read_text(encoding="utf8"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ensure(key, notify):
    spec = CATALOG[key]
    root = data_dir() / "models" / key
    if os.getenv("SUNNO_BETA_BUNDLE"):
        local = Path(os.environ["SUNNO_BETA_BUNDLE"]) / "models" / key
        if local.is_dir():
            root = local
    total = sum(n for n, _ in spec["files"].values())
    completed = 0
    last = -1
    for relative, (size, expected) in spec["files"].items():
        target = root / relative
        if target.is_file() and target.stat().st_size == size and sha(target) == expected:
            completed += size
            continue
        if os.environ.get("SUNNO_BETA_OFFLINE") == "1":
            raise RuntimeError(f"Missing or damaged {key} asset: {relative}")
        target.parent.mkdir(exist_ok=True, parents=True)
        url = f'https://huggingface.co/{spec["repo"]}/resolve/{spec["revision"]}/{relative}'
        tmp = target.with_name(target.name+".partial")
        for attempt in range(3):
            try:
                count = 0
                with urllib.request.urlopen(url, timeout=120) as stream, tmp.open("wb") as out:
                    while chunk := stream.read(1024*1024):
                        count += len(chunk)
                        if count > size:
                            raise ValueError("Model size exceeded")
                        out.write(chunk)
                        pc = int((completed + count)*100/total)
                        if pc != last:
                            notify(f"Downloading {key} · {pc}%")
                            last = pc
                if count != size or sha(tmp) != expected:
                    raise ValueError(f"Checksum failed for {relative}")
                tmp.replace(target)
                completed += size
                break
            except (OSError, ValueError) as exc:
                if attempt == 2:
                    raise RuntimeError(f"Unable to prepare {key}. Check your connection and retry. {exc}") from exc
                time.sleep(2**attempt)
    return root
