"""Optional NVIDIA wheels live outside the app and are pinned to reviewed SHA-256 digests."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import urllib.request
import zipfile

from .assets import sha
from server.paths import data_dir


def download(spec, path, notify):
    if os.environ.get("SUNNO_BETA_OFFLINE") == "1":
        raise RuntimeError("Missing offline wheel for " + spec["name"])
    for attempt in range(3):
        try:
            with urllib.request.urlopen(spec["url"], timeout=150) as source, path.open("wb") as f:
                total = int(source.headers.get("Content-Length") or 0)
                last = -1
                while data := source.read(1024*1024):
                    f.write(data)
                    if f.tell() > 3 * 2**30:
                        raise ValueError("Unexpected download size.")
                    pc = f.tell() * 100 // total if total else 0
                    if pc != last:
                        notify(f"Downloading {spec['name']} · {pc}%")
                        last = pc
            if sha(path) != spec["sha256"]:
                raise ValueError("Invalid wheel checksum for " + spec["name"])
            return
        except (OSError, ValueError):
            if attempt == 2:
                raise


def unpack(path, root):
    files = {}
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            parts = PurePosixPath(info.filename).parts
            if info.is_dir() or not parts:
                continue
            if parts[0] not in ("nvidia", "tensorrt_libs", "tensorrt_bindings") and not parts[0].endswith(".dist-info"):
                continue
            if ".." in parts or "\\" in info.filename or ":" in info.filename:
                raise ValueError("Unsafe wheel path.")
            out = root.joinpath(*parts)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
            with z.open(info) as src, tmp.open("wb") as dest:
                shutil.copyfileobj(src, dest, 1024*1024)
            tmp.replace(out)
            files[info.filename] = info.file_size
    if not any(item.lower().endswith((".pyd", ".dll")) for item in files):
        raise ValueError("No native libraries in " + path.name)
    return files


def ready(root, marker):
    try:
        files = json.loads(marker.read_bytes())
        return files and all((root/name).stat().st_size == length for name, length in files.items())
    except (ValueError, OSError, AttributeError):
        return False


def hydrate(method, notify):
    manifest = Path(__file__).with_name("wheels.json").read_bytes()
    root = data_dir() / "runtime" / hashlib.sha256(manifest).hexdigest()[:12]
    root.mkdir(parents=True, exist_ok=True)
    offline = Path(os.environ["SUNNO_BETA_BUNDLE"]) / "wheels" if os.getenv("SUNNO_BETA_BUNDLE") else None
    for spec in json.loads(manifest):
        if spec["name"].startswith("tensorrt") and not method.get("trt"):
            continue
        marker = root / (spec["sha256"] + ".json")
        if ready(root, marker):
            continue
        name = spec["url"].split("/")[-1]
        notify("Checking " + spec["name"])
        with tempfile.TemporaryDirectory(dir=root) as temp:
            if offline and (offline/name).is_file():
                path = offline/name
                if sha(path) != spec["sha256"]:
                    raise ValueError("Damaged offline wheel for " + spec["name"])
            else:
                path = Path(temp) / name
                download(spec, path, notify)
            notify("Preparing " + spec["name"])
            files = unpack(path, root)
            seal = Path(temp)/"ready.json"
            seal.write_text(json.dumps(files), encoding="utf8")
            seal.replace(marker)
    return root
