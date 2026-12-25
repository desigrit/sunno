"""Build a public x64 portable kit from an explicit list. No personal data or GPU weights."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
VERSION = (HERE / "version.txt").read_text().strip()
PYTHON = "python-3.12.10-embed-amd64.zip"
PYTHON_HASH = "4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stage(dest, cache):
    if sys.version_info[:2] != (3, 12) or sys.platform != "win32":
        raise SystemExit("Build with Windows x64 Python 3.12")
    dest.mkdir(parents=True)
    cache.mkdir(exist_ok=True, parents=True)
    subprocess.run(["dotnet", "publish", str(HERE / "Desktop"), "-c", "Release", "-r", "win-x64",
                    "--self-contained", "true", "-p:DebugType=None", "-o", str(dest)], check=True)
    engine = dest / "engine"
    runtime = engine / "python"
    site = runtime / "Lib/site-packages"
    site.mkdir(parents=True)
    archive = cache / PYTHON
    if not archive.exists():
        urllib.request.urlretrieve("https://www.python.org/ftp/python/3.12.10/" + PYTHON, archive)
    if sha(archive) != PYTHON_HASH:
        raise ValueError("Embedded Python checksum failed")
    with zipfile.ZipFile(archive) as z:
        z.extractall(runtime)
    (runtime / "python312._pth").write_text("python312.zip\n.\nLib\\site-packages\n..\nimport site\n", encoding="ascii")
    subprocess.run([sys.executable, "-m", "pip", "install", "--only-binary=:all:", "--no-compile",
                    "--no-deps", "--disable-pip-version-check", "-r", str(HERE / "requirements.txt"),
                    "--target", str(site)], check=True)
    (site / "sunno-beta.json").write_text(json.dumps(dict(version=VERSION)))
    for source in [REPO/"server", HERE]:
        target = engine/source.name
        target.mkdir(exist_ok=True)
        for path in source.iterdir():
            if path.suffix in (".py", ".json") and path.name not in ("package.py", "tests.py"):
                shutil.copy2(path, target)
    corpus = engine / "Beta/Corpus"
    corpus.mkdir()
    names = ["clips.json", "ends.json", "LICENSE.md"]
    names += [c["file"] for c in json.loads((HERE/"Corpus/clips.json").read_bytes())]
    for name in names:
        if Path(name).name != name:
            raise ValueError("Unexpected clip path")
        shutil.copy2(HERE/"Corpus"/name, corpus)
    for name in ["requirements.txt", "version.txt"]:
        shutil.copy2(HERE/name, engine/"Beta")
    shutil.copy2(REPO/"LICENSE", dest)
    shutil.copy2(HERE/"README.md", dest/"Read me.md")
    subprocess.run([str(runtime/"python.exe"), "-B", "-c",
                    "from Beta.engines import METHODS, VERSION; from server import capture, capture_worker; "
                    "from Beta import run, transducers, zipformer; import av, sherpa_onnx, faster_whisper; "
                    "assert len(METHODS)==17"], cwd=engine, check=True)


def pack(dest):
    archive = dest.parent / f"Sunno-Beta-{VERSION}-windows-x64.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for path in sorted(dest.rglob("*")):
            if path.is_file():
                z.write(path, Path("Sunno Beta") / path.relative_to(dest))
    (archive.parent / "SHA256SUMS").write_text(f"{sha(archive)}  {archive.name}\n", encoding="ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    dest = args.destination.resolve()
    stage(dest, args.cache or dest.parent/"cache")
    pack(dest)
