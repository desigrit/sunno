"""Isolate CUDA DLL lookup from the installed copy of Sunno."""
import os
from pathlib import Path
import sys

_handles = []


def prepare(method, notify):
    if method["engine"] == "zip" and not method.get("review"):
        return
    site = Path(sys.prefix) / "Lib/site-packages"
    roots = [site]
    if (site / "sunno-beta.json").is_file():
        from .dependencies import hydrate
        roots.insert(0, hydrate(method, notify))
    for root in roots:
        if root != site and str(root) not in sys.path:
            sys.path.insert(0, str(root))
        dirs = [*sorted((root/"nvidia").glob("*/bin")), root/"tensorrt_libs"]
        for directory in dirs:
            if directory.is_dir() and sys.platform == "win32":
                _handles.append(os.add_dll_directory(str(directory)))
                os.environ["PATH"] = str(directory) + os.pathsep + os.environ.get("PATH", "")
