"""Sunno Beta. The live client and benchmark use the same registry and caption pipeline."""
import os
from pathlib import Path

os.environ.setdefault("Sunno_DATA_DIR", str(Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Sunno Beta"))
