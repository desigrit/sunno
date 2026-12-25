"""Sunno Beta. The live client and benchmark use the same registry and caption pipeline."""
import os
from pathlib import Path

os.environ.setdefault("Sunno_DATA_DIR", str(Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Sunno Beta"))

# Command-line reports use the same verified offline payload as the desktop app.
if Path(__file__).resolve().parent.parent.name == "engine":
    bundle = Path(__file__).resolve().parents[2] / "Offline"
    if bundle.is_dir():
        os.environ.setdefault("SUNNO_BETA_BUNDLE", str(bundle))
        os.environ.setdefault("SUNNO_BETA_OFFLINE", "1")
