"""Root entry point for Streamlit Community Cloud (share.streamlit.io)."""

from pathlib import Path
import runpy
import sys

SRC_DIR = str(Path(__file__).resolve().parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

runpy.run_path(str(Path(__file__).resolve().parent / "src" / "scichain" / "app.py"), run_name="__main__")
