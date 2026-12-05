"""Root entry point for Streamlit Community Cloud (share.streamlit.io)."""

import os
from pathlib import Path
import runpy
import sys

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = str(ROOT_DIR / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


def _refresh_scichain_modules_if_changed() -> bool:
    """Evict cached scichain.* modules when source files change (e.g. Streamlit Cloud git pull)."""
    pkg_dir = ROOT_DIR / "src" / "scichain"
    snapshot = {
        str(p): p.stat().st_mtime_ns
        for p in sorted(pkg_dir.rglob("*.py"))
    }
    prev = getattr(sys, "_scichain_mtime_snapshot", None)
    if prev != snapshot:
        for mod_name in [k for k in list(sys.modules) if k == "scichain" or k.startswith("scichain.")]:
            sys.modules.pop(mod_name, None)
        try:
            import streamlit as st

            st.cache_resource.clear()
        except Exception:
            pass
        sys._scichain_mtime_snapshot = snapshot  # type: ignore[attr-defined]
        return True
    return False


_refresh_scichain_modules_if_changed()

if os.environ.get("_SCICHAIN_SKIP_AUTORUN") != "1":
    runpy.run_path(str(ROOT_DIR / "src" / "scichain" / "app.py"), run_name="__main__")
