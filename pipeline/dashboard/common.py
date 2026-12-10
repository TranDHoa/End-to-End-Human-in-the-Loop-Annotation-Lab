"""Shared by the dashboard pages: which project folder is shown, and its cached snapshot."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import streamlit as st

from pipeline.dashboard.data import load_snapshot

REPO = Path(__file__).resolve().parents[2]


def default_root() -> str:
    """--root after `--` on the command line, else the current folder if it is a pipeline
    project (e.g. .work/pipeline_trial), else this repository."""
    if "--root" in sys.argv[:-1]:
        return str(Path(sys.argv[sys.argv.index("--root") + 1]).resolve())
    here = Path.cwd()
    if (here / "artifacts" / "pipeline").is_dir() or (here / "pipeline" / "config.yaml").is_file():
        return str(here)
    return str(REPO)


@st.cache_data(ttl=10, show_spinner="Đang đọc trạng thái pipeline...")
def cached_snapshot(root: str) -> dict[str, Any]:
    return load_snapshot(Path(root))


def snapshot() -> dict[str, Any]:
    return cached_snapshot(st.session_state["root"])
