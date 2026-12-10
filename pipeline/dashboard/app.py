"""Dashboard of the active-learning loop: read-only, on the lead's machine.

Desktop: double-click pipeline/dashboard/open_dashboard.bat (or its Desktop shortcut); it
starts the server and opens the dashboard in its own maximised window.
By hand:
    streamlit run pipeline/dashboard/app.py                           # this repository
    streamlit run pipeline/dashboard/app.py -- --root .work/pipeline_trial

.streamlit/config.toml next to this file binds it to 127.0.0.1: the pages show data paths
and internal numbers, so they stay off the LAN and the Cloudflare tunnel.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import streamlit as st  # noqa: E402

from pipeline.dashboard.common import default_root  # noqa: E402

st.set_page_config(page_title="Pipeline active learning", page_icon=":material/autorenew:", layout="wide")

if "root" not in st.session_state:
    st.session_state["root"] = default_root()

pages = Path(__file__).parent / "app_pages"
page = st.navigation([
    st.Page(pages / "overview.py", title="Tổng quan", icon=":material/autorenew:", default=True),
    st.Page(pages / "progress.py", title="Tiến trình", icon=":material/timeline:"),
    st.Page(pages / "models.py", title="Model", icon=":material/monitoring:"),
    st.Page(pages / "data_flow.py", title="Dữ liệu", icon=":material/account_tree:"),
    st.Page(pages / "guide.py", title="Hướng dẫn", icon=":material/help:"),
], position="top")

with st.container(horizontal=True, vertical_alignment="center"):
    project = Path(st.session_state["root"])
    st.caption(f":material/folder_open: {project.name} · `{project}`", width="stretch")
    st.toggle("Tự làm mới (30 giây)", key="auto_refresh", value=False,
              help="Trang Tổng quan tự đọc lại trạng thái mỗi 30 giây")
    if st.button("Đọc lại", icon=":material/refresh:", type="tertiary"):
        st.cache_data.clear()
    with st.popover("Thư mục", icon=":material/settings:"):
        st.text_input("Thư mục pipeline", key="root",
                      help="Thư mục có pipeline/config.yaml và artifacts/pipeline/state.json. "
                           "Bản thử: .work\\pipeline_trial trong repo.")
        st.caption("UI chỉ đọc. Approve, run, watch vẫn chạy bằng lệnh.")

if not (Path(st.session_state["root"]) / "pipeline" / "config.yaml").is_file():
    st.error(f"Không thấy pipeline/config.yaml trong {st.session_state['root']}. Sửa ở nút Thư mục phía trên.",
             title="Sai thư mục")
    st.stop()

page.run()
