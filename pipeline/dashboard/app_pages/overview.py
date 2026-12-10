from datetime import datetime

import streamlit as st

from pipeline.dashboard import charts
from pipeline.dashboard.common import snapshot
from pipeline.dashboard.data import STAGE_NAMES, STAGES, message_vi, next_action

LEGEND = (":green-badge[:material/check_circle: Xong] :blue-badge[:material/sync: Đang chạy] "
          ":yellow-badge[:material/person: Chờ người] :orange-badge[:material/pause_circle: Chờ lệnh] "
          ":red-badge[:material/error: Lỗi] :gray-badge[:material/radio_button_unchecked: Chưa tới]")
ALERTS = {"success": st.success, "error": st.error, "warning": st.warning, "info": st.info}
ICONS = {"success": ":material/task_alt:", "error": ":material/error:", "warning": ":material/pending_actions:",
         "info": ":material/info:"}


def live() -> None:
    snap = snapshot()
    state, stop, cvat = snap["state"], snap["stop"], snap["cvat"]
    s = stop["settings"]
    stage = state["stage"]
    best = stop["best_round"]
    trained = stop["rounds_trained"]

    with st.container(horizontal=True, vertical_alignment="center"):
        st.title("Pipeline active learning", anchor=False, width="stretch")
        st.caption(f":material/schedule: Cập nhật {snap['read_at'][11:]}")

    with st.container(horizontal=True):
        st.metric(f"Round hiện tại (0 → {s['max_rounds'] - 1})", f"Round {state['round']}", border=True,
                  help=f"Round đánh số từ 0; stop.max_rounds = {s['max_rounds']} nên round cuối là {s['max_rounds'] - 1}")
        st.metric("Bước hiện tại", STAGE_NAMES.get(stage, stage), border=True)
        st.metric("Tiến độ round", f"{snap['round_progress']:.0%}", border=True,
                  help="Số bước đã xong trong 6 bước; bước review tính theo số ảnh QC đã chấp nhận")
        st.metric("mAP50-95 tốt nhất (val)", "—" if best is None else f"{stop['maps'][best]:.4f}", border=True,
                  help=None if best is None else f"Của round {best}")
        st.metric("Pool chưa gán nhãn", f"{stop['pool_left']:,}", border=True)

    left, right = st.columns([3, 2], gap="medium")
    with left, st.container(border=True, height="stretch"):
        st.subheader("Vòng lặp", anchor=False)
        st.markdown(LEGEND)
        st.echarts_chart(charts.loop_graph(snap), height=620, key="loop_graph",
                         alt=f"Vòng lặp đang ở round {state['round']}, bước {STAGE_NAMES.get(stage, stage)}")

    with right:
        action = next_action(snap)
        with st.container(border=True):
            st.subheader("Việc cần làm tiếp theo", anchor=False)
            ALERTS[action["kind"]](action["text"], title=action["title"], icon=ICONS[action["kind"]])
            if action["command"]:
                st.caption("Chạy trong PowerShell (đã bật .venv):")
                st.code(f'cd "{snap["root"]}"\n{action["command"]}', language="powershell")
            if state.get("last_error"):
                err = state["last_error"]
                retry = state.get("retry") or {}
                with st.expander("Chi tiết lỗi (thông báo gốc của chương trình)", icon=":material/bug_report:"):
                    st.code(err["error"], language=None, wrap_lines=True)
                    if retry.get("next_at"):
                        st.caption(f"Đã lỗi {retry['failures']} lần · `watch` thử lại lúc "
                                   f"{datetime.fromtimestamp(retry['next_at']):%H:%M:%S}")
            for request in snap["queued_requests"]:
                st.info(f"Yêu cầu `{request['kind']}` đang chờ áp dụng ({request['at']})", icon=":material/hourglass:")
            for request in state.get("request_errors") or []:
                st.warning(f"`{request['kind']}` bị từ chối ({request['at']}): {message_vi(request['error'])}")

        with st.container(border=True):
            st.subheader("Tiến độ", anchor=False)
            st.progress(min(trained / s["max_rounds"], 1.0),
                        text=f"Cả vòng lặp · {trained}/{s['max_rounds']} round đã train")
            if stage in STAGES:
                st.progress(snap["round_progress"],
                            text=f"Round {state['round']} · {STAGES.index(stage)}/{len(STAGES)} bước xong")
            if cvat and cvat["total"]:
                st.progress(cvat["accepted"] / cvat["total"],
                            text=f"CVAT · {cvat['accepted']}/{cvat['total']} ảnh QC chấp nhận")
                with st.container(horizontal=True):
                    st.badge(f"{cvat['in_review']} đang review", icon=":material/edit:", color="blue")
                    st.badge(f"{cvat['in_qc']} đang QC", icon=":material/fact_check:", color="violet")
                    st.badge(f"QC trả lại {cvat['returned']} lần", icon=":material/undo:", color="orange")

        with st.container(border=True):
            st.subheader("Điều kiện dừng", anchor=False)
            st.caption("Dừng ở điều kiện đầu tiên đạt. Chỉ tập val quyết định; tập test dùng 1 lần sau khi dừng.")
            st.progress(min(trained / s["max_rounds"], 1.0), text=f"Số round · {trained}/{s['max_rounds']}")
            st.progress(min(stop["plateau_streak"] / s["patience"], 1.0),
                        text=f"Chững lại · {stop['plateau_streak']}/{s['patience']} round liền tăng < {s['min_gain']}")
            if stop["budget"]:
                st.progress(min(stop["budget"] / max(stop["pool_left"], 1), 1.0),
                            text=f"Pool · còn {stop['pool_left']:,} ảnh, mỗi round cần {stop['budget']:,}")
            target = s["target_map50_95"]
            if target is not None and best is not None:
                st.progress(min(stop["maps"][best] / float(target), 1.0),
                            text=f"Mục tiêu · {stop['maps'][best]:.4f}/{target} mAP50-95 (val)")
            if stop["stopped"]:
                st.success(f"Dừng sau round {stop['stopped']['round']}: {message_vi(stop['stopped']['reason'])}")
            for test in snap["final_tests"]:
                st.metric(f"Final test ({test['run']}, round {test.get('round')})", f"{test['map50_95']:.4f}",
                          border=True, help="mAP50-95 trên tập test")


st.fragment(live, run_every=30 if st.session_state.get("auto_refresh") else None)()
