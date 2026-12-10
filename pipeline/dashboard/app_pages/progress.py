import pandas as pd
import streamlit as st

from pipeline.dashboard import charts
from pipeline.dashboard.common import snapshot
from pipeline.dashboard.data import STAGE_NAMES, step_summary

st.title("Tiến trình theo thời gian", anchor=False)
snap = snapshot()

with st.container(border=True):
    st.markdown("**Các round theo thời gian**")
    st.caption("Mỗi thanh là một bước: từ lúc bước trước xong tới lúc bước này xong. Thời gian gồm cả chờ người "
               "(review, QC, approve) và chờ GPU Kaggle. Kéo thanh trượt bên dưới để phóng to.")
    option = charts.timeline(snap)
    if option:
        st.echarts_chart(option, height=140 + 60 * (int(snap["state"]["round"]) + 1), key="timeline",
                         alt="Thời gian từng bước của mỗi round")
    else:
        st.info("Chưa có bước nào xong.")

rows = snap["history"]
if rows:
    frame = pd.DataFrame([{"Round": r["round"], "Bước": STAGE_NAMES.get(r["stage"], r["stage"]),
                           "Xong lúc": r["end"], "Mất (phút)": r["minutes"],
                           "Chi tiết": step_summary(r["stage"], r["details"])} for r in rows])
    with st.container(border=True):
        st.markdown("**Thời gian trung bình mỗi bước**")
        mean = frame.dropna(subset=["Mất (phút)"]).groupby("Bước", sort=False)["Mất (phút)"].agg(["mean", "max", "count"])
        st.dataframe(mean.rename(columns={"mean": "Trung bình (phút)", "max": "Lâu nhất (phút)", "count": "Số lần"}),
                     alt="Bước nào tốn thời gian nhất", column_config={
                         "Trung bình (phút)": st.column_config.NumberColumn(format="%.1f")})
    with st.container(border=True):
        st.markdown("**Lịch sử từng bước**")
        st.dataframe(frame.iloc[::-1], hide_index=True, alt="Lịch sử các bước pipeline, mới nhất ở trên",
                     column_config={"Xong lúc": st.column_config.DatetimeColumn(format="DD/MM HH:mm:ss"),
                                    "Chi tiết": st.column_config.TextColumn(width="large")})

timings = [{"Round": str(info["round"]), **info["kernel"]["timings_seconds"]}
           for info in snap["rounds"] if (info["kernel"] or {}).get("timings_seconds")]
if timings:
    gpu = pd.DataFrame(timings).fillna(0)
    names = {"train_main": "Train YOLO26n", "train_aux": "Train RT-DETR-L", "predict_main": "Dự đoán YOLO26n",
             "predict_aux": "Dự đoán RT-DETR-L", "mine_and_old_model": "Chọn ảnh + model cũ"}
    gpu = gpu.rename(columns=names)
    with st.container(border=True):
        st.markdown("**Thời gian GPU trên Kaggle (giây)**")
        st.caption("Chỉ phần GPU thật sự tính toán; không gồm thời gian chờ GPU, khởi động máy, tải lên/tải về.")
        st.echarts_chart(charts.stacked_bars(gpu, "Round", list(gpu.columns[1:]), "giây", "%.1f giây"),
                         key="gpu_time", alt="Thời gian GPU mỗi round, phần lớn là train")
