import pandas as pd
import streamlit as st

from pipeline.dashboard import charts
from pipeline.dashboard.common import snapshot
from pipeline.dashboard.data import class_vi

st.title("Model qua các round", anchor=False)
snap = snapshot()
stop = snap["stop"]
trained = [info for info in snap["rounds"] if info["main"]]
if not trained:
    st.info("Chưa có round nào train xong.")
    st.stop()

best = stop["best_round"]
last = trained[-1]
gain = stop["gains"].get(last["round"])
with st.container(horizontal=True):
    st.metric(f"mAP50-95 (val) round {last['round']}", f"{last['main']['map50_95']:.4f}",
              None if gain is None else round(gain, 4), border=True,
              delta_description=None if gain is None else "so với round trước")
    st.metric("Round tốt nhất", "—" if best is None else f"Round {best}", border=True,
              help="Round có mAP50-95 trên tập val cao nhất; round sau thắng khi bằng điểm. Round mới bắt đầu từ checkpoint này "
                   "(training.init_from = best).")
    st.metric("mAP50 round mới nhất", f"{last['main']['map50']:.4f}", border=True)
    st.metric("Ảnh train round mới nhất", f"{last['main'].get('training_images', 0):,}", border=True)
    for test in snap["final_tests"]:
        st.metric(f"Final test ({test['run']})", f"{test['map50_95']:.4f}", border=True,
                  help=f"Model round {test.get('round')} trên tập test, đo một lần sau khi dừng")

maps = pd.DataFrame([{"round": str(i["round"]), "YOLO26n": i["main"]["map50_95"],
                      "RT-DETR-L": (i["aux"] or {}).get("map50_95")} for i in trained])
left, right = st.columns(2)
with left, st.container(border=True):
    st.markdown("**mAP50-95 (val) mỗi round**")
    st.caption("YOLO26n là model được chọn; RT-DETR-L chỉ dùng để so bất đồng khi chọn ảnh khó.")
    st.echarts_chart(charts.map_per_round(maps, best), key="map_rounds",
                     alt=f"mAP50-95 trên tập val qua các round, tốt nhất ở round {best}")
with right, st.container(border=True):
    st.markdown("**Mỗi round tăng bao nhiêu**")
    st.caption(f"Dưới đường ngưỡng {stop['settings']['patience']} round liên tiếp thì vòng lặp dừng.")
    gains = pd.DataFrame([{"round": str(r), "gain": g} for r, g in sorted(stop["gains"].items())])
    if gains.empty:
        st.info("Cần ít nhất 2 round để so.")
    else:
        st.echarts_chart(charts.gain_bars(gains, float(stop["settings"]["min_gain"])), key="gains",
                         alt="Mức tăng mAP50-95 mỗi round so với ngưỡng dừng")

left, right = st.columns(2)
with left, st.container(border=True):
    st.markdown("**AP50-95 từng lớp (YOLO26n)**")
    per_class = pd.DataFrame([{"round": str(i["round"]), "class": class_vi(c["name"]), "ap": round(c["ap50_95"] or 0, 3)}
                              for i in trained for c in i["main"].get("per_class", {}).values()])
    if not per_class.empty:
        st.echarts_chart(charts.class_heatmap(per_class), height=80 + 40 * per_class["class"].nunique(),
                         key="per_class", alt="AP50-95 từng lớp qua các round, lớp nào còn yếu")
with right, st.container(border=True):
    st.markdown("**mAP50-95 (val) theo epoch**")
    option = charts.epoch_curves({i["round"]: i["main"]["epoch_curve"] for i in trained})
    if option:
        st.echarts_chart(option, key="epochs", alt="Đường học của YOLO26n trong từng round")

with st.container(border=True):
    st.markdown("**Bảng số liệu**")
    table = pd.DataFrame([{
        "Round": i["round"],
        "mAP50-95 (val)": i["main"]["map50_95"],
        "Tăng": stop["gains"].get(i["round"]),
        "mAP50": i["main"]["map50"],
        "Độ chính xác (precision)": i["main"]["precision"],
        "Độ phủ (recall)": i["main"]["recall"],
        "RT-DETR-L mAP50-95": (i["aux"] or {}).get("map50_95"),
        "Ảnh train": i["main"].get("training_images"),
        "Các round dữ liệu": ", ".join(map(str, i["main"].get("training_rounds", []))),
        "Epoch": i["main"].get("epochs"),
        "Bắt đầu từ": ((i["kernel"] or {}).get("config") or {}).get("start_from_round", "—"),
        "Trọng số đầu vào": i["main"].get("weights"),
        "Train (giây)": i["main"].get("train_seconds"),
    } for i in trained])
    table["Bắt đầu từ"] = table["Bắt đầu từ"].map(lambda r: "pretrained" if r is None else
                                                  (r if r == "—" else f"round {r}"))
    st.dataframe(table, hide_index=True, alt="Số liệu model từng round",
                 column_config={c: st.column_config.NumberColumn(format="%.4f") for c in
                                ("mAP50-95 (val)", "Tăng", "mAP50", "Độ chính xác (precision)", "Độ phủ (recall)", "RT-DETR-L mAP50-95")})
