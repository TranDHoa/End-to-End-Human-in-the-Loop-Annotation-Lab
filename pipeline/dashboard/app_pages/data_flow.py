import pandas as pd
import streamlit as st

from pipeline.dashboard import charts
from pipeline.dashboard.common import snapshot
from pipeline.dashboard.data import EDIT_NAMES, SPLIT_VI, class_vi, context_vi

st.title("Dữ liệu và luồng dữ liệu", anchor=False)
snap = snapshot()
rounds, split, pool = snap["rounds"], snap["split"], snap["pool"]
labeled = sum(r["images"] for r in split["rounds"])

with st.container(horizontal=True):
    st.metric("Ảnh đã gán nhãn (các round)", f"{labeled:,}", border=True)
    st.metric("Pool chưa gán nhãn", f"{pool['unlabeled']:,}", border=True,
              help=f"Trên tổng {pool['pool_total']:,} ảnh pool")
    st.metric("Round đã release", f"{len(split['rounds'])}", border=True,
              help="Mỗi round release là một tag Git al-round-NN, dữ liệu nằm trên DVC")
    st.metric("Tổng ảnh trong manifest", f"{pool['manifest_rows']:,}", border=True,
              help="Mọi ảnh dự án quản lý: seed, val, test, pool và các round")

with st.container(border=True):
    st.markdown("**Luồng ảnh của một round**")
    st.caption("Pool được 2 model chấm điểm → chọn ảnh khó + một ít ảnh ngẫu nhiên để kiểm soát → máy gán nhãn → "
               "reviewer sửa, QC kiểm → lead approve → vào tập train của round đó. Ảnh không chọn quay lại pool.")
    choice = st.segmented_control("Round", [i["round"] for i in rounds], default=rounds[-1]["round"],
                                  required=True, format_func=lambda n: f"Round {n}", key="flow_round")
    info = next(i for i in rounds if i["round"] == choice)
    option = charts.round_sankey(info)
    if option:
        st.echarts_chart(option, height=380, key="sankey", alt=f"Luồng ảnh của round {choice}")
    else:
        st.info("Round này chưa có dữ liệu.")

left, right = st.columns(2)
with left, st.container(border=True):
    st.markdown("**Người sửa nhãn máy bao nhiêu**")
    st.caption("Số box mỗi round. Phần \"Giữ nguyên\" tăng dần nghĩa là máy gán nhãn ngày càng đúng.")
    edits = charts.edits_frame(rounds)
    if edits.empty:
        st.info("Chưa round nào export.")
    else:
        machine = edits[[c for c in EDIT_NAMES.values() if c != "Người thêm"]].sum(axis=1)
        edits_shown = edits.assign(**{"Máy đúng (%)": (100 * edits["Giữ nguyên"] / machine.where(machine > 0)).round(1)})
        st.echarts_chart(charts.stacked_bars(edits, "round", list(EDIT_NAMES.values()), "box"), key="edits",
                         alt="Box của máy được giữ, sửa hay xoá, và box người thêm, mỗi round")
        st.dataframe(edits_shown, hide_index=True, alt="Số box theo cách người sửa, mỗi round")
with right, st.container(border=True):
    st.markdown("**Số đối tượng theo lớp trong tập train**")
    instances = pd.DataFrame([{"round": str(r["round"]), **{class_vi(k): v for k, v in r.get("instances", {}).items()}} for r in split["rounds"]]).fillna(0)
    if instances.empty:
        st.info("Chưa round nào release.")
    else:
        st.echarts_chart(charts.stacked_bars(instances, "round", list(instances.columns[1:]), "đối tượng"),
                         key="instances", alt="Số đối tượng mỗi lớp được thêm vào tập train mỗi round")

mined = [i for i in rounds if i["mining"]]
if mined:
    with st.container(border=True):
        st.markdown("**Vì sao chọn những ảnh này**")
        pick = st.segmented_control("Round được chọn", [i["round"] for i in mined], default=mined[-1]["round"],
                                    required=True, format_func=lambda n: f"Round {n}", key="mining_round")
        info = next(i for i in mined if i["round"] == pick)
        report = info["mining"]
        unseen = report.get("unseen_data", {})
        with st.container(horizontal=True):
            st.metric("Ảnh được chấm", f"{report['candidates']:,}", border=True)
            st.metric("Được chọn", f"{report['selected']:,}", border=True,
                      help=f"{report['hard']} ảnh khó, {report['control_random']} ảnh ngẫu nhiên để kiểm soát")
            st.metric("Ảnh 2 model bất đồng", f"{unseen.get('images_where_models_disagree', 0):.0%}", border=True)
            st.metric("Box lệch lớp giữa 2 model", f"{unseen.get('class_mismatches', 0):,}", border=True)
        a, b = st.columns(2)
        with a:
            option = charts.score_scatter(info["scores"])
            if option:
                st.echarts_chart(option, key="scores", alt="Ảnh được chọn là ảnh 2 model bất đồng và không chắc nhất")
        with b:
            contexts = pd.DataFrame([{"Bối cảnh": context_vi(k), "Ảnh": v["images"], "Bất đồng TB": v["mean_disagreement"],
                                      "Không chắc TB": v["mean_uncertainty"]}
                                     for k, v in unseen.get("by_context", {}).items()])
            if not contexts.empty:
                st.dataframe(contexts, hide_index=True, alt="Bối cảnh nào khó với model")
        weights = report['config']['weights']
        st.caption(f"Điểm chọn = {weights.get('disagreement', 0):.0%} độ bất đồng giữa 2 model + "
                   f"{weights.get('uncertainty', 0):.0%} độ không chắc; tối đa {report['config']['context_cap']:.0%} "
                   "ảnh cùng một bối cảnh.")

with st.container(border=True):
    st.markdown("**Phiên bản dữ liệu**")
    versions = pd.DataFrame([{
        "Round": i["round"],
        "CVAT task": (i["done"].get("cvat_import") or {}).get("cvat_task_id"),
        "Ảnh review": (i["done"].get("review_qc") or {}).get("images_accepted"),
        "QC trả lại": (i["done"].get("review_qc") or {}).get("returned_by_qc"),
        "Tag Git": (i["done"].get("release") or {}).get("tag"),
        "Release lúc": (i["done"].get("release") or {}).get("at"),
        "Nguồn": SPLIT_VI.get((i["released"] or {}).get("source_split"), (i["released"] or {}).get("source_split")),
    } for i in rounds])
    st.dataframe(versions, hide_index=True, alt="Mỗi round: task CVAT, review, tag dữ liệu")
