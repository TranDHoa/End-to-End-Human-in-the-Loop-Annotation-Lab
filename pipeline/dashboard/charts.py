"""ECharts options for the dashboard, built from data.load_snapshot() (no Streamlit here)."""
from __future__ import annotations

import math
from datetime import datetime
from typing import Any

import pandas as pd

from pipeline.dashboard.data import EDIT_NAMES, STAGE_NAMES, STAGES, node_status

# status colours (reserved for state, always shown with a word next to them)
STATUS = {
    "done": ("#0aac23", "xong"),
    "running": ("#257de0", "đang chạy"),
    "human": ("#fbb315", "chờ người"),
    "error": ("#dc3c3d", "lỗi"),
    "idle": ("#f18a59", "chờ lệnh run/watch"),
    "pending": ("#9c9c9c", "chưa tới"),
}


def loop_graph(snapshot: dict[str, Any]) -> dict[str, Any]:
    """The loop as a ring: six stages, then the stop check that either starts the next round
    or leaves the ring to the final test."""
    state, stop = snapshot["state"], snapshot["stop"]
    ring = ["stop_check"] + list(STAGES)
    nodes, positions = [], {}
    for i, key in enumerate(ring):
        angle = 2 * math.pi * i / len(ring)  # stop check on the right; screen y points down, so clockwise
        positions[key] = (260 * math.cos(angle), 230 * math.sin(angle))
    ring = ring[1:] + ring[:1]  # edges run prelabel -> ... -> kaggle -> stop check

    cvat = snapshot["cvat"]
    for key in STAGES:
        status = node_status(snapshot, key)
        detail = STATUS[status][1]
        if key == "review_qc" and status == "human" and cvat:
            detail += f" ({cvat['accepted']}/{cvat['total']} ảnh)"
        if key == "export" and status == "human":
            detail = "chờ lead approve"
        nodes.append(_node(key, f"{STAGE_NAMES[key]}\n{detail}", positions[key], status))

    stopped = state["stage"] in ("final_test", "finished")
    s = stop["settings"]
    nodes.append(_node("stop_check", f"Kiểm tra dừng\n{stop['rounds_trained']}/{s['max_rounds']} round",
                       positions["stop_check"], "done" if stopped else "pending", symbol="diamond"))
    x, y = positions["stop_check"]
    final_status = node_status(snapshot, "final_test") if stopped else "pending"
    nodes.append(_node("final_test", f"{STAGE_NAMES['final_test']}\n{STATUS[final_status][1]}",
                       (x + 230, y), final_status))
    nodes.append(_node("finished", "Kết thúc\n" + ("xong" if state["stage"] == "finished" else "chưa tới"),
                       (x + 430, y), "done" if state["stage"] == "finished" else "pending"))
    nodes.append({"name": "center", "x": 0, "y": 0, "symbol": "roundRect", "symbolSize": [170, 64],
                  "itemStyle": {"color": "#EEF3F9", "borderColor": "#DDE3EA", "borderWidth": 1},
                  "label": {"show": True, "position": "inside", "fontSize": 20, "fontWeight": "bold",
                            "color": "#1A1A1A", "lineHeight": 26,
                            "formatter": f"Round {state['round']}\n{snapshot['round_progress']:.0%}"},
                  "tooltip": {"show": False}})

    links = [{"source": a, "target": b} for a, b in zip(ring, ring[1:])]
    links.append({"source": "stop_check", "target": STAGES[0], "label": {"show": True, "formatter": "round tiếp"}})
    links.append({"source": "stop_check", "target": "final_test", "label": {"show": True, "formatter": "dừng"}})
    links.append({"source": "final_test", "target": "finished"})
    return {
        "tooltip": {"formatter": "{b}"},
        "series": [{
            "type": "graph", "layout": "none", "roam": False,
            "edgeSymbol": ["none", "arrow"], "edgeSymbolSize": 10,
            "lineStyle": {"width": 2, "curveness": 0.15, "opacity": 0.7},
            "label": {"show": True, "position": "bottom", "fontSize": 14, "lineHeight": 19, "align": "center"},
            "edgeLabel": {"fontSize": 13},
            "data": nodes, "links": links,
        }],
    }


def _node(key: str, label: str, xy: tuple[float, float], status: str, symbol: str = "circle") -> dict[str, Any]:
    return {"name": key, "x": xy[0], "y": xy[1], "symbol": symbol, "symbolSize": 44 if symbol == "circle" else 52,
            "value": STATUS[status][1], "itemStyle": {"color": STATUS[status][0]},
            "label": {"formatter": label}, "tooltip": {"formatter": label.replace("\n", ": ")}}


def timeline(snapshot: dict[str, Any]) -> dict[str, Any] | None:
    """Each round as a lane; each finished step as a bar from the step before it to its end."""
    rows = [r for r in snapshot["history"] if r["start"] and r["end"]]
    if not rows:
        return None
    lanes = [f"Round {n}" for n in range(int(snapshot["state"]["round"]) + 1)]
    end = max(max(r["end"] for r in rows), datetime.fromisoformat(snapshot["read_at"]))
    series = []
    for stage in list(STAGES) + ["mine_more", "final_test"]:
        items = [{"name": f"{STAGE_NAMES[stage]}: {r['minutes']} phút",
                  "coords": [[r["start"].isoformat(), f"Round {r['round']}"],
                             [r["end"].isoformat(), f"Round {r['round']}"]]}
                 for r in rows if r["stage"] == stage]
        if items:
            series.append({"type": "lines", "name": STAGE_NAMES[stage], "coordinateSystem": "cartesian2d",
                           "lineStyle": {"width": 18, "opacity": 1}, "data": items})
    return {
        "legend": {"top": 0},
        "tooltip": {"formatter": "{b}"},
        "grid": {"left": 80, "right": 30, "top": 60, "bottom": 50},
        "xAxis": {"type": "time", "min": min(r["start"] for r in rows).isoformat(), "max": end.isoformat()},
        "yAxis": {"type": "category", "data": lanes, "inverse": True},
        "dataZoom": [{"type": "inside"}, {"type": "slider", "height": 18}],
        "series": series,
    }


def map_per_round(frame: pd.DataFrame, best_round: int | None) -> dict[str, Any]:
    """frame: round (str), YOLO26n, RT-DETR-L: mAP50-95 on val."""
    frame = frame.round(4)
    main = {"type": "line", "name": "YOLO26n (model chính)", "encode": {"x": "round", "y": "YOLO26n"},
            "symbolSize": 9, "label": {"show": True, "formatter": "{@YOLO26n}", "position": "top"}}
    if best_round is not None:
        main["markLine"] = {"symbol": "none", "data": [{"xAxis": str(best_round)}],
                            "label": {"formatter": f"tốt nhất: round {best_round}", "position": "end"}}
    return {
        "grid": {"top": 60, "right": 40},
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "valueFormatter": "%.4f"},
        "dataset": {"source": frame},
        "xAxis": {"type": "category", "name": "round"},
        "yAxis": {"type": "value", "name": "mAP50-95 (val)"},
        "series": [main, {"type": "line", "name": "RT-DETR-L (model phụ)",
                          "encode": {"x": "round", "y": "RT-DETR-L"}, "symbolSize": 9}],
    }


def gain_bars(frame: pd.DataFrame, min_gain: float) -> dict[str, Any]:
    """frame: round (str), gain."""
    return {
        "tooltip": {"trigger": "axis", "valueFormatter": "%+.4f"},
        "dataset": {"source": frame},
        "xAxis": {"type": "category", "name": "round"},
        "yAxis": {"type": "value", "name": "mAP50-95 tăng"},
        "series": [{"type": "bar", "name": "Tăng so với round trước", "encode": {"x": "round", "y": "gain"},
                    "barMaxWidth": 40,
                    "markLine": {"symbol": "none", "data": [{"yAxis": min_gain, "name": "min_gain"}],
                                 "label": {"formatter": f"ngưỡng dừng {min_gain}"}}}],
    }


def class_heatmap(frame: pd.DataFrame) -> dict[str, Any]:
    """frame: round (str), class, ap (long form)."""
    rounds, classes = sorted(frame["round"].unique(), key=int), list(dict.fromkeys(frame["class"]))
    top = float(frame["ap"].max() or 1)
    return {
        "tooltip": {"valueFormatter": "%.3f"},
        "grid": {"left": 110, "right": 30, "top": 20, "bottom": 70},
        "dataset": {"source": frame},
        "xAxis": {"type": "category", "data": rounds, "name": "round"},
        "yAxis": {"type": "category", "data": classes},
        "visualMap": {"min": 0, "max": round(top, 3), "precision": 3, "calculable": True, "orient": "horizontal",
                      "left": "center", "bottom": 0, "dimension": 2,  # columns: round, class, ap
                      "inRange": {"color": ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]}},
        "series": [{"type": "heatmap", "name": "AP50-95", "encode": {"x": "round", "y": "class", "value": "ap"},
                    "label": {"show": True, "formatter": "{@ap}"}, "itemStyle": {"borderWidth": 2}}],
    }


def stacked_bars(frame: pd.DataFrame, x: str, columns: list[str], y_name: str, fmt: str = "%,d") -> dict[str, Any]:
    return {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "valueFormatter": fmt},
        "dataset": {"source": frame},
        "xAxis": {"type": "category", "name": x},
        "yAxis": {"type": "value", "name": y_name},
        "series": [{"type": "bar", "stack": "total", "name": c, "encode": {"x": x, "y": c}, "barMaxWidth": 48}
                   for c in columns],
    }


def epoch_curves(curves: dict[int, list[dict[str, Any]]]) -> dict[str, Any] | None:
    frame = pd.DataFrame([{"epoch": p["epoch"], f"Round {n}": p["map50_95"]}
                          for n, points in curves.items() for p in points])
    if frame.empty:
        return None
    wide = frame.groupby("epoch").first().reset_index()
    return {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "valueFormatter": "%.4f"},
        "dataset": {"source": wide},
        "xAxis": {"type": "value", "name": "epoch", "minInterval": 1},
        "yAxis": {"type": "value", "name": "mAP50-95 (val)"},
        "series": [{"type": "line", "name": c, "encode": {"x": "epoch", "y": c}, "connectNulls": True}
                   for c in wide.columns[1:]],
    }


def round_sankey(info: dict[str, Any]) -> dict[str, Any] | None:
    """Images of one round: where they came from and how far they got."""
    done, mining, released = info["done"], info["mining"], info["released"]
    links: list[dict[str, Any]] = []
    if mining:
        source = f"Pool được chấm ({mining['candidates']} ảnh)"
        links += [{"source": source, "target": "Ảnh khó", "value": mining["hard"]},
                  {"source": source, "target": "Ngẫu nhiên kiểm soát", "value": mining["control_random"]},
                  {"source": source, "target": "Không chọn (về lại pool)",
                   "value": mining["candidates"] - mining["selected"]}]
        picked = [("Ảnh khó", mining["hard"]), ("Ngẫu nhiên kiểm soát", mining["control_random"])]
    elif "prelabel" in done:
        picked = [("Tập khởi đầu (seed)", done["prelabel"]["images"])]
    else:
        return None
    if "prelabel" in done:
        links += [{"source": name, "target": "Máy gán nhãn", "value": value} for name, value in picked if value]
        last = ("Máy gán nhãn", done["prelabel"]["images"])
        for stage, node, key in (("review_qc", "Review + QC chấp nhận", "images_accepted"),
                                 ("export", "Lead duyệt, export", "images")):
            if stage in done:
                links.append({"source": last[0], "target": node, "value": done[stage][key]})
                last = (node, done[stage][key])
        if released:
            links.append({"source": last[0], "target": f"Tập train (al-round-{info['round']:02d})",
                          "value": released["images"]})
    names = list(dict.fromkeys([link["source"] for link in links] + [link["target"] for link in links]))
    return {
        "tooltip": {"trigger": "item"},
        "series": [{"type": "sankey", "data": [{"name": n} for n in names], "links": links,
                    "emphasis": {"focus": "adjacency"}, "nodeGap": 22, "nodeWidth": 16, "nodeAlign": "left",
                    "left": 10, "right": 190, "top": 10, "bottom": 10,
                    "label": {"formatter": "{b}: {c} ảnh", "fontSize": 14},
                    "lineStyle": {"color": "gradient", "opacity": 0.3}}],
    }


def score_scatter(scores: list[dict[str, str]]) -> dict[str, Any] | None:
    if not scores:
        return None
    frame = pd.DataFrame({"disagreement": [float(r["disagreement"]) for r in scores],
                          "uncertainty": [float(r["uncertainty"]) for r in scores],
                          "picked": ["Được chọn" if r.get("selected") == "1" else "Không chọn" for r in scores],
                          "image": [r["image_id"] for r in scores]})
    datasets = [{"source": frame}] + [{"transform": {"type": "filter", "config": {"dimension": "picked", "=": p}}}
                                      for p in ("Được chọn", "Không chọn")]
    return {
        "legend": {"top": 0},
        "tooltip": {"formatter": "{@image}: bất đồng {@disagreement}, không chắc {@uncertainty}"},
        "dataset": datasets,
        "xAxis": {"type": "value", "name": "2 model bất đồng", "scale": True},
        "yAxis": {"type": "value", "name": "model không chắc", "scale": True},
        "series": [{"type": "scatter", "name": p, "datasetIndex": i + 1, "symbolSize": 10,
                    "encode": {"x": "disagreement", "y": "uncertainty"}}
                   for i, p in enumerate(("Được chọn", "Không chọn"))],
    }


def edits_frame(rounds: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for info in rounds:
        edits = (info["done"].get("export") or {}).get("edits")
        if edits:
            rows.append({"round": str(info["round"]), **{EDIT_NAMES[k]: edits.get(k, 0) for k in EDIT_NAMES}})
    return pd.DataFrame(rows)
