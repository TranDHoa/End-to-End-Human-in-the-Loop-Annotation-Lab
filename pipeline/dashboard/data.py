"""Read-only view of the loop's files for the dashboard (pipeline/dashboard/app.py).

Nothing here writes or talks to CVAT or Kaggle: run_pipeline.py owns the state, and the
dashboard only reads what it, TV3 and the Kaggle runs leave behind under `root`.
"""
from __future__ import annotations

import csv
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from pipeline import run_pipeline, stopping

STAGES = run_pipeline.STAGES
STAGE_NAMES = {
    "prelabel": "Máy gán nhãn",
    "cvat_import": "Đưa vào CVAT",
    "review_qc": "Review + QC",
    "export": "Export (lead duyệt)",
    "release": "Release dữ liệu",
    "kaggle": "Train + chọn ảnh (Kaggle)",
    "mine_more": "Chọn thêm ảnh (Kaggle)",
    "final_test": "Final test (Kaggle)",
    "finished": "Đã xong",
}
EDIT_NAMES = {"unchanged": "Giữ nguyên", "adjusted": "Chỉnh khung", "class_changed": "Đổi lớp",
              "removed": "Xoá", "added": "Người thêm"}
CLASS_VI = {"car": "ô tô", "bus": "xe buýt", "truck": "xe tải", "traffic sign": "biển báo",
            "traffic light": "đèn giao thông", "pedestrian": "người đi bộ"}
CONTEXT_VI = {"daytime": "ban ngày", "night": "ban đêm", "dawn/dusk": "bình minh/hoàng hôn", "clear": "trời quang",
              "overcast": "nhiều mây", "partly cloudy": "ít mây", "rainy": "mưa", "snowy": "tuyết",
              "foggy": "sương mù", "undefined": "không rõ"}
SPLIT_VI = {"train_seed": "tập khởi đầu (seed)", "pool": "pool", "val": "tập val", "test": "tập test"}


def class_vi(name: str) -> str:
    return CLASS_VI.get(name, name)


def context_vi(context: str) -> str:
    """'night/clear' -> 'ban đêm, trời quang' ('dawn/dusk' is one time of day)."""
    for time_of_day in sorted((k for k in CONTEXT_VI if "/" in k), key=len, reverse=True):
        if context.startswith(time_of_day + "/"):
            return f"{CONTEXT_VI[time_of_day]}, {CONTEXT_VI.get(context[len(time_of_day) + 1:], context)}"
    return ", ".join(CONTEXT_VI.get(part, part) for part in context.split("/"))


# English messages from run_pipeline.py / stopping.py -> Vietnamese; anything unknown is shown as is
MESSAGES_VI = [
    (r"target: val mAP50-95 ([\d.]+) >= ([\d.]+)", r"Đạt mục tiêu: mAP50-95 (val) \1 ≥ \2"),
    (r"max: (\d+) rounds trained \(stop\.max_rounds = (\d+)\)", r"Đã train đủ \1 round (stop.max_rounds = \2)"),
    (r"pool: (\d+) unlabeled pool images left, one round needs (\d+)",
     r"Pool chỉ còn \1 ảnh chưa gán nhãn, một round cần \2"),
    (r"plateau: val mAP50-95 gained (.+) in the last (\d+) rounds \(< ([\d.]+)\)",
     r"mAP50-95 (val) chững lại: chỉ tăng \1 trong \2 round gần nhất (< \3)"),
    (r"round (\d+) in CVAT: (\d+)/(\d+) images accepted, (\d+) in review, (\d+) in QC, returned by QC (\d+) times",
     r"Round \1 trong CVAT: \2/\3 ảnh QC đã chấp nhận, \4 ảnh đang review, \5 ảnh đang QC, QC trả lại \6 lần"),
    (r"round (\d+) passed QC; the lead approves the export: (.+)", r"Round \1 đã qua QC; lead duyệt export: \2"),
    (r"round (\d+) (\w+) failed (\d+) times \(last: (.+)\); fix the cause, then try again by hand: (.+)",
     r"Round \1, bước \2 lỗi \3 lần (lỗi cuối: \4). Sửa nguyên nhân rồi chạy lại bằng tay: \5"),
    (r"round (\d+) (\w+) failed (\d+) time\(s\); next try at ([\d:]+) \(last: (.+)\)",
     r"Round \1, bước \2 lỗi \3 lần; tự thử lại lúc \4 (lỗi cuối: \5)"),
    (r"set automation\.kaggle_dataset and kaggle_kernel in pipeline/config\.yaml",
     r"Điền automation.kaggle_dataset và automation.kaggle_kernel trong pipeline/config.yaml"),
    (r"confirm the Kaggle dataset is private, then set automation\.kaggle_upload_confirmed: true \(try first: (.+)\)",
     r"Kiểm tra dataset Kaggle đang để private, rồi đặt automation.kaggle_upload_confirmed: true (nên thử trước: \1)"),
    (r"(\S+) already exists \((\S+) images, this round needs (\d+)\)\. Run again with --replace-prelabel to rebuild it",
     r"\1 đã có sẵn (\2 ảnh, round này cần \3). Chạy lại với --replace-prelabel để làm lại"),
    (r"the loop has finished after round (\d+) \((.+)\); best round (\d+), test mAP50-95 (\S+)\. "
     r"To go on: raise stop\.max_rounds, then (.+)",
     r"Vòng lặp đã dừng sau round \1 (\2); round tốt nhất \3, mAP50-95 trên test \4. "
     r"Muốn chạy tiếp: tăng stop.max_rounds rồi chạy \5"),
    (r"approve --round (\d+) refused: the loop is at round (\d+) (\w+); only the current round can be approved, "
     r"during review_qc or export",
     r"approve --round \1 bị từ chối: vòng lặp đang ở round \2, bước \3; chỉ duyệt được round hiện tại, "
     r"khi đang ở bước review_qc hoặc export"),
]


def message_vi(text: str | None) -> str:
    text = text or ""
    for pattern, replacement in MESSAGES_VI:
        text = re.sub(pattern, replacement, text)
    for stage, name in STAGE_NAMES.items():  # "bước review_qc" -> "bước Review + QC"
        text = text.replace(f"bước {stage}", f"bước {name}")
    return text


def step_summary(stage: str, d: dict[str, Any]) -> str:
    """One finished step in words (history details)."""
    if stage == "prelabel":
        changed = d.get("model_changes") or {}
        extra = f", model mới đổi nhãn {changed['images_changed']} ảnh" if changed.get("images_changed") is not None else ""
        return f"{d.get('images')} ảnh, {d.get('qc_candidates')} box cần kiểm tra{extra}"
    if stage == "cvat_import":
        return f"CVAT task #{d.get('cvat_task_id')}"
    if stage == "review_qc":
        return f"{d.get('images_accepted')} ảnh được QC chấp nhận, QC trả lại {d.get('returned_by_qc')} lần"
    if stage == "export":
        e = d.get("edits") or {}
        return (f"{d.get('images')} ảnh; giữ {e.get('unchanged', 0)}, chỉnh {e.get('adjusted', 0)}, "
                f"đổi lớp {e.get('class_changed', 0)}, xoá {e.get('removed', 0)}, người thêm {e.get('added', 0)} box")
    if stage == "release":
        return f"phiên bản dữ liệu {d.get('tag')}"
    if stage == "kaggle":
        text = f"mAP50-95 (val) {d['map50_95']:.4f}" if d.get("map50_95") is not None else "đã train"
        if d.get("next_round_images") is not None:
            text += f", chọn {d['next_round_images']} ảnh cho round sau"
        return text + (", round cuối (không chọn ảnh)" if d.get("final") else "")
    if stage == "mine_more":
        return f"chọn {d.get('next_round_images')} ảnh cho round sau"
    if stage == "final_test":
        return (f"model round {d.get('best_round')}: mAP50-95 trên test {float(d.get('test_map50_95') or 0):.4f} "
                f"({d.get('test_images')} ảnh), lần dùng test thứ {d.get('test_run')}")
    return ", ".join(f"{k}: {v}" for k, v in d.items())


CVAT_WAITING = re.compile(r"(\d+)/(\d+) images accepted, (\d+) in review, (\d+) in QC, returned by QC (\d+) times")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return [{k.strip(): (v or "").strip() for k, v in row.items() if k} for row in csv.DictReader(stream)]


def parse_time(value: str | None) -> datetime | None:
    try:
        return datetime.fromisoformat(value) if value else None
    except ValueError:
        return None


def cvat_progress(reason: str | None) -> dict[str, int] | None:
    """The counts the review_qc stage last saw in CVAT, from its waiting message."""
    match = CVAT_WAITING.search(reason or "")
    if not match:
        return None
    accepted, total, review, qc, returned = map(int, match.groups())
    return {"accepted": accepted, "total": total, "in_review": review, "in_qc": qc, "returned": returned}


def history_rows(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every finished step with the time since the step before it (queue, human work and run included)."""
    rows, previous = [], None
    for item in history:
        at = parse_time(item.get("at"))
        start = previous if previous and at and previous <= at else None
        rows.append({"round": int(item["round"]), "stage": item["stage"], "start": start, "end": at,
                     "minutes": round((at - start).total_seconds() / 60, 1) if start else None,
                     "details": {k: v for k, v in item.items() if k not in ("round", "stage", "at", "outputs")}})
        previous = at or previous
    return rows


def model_metrics(root: Path, n: int, suffix: str = "") -> dict[str, Any] | None:
    folder = root / "artifacts" / "models" / f"round_{n}{suffix}"
    metrics = read_json(folder / "metrics.json")
    if metrics is None:
        return None
    epochs = read_csv(folder / "results.csv")
    metrics["epoch_curve"] = [{"epoch": int(float(r["epoch"])), "map50_95": float(r["metrics/mAP50-95(B)"])}
                              for r in epochs if r.get("epoch") and r.get("metrics/mAP50-95(B)")]
    return metrics


def round_info(root: Path, n: int, history: list[dict[str, Any]], split_rounds: dict[int, Any]) -> dict[str, Any]:
    done = {h["stage"]: h for h in history if int(h["round"]) == n}
    hardcases = root / "artifacts" / "hardcases"
    kernel = read_json(hardcases / f"round_{n + 1}" / "kernel_round.json")  # the run that trained round n
    return {
        "round": n,
        "done": done,
        "main": model_metrics(root, n),
        "aux": model_metrics(root, n, "_aux"),
        "kernel": kernel,
        "mining": read_json(hardcases / f"round_{n}" / "mining_report.json"),  # how round n was picked
        "scores": read_csv(hardcases / f"round_{n}" / "scores.csv"),
        "released": split_rounds.get(n),
    }


def pool_status(root: Path) -> dict[str, Any]:
    manifest = read_csv(root / "dataset" / "metadata" / "data_manifest.csv")
    pool = [r for r in manifest if r.get("active_split") == "pool"]
    unlabeled = [r for r in pool if r.get("label_status") == "unlabeled"]
    return {"pool_total": len(pool), "unlabeled": len(unlabeled), "manifest_rows": len(manifest)}


def stop_status(state: dict[str, Any], cfg: dict[str, Any], pool_left: int) -> dict[str, Any]:
    """How far each stop condition is, with the same rules stopping.py applies."""
    s = stopping.settings(cfg)
    maps = stopping.round_maps(state["history"])
    gains = {r: maps[r] - maps[r - 1] for r in sorted(maps) if r - 1 in maps}
    streak = 0
    for r in sorted(gains, reverse=True):
        if gains[r] >= float(s["min_gain"]):
            break
        streak += 1
    budget = (cfg.get("selection") or {}).get("budget")
    return {"settings": s, "maps": maps, "gains": gains, "plateau_streak": streak,
            "rounds_trained": len(maps), "best_round": stopping.best_round(maps) if maps else None,
            "pool_left": pool_left, "budget": budget, "stopped": state.get("stop")}


def round_progress(state: dict[str, Any], cvat: dict[str, int] | None) -> float:
    """0..1 through the six stages of the current round; review_qc counts accepted images."""
    stage = state["stage"]
    if stage not in STAGES:
        return 1.0
    done = STAGES.index(stage)
    if stage == "review_qc" and cvat and cvat["total"]:
        done += cvat["accepted"] / cvat["total"]
    return done / len(STAGES)


def load_snapshot(root: Path) -> dict[str, Any]:
    root = Path(root)
    state_dir = root / "artifacts" / "pipeline"
    cfg = yaml.safe_load((root / "pipeline" / "config.yaml").read_text(encoding="utf-8")) \
        if (root / "pipeline" / "config.yaml").is_file() else {}
    state = run_pipeline.read_state(state_dir)
    split = read_json(root / "dataset" / "metadata" / "split.json") or {}
    split_rounds = {int(r["round"]): r for r in split.get("rounds", [])}
    pool = pool_status(root)
    cvat = cvat_progress((state.get("waiting") or {}).get("reason"))
    queued = sorted((state_dir / "requests").glob("*.json")) if (state_dir / "requests").is_dir() else []
    finals = []
    for folder in sorted((root / "artifacts" / "final_test").glob("run_*")):
        metrics = read_json(folder / "metrics.json")
        if metrics:
            finals.append({"run": folder.name, **metrics})
    return {
        "root": str(root),
        "read_at": datetime.now().isoformat(timespec="seconds"),
        "cfg": cfg,
        "state": state,
        "running_pid": run_pipeline.Lock(state_dir).holder(),
        "queued_requests": [read_json(p) for p in queued],
        "cvat": cvat,
        "round_progress": round_progress(state, cvat),
        "history": history_rows(state["history"]),
        "rounds": [round_info(root, n, state["history"], split_rounds) for n in range(int(state["round"]) + 1)],
        "pool": pool,
        "split": {"base_total": split.get("base_total"), "rounds": split.get("rounds", [])},
        "stop": stop_status(state, cfg, pool["unlabeled"]),
        "final_tests": finals,
    }


PIPELINE = "python pipeline/run_pipeline.py"


def next_action(snapshot: dict[str, Any]) -> dict[str, Any]:
    """What the lead does now: kind (success|error|warning|info), title, text, optional command."""
    state = snapshot["state"]
    n, stage = state["round"], state["stage"]
    reason = (state.get("waiting") or {}).get("reason", "")
    if stage == "finished":
        stop = state.get("stop") or {}
        return {"kind": "success", "title": "Vòng lặp đã xong",
                "text": f"Dừng sau round {stop.get('round')}: {message_vi(stop.get('reason'))}. Kết quả cuối ở trang Model. "
                        "Muốn chạy thêm round: tăng stop.max_rounds trong pipeline/config.yaml rồi chạy lệnh dưới.",
                "command": f"{PIPELINE} continue"}
    if state.get("last_error"):
        retry = state.get("retry") or {}
        auto = retry.get("failures", 0) < run_pipeline.HEAVY_TRIES or stage not in run_pipeline.HEAVY_STAGES
        return {"kind": "error", "title": f"Bước {STAGE_NAMES.get(stage, stage)} bị lỗi",
                "text": "Đọc lỗi ở khung bên dưới và sửa nguyên nhân. "
                        + ("`watch` sẽ tự thử lại; muốn thử ngay thì chạy lệnh dưới." if auto
                           else "Đã thử tự động đủ số lần, phải chạy lại bằng tay."),
                "command": f"{PIPELINE} run"}
    if stage == "review_qc" and state.get("waiting"):
        task = next((h.get("cvat_task_id") for h in state["history"]
                     if h["round"] == n and h["stage"] == "cvat_import"), None)
        cvat = snapshot["cvat"] or {}
        who = []
        if cvat.get("in_review"):
            who.append(f"reviewer còn {cvat['in_review']} ảnh")
        if cvat.get("in_qc"):
            who.append(f"QC còn {cvat['in_qc']} ảnh")
        return {"kind": "warning", "title": f"Chờ nhóm làm trong CVAT (task #{task})",
                "text": f"Round {n}: " + (", ".join(who) or "đang chờ") + ". Nhắc thành viên đăng nhập CVAT và "
                        "làm job của mình. Máy tự đi tiếp khi QC chấp nhận hết (nếu `watch` đang chạy).",
                "command": None}
    if stage == "export" and state.get("waiting"):
        return {"kind": "warning", "title": f"Lead duyệt round {n}",
                "text": "QC đã chấp nhận hết. Xem lại trong CVAT nếu cần, rồi duyệt bằng lệnh dưới.",
                "command": f"{PIPELINE} approve --round {n}"}
    if state.get("waiting"):
        return {"kind": "warning", "title": "Pipeline đang chờ", "text": message_vi(reason), "command": None}
    if snapshot["running_pid"]:
        return {"kind": "info", "title": f"Máy đang chạy: {STAGE_NAMES.get(stage, stage)}",
                "text": "Không cần làm gì. Bước Kaggle thường mất 15–30 phút ở bản thử, vài giờ khi chạy thật.",
                "command": None}
    return {"kind": "info", "title": "Chưa có gì chạy",
            "text": "Bật chế độ tự chạy để máy đi tiếp và tự chờ người khi cần.", "command": f"{PIPELINE} watch"}


def node_status(snapshot: dict[str, Any], stage: str) -> str:
    """done | running | human | error | idle | pending, for one stage of the current round."""
    state = snapshot["state"]
    current = state["stage"]
    order = list(STAGES) + ["mine_more", "final_test", "finished"]
    if current == "finished":
        return "done"
    if stage == current:
        if state.get("last_error") and state["last_error"].get("stage") == stage:
            return "error"
        if state.get("waiting"):
            return "human"
        return "running" if snapshot["running_pid"] else "idle"
    if current in STAGES and stage in STAGES:
        return "done" if STAGES.index(stage) < STAGES.index(current) else "pending"
    if current in ("final_test", "mine_more"):
        return "done" if stage in STAGES else "pending"
    return "done" if order.index(stage) < order.index(current) else "pending"
