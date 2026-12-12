"""Draft (machine) vs accepted (QC) YOLO labels, box by box, for the demo.

The matching and both thresholds are TV3's export rules (auto_import_prelabel.compare_boxes):
greedy one-to-one by IoU >= IOU_MATCH regardless of class; a match whose class differs is
class_changed, otherwise unchanged when IoU >= IOU_UNCHANGED, else adjusted. Draft boxes left
over were removed by people, final boxes left over were added. Unlike compare_boxes this keeps
which box is which, so the demo can draw them. No Streamlit here.
"""
from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
_TV3 = str(REPO / "TV3_CVAT_QC" / "scripts")
if _TV3 not in sys.path:
    sys.path.insert(0, _TV3)

from auto_import_prelabel import EDIT_KINDS, IOU_MATCH, IOU_UNCHANGED, box_iou  # noqa: E402

CLASS_NAMES = ["car", "bus", "truck", "traffic sign", "traffic light", "pedestrian"]
Box = tuple[int, float, float, float, float]  # class id, cx, cy, w, h (normalized)


def read_yolo(path: Path) -> list[Box]:
    """One YOLO .txt; a missing file is an image with no boxes."""
    if not path.is_file():
        return []
    boxes: list[Box] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        parts = line.split()
        if len(parts) >= 5:
            boxes.append((int(float(parts[0])), *(float(p) for p in parts[1:5])))  # type: ignore[arg-type]
    return boxes


def match_boxes(draft: list[Box], final: list[Box]) -> list[dict[str, Any]]:
    """Every draft and final box with its fate: kind, draft index, final index, IoU."""
    pairs = sorted(((box_iou(d, f), i, j) for i, d in enumerate(draft) for j, f in enumerate(final)),
                   reverse=True)
    used_draft: set[int] = set()
    used_final: set[int] = set()
    out: list[dict[str, Any]] = []
    for iou, i, j in pairs:
        if iou < IOU_MATCH:
            break
        if i in used_draft or j in used_final:
            continue
        used_draft.add(i)
        used_final.add(j)
        if draft[i][0] != final[j][0]:
            kind = "class_changed"
        else:
            kind = "unchanged" if iou >= IOU_UNCHANGED else "adjusted"
        out.append({"kind": kind, "draft": i, "final": j, "iou": iou, "cls": draft[i][0]})
    out += [{"kind": "removed", "draft": i, "final": None, "iou": 0.0, "cls": box[0]}
            for i, box in enumerate(draft) if i not in used_draft]
    out += [{"kind": "added", "draft": None, "final": j, "iou": 0.0, "cls": box[0]}
            for j, box in enumerate(final) if j not in used_final]
    return out


def count_kinds(matches: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(m["kind"] for m in matches)
    return {kind: counts.get(kind, 0) for kind in EDIT_KINDS}


def changed(counts: dict[str, int]) -> int:
    """Boxes people touched: everything but unchanged."""
    return sum(v for k, v in counts.items() if k != "unchanged")


def yolo_to_xyxy(box: Box, width: int, height: int) -> tuple[float, float, float, float]:
    _, cx, cy, w, h = box
    return ((cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height)


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))

