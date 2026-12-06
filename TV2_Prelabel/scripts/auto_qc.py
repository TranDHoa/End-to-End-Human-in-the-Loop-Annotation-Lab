#!/usr/bin/env python3
"""Automatic label checks -> qc_candidates.csv (a list of images/boxes a human should look at first).

Works on draft labels (round 0) and on reviewed labels (later rounds). Rule-based, no model needed;
if --merged (predictions_merged.json from merge_predictions.py) is given, it also uses model evidence.

Checks (issue, severity):
  missing_label_file (high)       image without a .txt
  bad_format / bad_class / out_of_range (high)
  tiny_box (low)                  < --min-px pixels on a side
  duplicate_same_class (medium)   IoU >= 0.9, same class
  overlap_diff_class (medium)     car/bus/truck boxes with IoU >= 0.7 (one vehicle, two classes)
  implausible_shape (medium)      pedestrian wider than tall, box > 60% of image, traffic light > 5% of image
  empty_but_model_sees (medium)   no label but >=2 merged boxes where some model had conf >= 0.5
  possible_missing_box (medium)   merged box (a model conf>=0.5, or both models and fused conf>=0.3) with no label box of same class IoU>=0.5
  class_conflict (medium)         a model sees ANOTHER class (conf >= 0.4) on the same object (IoU >= 0.5) as a label box
  weak_evidence (low)             label box whose only evidence is one model with conf < 0.4

  python auto_qc.py --labels-dir artifacts/prelabel/round_0/labels --images-dir dataset/train_seed/images \
      --batch-csv artifacts/prelabel/round_0/batch_r0.csv \
      --merged artifacts/prelabel/round_0/predictions_merged.json --out artifacts/prelabel/round_0/qc_candidates.csv
"""
import argparse, csv, json, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prelabel as P

SEV = {"high": 0, "medium": 1, "low": 2}
VEH = {0, 1, 2}


def parse_labels(path, w, h):
    """-> (boxes, issues). boxes: [{cls,x1,y1,x2,y2}] in px."""
    boxes, issues = [], []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        p = line.split()
        if len(p) != 5:
            issues.append(("bad_format", "high", None, f"line {i}: {len(p)} columns (expected 5; no conf column allowed)"))
            continue
        try:
            c = int(p[0]); cx, cy, bw, bh = map(float, p[1:])
        except ValueError:
            issues.append(("bad_format", "high", None, f"line {i}: not numeric"))
            continue
        if c not in P.M50_NAMES:
            issues.append(("bad_class", "high", None, f"line {i}: class {c}"))
            continue
        if bw <= 0 or bh <= 0 or min(cx - bw / 2, cy - bh / 2) < -0.005 or max(cx + bw / 2, cy + bh / 2) > 1.005:
            issues.append(("out_of_range", "high", dict(cls=c), f"line {i}: box outside image or non-positive size"))
            continue
        x1, y1, x2, y2 = P.yolo_to_xyxy(cx, cy, bw, bh, w, h)
        boxes.append(dict(cls=c, x1=x1, y1=y1, x2=x2, y2=y2))
    return boxes, issues


def geometry_checks(boxes, w, h, min_px):
    out = []
    for b in boxes:
        bw, bh = b["x2"] - b["x1"], b["y2"] - b["y1"]
        area = bw * bh / (w * h)
        if min(bw, bh) < min_px:
            out.append(("tiny_box", "low", b, f"{bw:.0f}x{bh:.0f}px"))
        if b["cls"] == 5 and bw > 1.2 * bh:
            out.append(("implausible_shape", "medium", b, "pedestrian wider than tall"))
        if area > 0.6:
            out.append(("implausible_shape", "medium", b, f"box covers {area:.0%} of image"))
        if b["cls"] == 4 and area > 0.05:
            out.append(("implausible_shape", "medium", b, f"traffic light covers {area:.0%} of image"))
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            v = P._iou(a, b)
            if a["cls"] == b["cls"] and v >= 0.9:
                out.append(("duplicate_same_class", "medium", a, f"IoU {v:.2f}"))
            elif a["cls"] != b["cls"] and a["cls"] in VEH and b["cls"] in VEH and v >= 0.7:
                out.append(("overlap_diff_class", "medium", a, f"{P.M50_NAMES[a['cls']]} vs {P.M50_NAMES[b['cls']]} IoU {v:.2f}"))
    return out


def best_conf(m):
    """highest single-model confidence of a merged box (fused conf is diluted when one model misses it)"""
    return max(m["confs"].values()) if m.get("confs") else m["conf"]


def model_checks(boxes, merged_boxes, alt_conf=0.4):
    out = []
    strong = [m for m in merged_boxes if best_conf(m) >= 0.5 or (m["n_models"] > 1 and m["conf"] >= 0.3)]
    n_conf = sum(best_conf(m) >= 0.5 for m in merged_boxes)
    if not boxes and n_conf >= 2:
        out.append(("empty_but_model_sees", "medium", None, f"{n_conf} confident model boxes, label empty"))
    for m in strong:
        if not any(b["cls"] == m["cls"] and P._iou(b, m) >= 0.5 for b in boxes):
            out.append(("possible_missing_box", "medium", m, f"{P.M50_NAMES[m['cls']]} best conf {best_conf(m):.2f}, models {m['n_models']}"))
    for b in boxes:
        best = max((m for m in merged_boxes if m["cls"] == b["cls"] and P._iou(b, m) >= 0.5), key=best_conf, default=None)
        if best and best["n_models"] == 1 and best_conf(best) < 0.4:
            out.append(("weak_evidence", "low", b, f"seen by one model only, conf {best_conf(best):.2f}"))
        # another class has strong evidence on (almost) the same object -> the class of this box may be wrong
        alt = max((m for m in merged_boxes if m["cls"] != b["cls"] and P._iou(b, m) >= 0.5 and best_conf(m) >= alt_conf),
                  key=best_conf, default=None)
        if alt:
            out.append(("class_conflict", "medium", b, f"label {P.M50_NAMES[b['cls']]}, but model sees {P.M50_NAMES[alt['cls']]} (conf {best_conf(alt):.2f})"))
    return out


def run(labels_dir, files, sizes, merged, min_px):
    rows = []
    for fn in files:
        stem = Path(fn).stem; w, h = sizes[fn]
        lp = Path(labels_dir) / f"{stem}.txt"
        if not lp.exists():
            rows.append((fn, "missing_label_file", "high", None, "")); continue
        boxes, issues = parse_labels(lp, w, h)
        found = list(issues) + geometry_checks(boxes, w, h, min_px)
        if merged and fn in merged:
            found += model_checks(boxes, merged[fn]["boxes"])
        seen = set()
        for issue, sev, b, detail in found:
            key = (issue, None if b is None else (b.get("cls"), round(b.get("x1", 0)), round(b.get("y1", 0))))
            if key in seen:
                continue
            seen.add(key); rows.append((fn, issue, sev, b, detail))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels-dir", required=True); ap.add_argument("--images-dir", default=None)
    ap.add_argument("--batch-csv", default=None, help="restrict to file_name column of this csv")
    ap.add_argument("--merged", default=None); ap.add_argument("--out", required=True)
    ap.add_argument("--min-px", type=float, default=4.0)
    a = ap.parse_args()

    merged = json.loads(Path(a.merged).read_text(encoding="utf-8"))["images"] if a.merged else None
    if a.batch_csv:
        with open(a.batch_csv, newline="", encoding="utf-8") as f:
            files = sorted(r["file_name"] for r in csv.DictReader(f))
    else:
        files = sorted(p.stem + ".jpg" for p in Path(a.labels_dir).glob("*.txt"))
    sizes = {}
    idx = {p.name: p for p in Path(a.images_dir).rglob("*.jpg")} if a.images_dir else {}
    for fn in files:
        if merged and fn in merged:
            sizes[fn] = (merged[fn]["w"], merged[fn]["h"])
        elif fn in idx:
            from PIL import Image
            with Image.open(idx[fn]) as im:
                sizes[fn] = im.size
        else:
            sizes[fn] = (1280, 720)  # BDD100K default

    rows = run(a.labels_dir, files, sizes, merged, a.min_px)
    rows.sort(key=lambda r: (SEV[r[2]], r[0], r[1]))
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["image_id", "issue", "severity", "class", "x1", "y1", "x2", "y2", "detail"])
        for fn, issue, sev, b, detail in rows:
            if b and "x1" in b:
                wr.writerow([fn, issue, sev, P.M50_NAMES.get(b.get("cls"), ""), *(round(b[k], 1) for k in ("x1", "y1", "x2", "y2")), detail])
            else:
                wr.writerow([fn, issue, sev, P.M50_NAMES.get(b.get("cls"), "") if b else "", "", "", "", "", detail])
    c = Counter((r[1], r[2]) for r in rows)
    flagged = len({r[0] for r in rows})
    print(f"{len(files)} images, {flagged} flagged, {len(rows)} candidates -> {a.out}")
    for (issue, sev), n in sorted(c.items(), key=lambda kv: (SEV[kv[0][1]], -kv[1])):
        print(f"  {sev:6s} {issue:24s} {n}")


if __name__ == "__main__":
    main()