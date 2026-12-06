#!/usr/bin/env python3
"""Choose the draft conf threshold (and compare rider policies) using val ground truth.

Runs a detector on val at low conf, then for each threshold and rider_policy computes per-class
TP/FP/FN, precision, recall, F1 at IoU>=0.5 (greedy matching by confidence).
GT = dataset/val/labels/*.txt (YOLO, 6 classes). Val is for calibration only, never for training.

  python calibrate_val.py --images-dir dataset/val/images --labels-dir dataset/val/labels \
      --model yolo26n.pt --out artifacts/prelabel/round_0/val_calibration
"""
import argparse, csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import prelabel as P

THRS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]

def iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0]); ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    i = iw * ih
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)

def read_gt(path, w, h):
    out = []
    if path.exists():
        for line in path.read_text().splitlines():
            p = line.split()
            if len(p) >= 5:
                out.append((int(p[0]), P.yolo_to_xyxy(*map(float, p[1:5]), w, h)))
    return out

def match(preds, gts, thr=0.5):
    """preds: [(conf, box)], gts: [box] for ONE class in ONE image -> (tp, fp, fn)."""
    used = set(); tp = 0
    for conf, b in sorted(preds, key=lambda x: -x[0]):
        best, bj = 0.0, -1
        for j, g in enumerate(gts):
            if j not in used:
                v = iou(b, g)
                if v > best:
                    best, bj = v, j
        if best >= thr:
            used.add(bj); tp += 1
    return tp, len(preds) - tp, len(gts) - tp

def evaluate(pred_images, gt_by_image, thr, policy, dedupe_iou=0.6, conf_cls=None, hood_y=1.0):
    tot = {c: [0, 0, 0] for c in range(6)}
    for fn, p in pred_images.items():
        bx = P.make_draft_boxes(p, thr, policy, conf_cls, dedupe_iou, hood_y)
        gts = gt_by_image.get(fn, [])
        for c in range(6):
            pc = [(b["conf"], (b["x1"], b["y1"], b["x2"], b["y2"])) for b in bx if b["cls"] == c]
            gc = [g for k, g in gts if k == c]
            tp, fp, fn_ = match(pc, gc)
            tot[c][0] += tp; tot[c][1] += fp; tot[c][2] += fn_
    return tot

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", required=True); ap.add_argument("--labels-dir", required=True)
    ap.add_argument("--model", default="yolo26n.pt"); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None); ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dedupe-iou", type=float, default=0.6)
    ap.add_argument("--predictions", default=None, help="evaluate this predictions json (e.g. predictions_merged.json) instead of running a model")
    ap.add_argument("--hood-y", type=float, default=1.0, help="drop boxes with centre below this fraction of image height")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.images_dir).rglob("*.jpg"))[: a.limit]
    preds = (json.loads(Path(a.predictions).read_text(encoding="utf-8"))["images"] if a.predictions
             else P.run_model(a.model, files, out / "val_predictions.json", a.imgsz, 0.05, a.device))
    preds = {k: v for k, v in preds.items() if k in {f.name for f in files}}
    gt = {fn: read_gt(Path(a.labels_dir) / (Path(fn).stem + ".txt"), p["w"], p["h"]) for fn, p in preds.items()}

    rows = []
    for policy in ("keep", "drop"):
        for thr in THRS:
            tot = evaluate(preds, gt, thr, policy, a.dedupe_iou, None, a.hood_y)
            for c, (tp, fp, fn_) in tot.items():
                pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn_) if tp + fn_ else 0.0
                f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
                rows.append(dict(rider_policy=policy, conf=thr, cls=P.M50_NAMES[c], tp=tp, fp=fp, fn=fn_,
                                 precision=round(pr, 3), recall=round(rc, 3), f1=round(f1, 3)))
    csv_name = "val_calibration.csv" if a.hood_y >= 1.0 else f"val_calibration_hood{a.hood_y}.csv"
    with open(out / csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{len(files)} val images. policy conf " + " ".join(f"{n[:6]:>14}" for n in P.M50_NAMES.values()) + "   (P/R)")
    for policy in ("keep", "drop"):
        for thr in THRS:
            cells = [next(r for r in rows if r["rider_policy"] == policy and r["conf"] == thr and r["cls"] == n) for n in P.M50_NAMES.values()]
            print(f"{policy:>6} {thr:4.2f} " + " ".join(f"{r['precision']:.2f}/{r['recall']:.2f}".rjust(14) for r in cells))
    print("saved", out / csv_name)

if __name__ == "__main__":
    main()