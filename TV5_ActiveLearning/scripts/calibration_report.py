#!/usr/bin/env python
"""Calibration: does the score actually rank model errors higher?

The check is performed on the labelled evaluation split (``val``). The test
split is never touched.

For every evaluation image the module computes the signal values and the
"error" of the model (number of false positives / false negatives against the
ground truth, restricted to the six taxonomy classes). The Spearman-like rank
correlation between score and error shows whether the ranking is meaningful.

    python TV5_ActiveLearning/scripts/calibration_report.py \
        --dataset mock_v1 --mode mock
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from TV5_ActiveLearning.pillar_2_input_loader.loader import load_pool  # noqa: E402
from TV5_ActiveLearning.pillar_3_core.inference import build_detector  # noqa: E402
from TV5_ActiveLearning.pillar_3_core.scoring.signals import compute_signals, normalise_ranks  # noqa: E402
from TV5_ActiveLearning.shared.config import load_al_config  # noqa: E402
from TV5_ActiveLearning.shared.io_utils import write_json  # noqa: E402
from TV5_ActiveLearning.shared.paths import DEFAULT_AL_CONFIG, DEFAULT_DATASETS_CONFIG  # noqa: E402
from TV5_ActiveLearning.shared.types import ALRequest  # noqa: E402


def read_yolo_labels(path: Path) -> list[tuple[int, float, float, float, float]]:
    """Read a YOLO label file into ``(class, xc, yc, w, h)`` tuples."""
    out: list[tuple[int, float, float, float, float]] = []
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        cols = line.split()
        if len(cols) != 5:
            continue
        try:
            out.append((int(cols[0]), *(float(v) for v in cols[1:])))
        except ValueError:
            continue
    return out


def iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    ax, ay, aw, ah = a[1], a[2], a[3], a[4]
    bx, by, bw, bh = b[1], b[2], b[3], b[4]
    ax1, ay1, ax2, ay2 = ax - aw / 2, ay - ah / 2, ax + aw / 2, ay + ah / 2
    bx1, by1, bx2, by2 = bx - bw / 2, by - bh / 2, bx + bw / 2, by + bh / 2
    ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def count_errors(prediction, labels, width: float = 1280.0, height: float = 720.0,
                 iou_thresh: float = 0.5) -> tuple[int, int]:
    """Count false positives and false negatives at IoU >= 0.5."""
    preds = []
    for box in prediction.boxes:
        x1, y1, x2, y2 = box.xyxy
        preds.append((box.cls, (x1 / width + x2 / width) / 2, (y1 / height + y2 / height) / 2,
                      (x2 - x1) / width, (y2 - y1) / height))
    used: set[int] = set()
    tp = 0
    for p in preds:
        best, best_iou = -1, 0.0
        for index, g in enumerate(labels):
            if index in used or g[0] != p[0]:
                continue
            value = iou(p, g)
            if value > best_iou:
                best, best_iou = index, value
        if best >= 0 and best_iou >= iou_thresh:
            used.add(best)
            tp += 1
    return len(preds) - tp, len(labels) - tp


def rank_correlation(xs: list[float], ys: list[float]) -> float:
    """Spearman rank correlation (no scipy dependency)."""
    if len(xs) < 3:
        return 0.0

    def ranks(values: list[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        result = [0.0] * len(values)
        index = 0
        while index < len(order):
            end = index
            while end + 1 < len(order) and values[order[end + 1]] == values[order[index]]:
                end += 1
            average = (index + end) / 2 + 1
            for position in range(index, end + 1):
                result[order[position]] = average
            index = end + 1
        return result

    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    den = (sum((v - mx) ** 2 for v in rx) * sum((v - my) ** 2 for v in ry)) ** 0.5
    return num / den if den else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_AL_CONFIG)
    parser.add_argument("--dataset-config", type=Path, default=DEFAULT_DATASETS_CONFIG)
    parser.add_argument("--dataset", dest="dataset_id", default=None)
    parser.add_argument("--mode", default="full", choices=["full", "mock"])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    config = load_al_config(args.config, args.dataset_config,
                            overrides={"dataset_id": args.dataset_id, "mode": args.mode})
    if args.mode == "mock":
        from TV5_ActiveLearning.pillar_1_input_factory.factory import ensure_mock_inputs

        ensure_mock_inputs(config, ALRequest(dataset_id=config.dataset_id))
        for model in (config.primary, config.secondary):
            if model is not None:
                model.framework = "mock"

    bundle = load_pool(config, load_evaluation=True)
    evaluation = bundle.pool.evaluation
    if not evaluation:
        print("[calib] no labelled evaluation split available - nothing to calibrate")
        return 0

    detector = build_detector(config.primary, root=Path(config.dataset.root),
                              n_classes=len(bundle.pool.taxonomy))
    metas = {s.image_id: s for s in evaluation}
    predictions = {s.image_id: detector.predict(s.image_path) for s in evaluation}
    signals = compute_signals(
        predictions, metas, bundle.pool.taxonomy,
        box_measure_name=config.scoring.box_measure,
        aggregation=config.scoring.aggregation,
        small_area_px=config.scoring.small_area_px or config.dataset.small_area_px,
        rare_classes=config.scoring.rare_classes,
    )
    normalise_ranks(signals, ["uncertainty", "small_object", "rare_class", "context", "diversity"])

    labels_dir = Path(config.dataset.root) / "val" / "labels"
    if not labels_dir.is_dir():
        labels_dir = Path(config.dataset.root) / config.dataset.eval_split / "labels"

    errors: dict[str, float] = {}
    for sample in evaluation:
        label_file = labels_dir / (Path(sample.image_id).stem + ".txt")
        truth = read_yolo_labels(label_file)
        fp, fn = count_errors(predictions[sample.image_id], truth)
        errors[sample.image_id] = float(fp + fn)

    pairs = [(signals[i].z.get("uncertainty", 0.0), errors[i]) for i in signals if i in errors]
    correlation = rank_correlation([p[0] for p in pairs], [p[1] for p in pairs])

    ordered = sorted(pairs, key=lambda p: -p[0])
    decile = max(1, len(ordered) // 10)
    top_error = sum(p[1] for p in ordered[:decile]) / decile
    bottom_error = sum(p[1] for p in ordered[-decile:]) / decile

    payload = {
        "dataset_id": config.dataset_id,
        "split": config.dataset.eval_split,
        "n_images": len(pairs),
        "spearman_score_vs_error": round(correlation, 4),
        "mean_error_top_decile": round(top_error, 4),
        "mean_error_bottom_decile": round(bottom_error, 4),
        "verdict": "ranking is meaningful" if correlation > 0.2 else
                   "ranking is weak - review the weights or the box measure",
    }
    out = args.out or (Path(config.output_dir) / "calibration.json")
    write_json(out, payload)
    print(f"[calib] {payload}")
    print(f"[calib] written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
