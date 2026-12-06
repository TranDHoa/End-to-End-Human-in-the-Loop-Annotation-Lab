"""Per-image signals.

Every signal is computed independently and returns a *raw* value plus a human
readable explanation. Aggregation happens later, so a signal can be re-weighted
or switched off without re-running inference.

Signals
-------
T1 uncertainty   margin / entropy / least-confidence over the boxes
T2 disagreement  mismatch between two detectors (Hungarian matching on IoU)
T3 small object  risk of unlearnable tiny objects
T4 rare class    presence of classes that are rare in the pool
T5 context       difficult scene / time of day / weather
T6 diversity     stratum occupancy (metadata based; no embedding required)
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Iterable, Sequence

from ...shared.types import ImagePrediction, SampleMeta, ScoreSignals


# ---------------------------------------------------------------------------
# T1 - uncertainty
# ---------------------------------------------------------------------------
def box_measure(value: float, measure: str) -> float:
    """Convert a box-level measure into a 'hardness' value (higher = harder)."""
    if measure == "margin":
        return value
    if measure == "entropy":
        return value
    if measure == "leastconf":
        return value
    raise ValueError(f"unknown box measure: {measure}")


def compute_uncertainty(prediction: ImagePrediction, measure: str = "margin",
                        aggregation: str = "max") -> tuple[float, dict[str, float]]:
    """Aggregate the box-level uncertainty into one image-level value."""
    if not prediction.boxes:
        return 0.0, {"margin_max": 0.0, "margin_sum": 0.0, "margin_mean": 0.0,
                     "entropy_max": 0.0, "entropy_mean": 0.0, "leastconf_max": 0.0,
                     "unc_primary": 0.0, "n_pred": 0.0, "max_conf": 0.0}

    margins = [box_measure(b.margin(), measure) for b in prediction.boxes]
    entropies = [b.entropy() for b in prediction.boxes]
    least = [b.least_confidence() for b in prediction.boxes]

    if measure == "margin":
        primary = margins
    elif measure == "entropy":
        primary = entropies
    elif measure == "leastconf":
        primary = least
    else:
        raise ValueError(f"unknown box measure: {measure}")

    if aggregation == "max":
        value = max(primary)
    elif aggregation == "sum":
        value = sum(primary)
    elif aggregation == "mean":
        value = sum(primary) / len(primary)
    else:
        raise ValueError(f"unknown aggregation: {aggregation}")

    details = {
        "margin_max": max(margins),
        "margin_sum": sum(margins),
        "margin_mean": sum(margins) / len(margins),
        "entropy_max": max(entropies),
        "entropy_mean": sum(entropies) / len(entropies),
        "leastconf_max": max(least),
        "unc_primary": value,
        "n_pred": float(len(prediction.boxes)),
        "max_conf": float(max((b.conf for b in prediction.boxes), default=0.0)),
    }
    return value, details


# ---------------------------------------------------------------------------
# T2 - disagreement
# ---------------------------------------------------------------------------
def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def compute_disagreement(pred_a: ImagePrediction, pred_b: ImagePrediction | None,
                         iou_thresh: float = 0.5,
                         class_penalty: float = 0.25) -> tuple[float, dict[str, float]]:
    """Compare two detectors on the same image.

    Returns ``(value, details)`` where ``value`` grows with the number of
    unmatched boxes, class mismatches and the IoU deficit.
    """
    if pred_b is None:
        return 0.0, {"disagree_box": 0.0, "disagree_cls": 0.0, "disagree_iou": 0.0,
                     "disagree_available": 0.0}
    boxes_a = pred_a.boxes
    boxes_b = pred_b.boxes
    if not boxes_a or not boxes_b:
        # One model found nothing: that is a strong disagreement signal.
        # The IoU deficit is 1.0 (mean_iou = 0) and must be part of the value,
        # otherwise the published columns cannot reproduce the published score.
        n_diff = max(len(boxes_a), len(boxes_b))
        return float(n_diff) + 1.0, {"disagree_box": float(n_diff), "disagree_cls": 0.0,
                                      "disagree_iou": 1.0, "disagree_available": 1.0}

    n_a, n_b = len(boxes_a), len(boxes_b)
    iou_matrix = [[_iou(a.xyxy, b.xyxy) for b in boxes_b] for a in boxes_a]
    cost = [[1.0 - iou_matrix[i][j] for j in range(n_b)] for i in range(n_a)]
    for i in range(n_a):
        for j in range(n_b):
            if boxes_a[i].cls != boxes_b[j].cls:
                cost[i][j] += class_penalty

    row_ind, col_ind = _hungarian(cost)
    matched_rows: set[int] = set()
    matched_cols: set[int] = set()
    ious: list[float] = []
    n_class_mismatch = 0
    for i, j in zip(row_ind, col_ind):
        if iou_matrix[i][j] < iou_thresh:
            continue
        matched_rows.add(i)
        matched_cols.add(j)
        ious.append(iou_matrix[i][j])
        if boxes_a[i].cls != boxes_b[j].cls:
            n_class_mismatch += 1

    n_missed = n_a - len(matched_rows)
    mean_iou = sum(ious) / len(ious) if ious else 0.0
    value = float(n_missed) + n_class_mismatch + (1.0 - mean_iou)
    return value, {
        "disagree_box": float(n_missed),
        "disagree_cls": float(n_class_mismatch),
        "disagree_iou": 1.0 - mean_iou,
        "disagree_available": 1.0,
    }


def _hungarian(cost: list[list[float]]) -> tuple[list[int], list[int]]:
    """Jonker-Volgenant style assignment via scipy, with a small fallback."""
    try:
        from scipy.optimize import linear_sum_assignment

        rows, cols = linear_sum_assignment(cost)
        return list(map(int, rows)), list(map(int, cols))
    except Exception:  # pragma: no cover - scipy is available in this project
        n_rows, n_cols = len(cost), len(cost[0]) if cost else 0
        rows: list[int] = []
        cols: list[int] = []
        used_cols: set[int] = set()
        for i in range(n_rows):
            best_j, best_c = -1, float("inf")
            for j in range(n_cols):
                if j in used_cols:
                    continue
                if cost[i][j] < best_c:
                    best_c, best_j = cost[i][j], j
            if best_j >= 0:
                used_cols.add(best_j)
                rows.append(i)
                cols.append(best_j)
        return rows, cols


# ---------------------------------------------------------------------------
# T3 - small object risk
# ---------------------------------------------------------------------------
def compute_small_object(prediction: ImagePrediction, small_area_px: int) -> tuple[float, dict[str, float]]:
    if not prediction.boxes:
        return 0.0, {"n_small": 0.0, "small_ratio": 0.0, "min_box_area_px": 0.0}
    areas = [b.area for b in prediction.boxes]
    n_small = sum(1 for a in areas if a < small_area_px)
    return float(n_small), {
        "n_small": float(n_small),
        "small_ratio": n_small / len(prediction.boxes),
        "min_box_area_px": min(areas),
        "n_pred": float(len(prediction.boxes)),
    }


# ---------------------------------------------------------------------------
# T4 - rare class
# ---------------------------------------------------------------------------
def compute_rare_class(prediction: ImagePrediction, taxonomy: Sequence[str],
                       rare_classes: Sequence[str], rare_weights: dict[str, float]) -> tuple[float, dict[str, float]]:
    rare_ids = {i for i, name in enumerate(taxonomy) if name in set(rare_classes)}
    if not rare_ids:
        return 0.0, {"n_rare_class": 0.0, "rare_weight": 0.0}
    hits = [b for b in prediction.boxes if b.cls in rare_ids]
    weight = 0.0
    for box in hits:
        name = taxonomy[box.cls] if box.cls < len(taxonomy) else str(box.cls)
        weight += rare_weights.get(name, 1.0)
    return weight, {"n_rare_class": float(len(hits)), "rare_weight": weight}


# ---------------------------------------------------------------------------
# T5 - context
# ---------------------------------------------------------------------------
def compute_context(meta: SampleMeta, hard_contexts: Sequence[str],
                    context_weights: dict[str, float]) -> tuple[float, dict[str, float]]:
    """Score the difficulty implied by the metadata (night, rain, fog...)."""
    score = 0.0
    hits: list[str] = []
    for key in ("timeofday", "weather", "scene"):
        value = str(meta.context.get(key, "")).strip().casefold()
        if not value or value == "undefined":
            continue
        if value in hard_contexts or key in hard_contexts:
            score += context_weights.get(value, 1.0)
            hits.append(f"{key}={value}")
    return score, {"context_score": score, "context_hard": 1.0 if hits else 0.0,
                   "context_tags": float(len(hits))}


# ---------------------------------------------------------------------------
# T6 - diversity (metadata strata)
# ---------------------------------------------------------------------------
def compute_diversity(meta: SampleMeta, stratum_counts: Counter) -> tuple[float, dict[str, float]]:
    """Rarity of the stratum the image belongs to (rare stratum = more diverse)."""
    key = meta.context_key
    total = sum(stratum_counts.values()) or 1
    count = stratum_counts.get(key, 0)
    # 1.0 for a unique stratum, 0.0 for the most frequent one.
    most = max(stratum_counts.values()) if stratum_counts else 1
    value = 1.0 - (count / most) if most else 0.0
    return value, {"stratum_size": float(count), "diversity": value,
                   "stratum_total": float(total)}


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def compute_signals(
    predictions: dict[str, ImagePrediction],
    metas: dict[str, SampleMeta],
    taxonomy: Sequence[str],
    *,
    box_measure_name: str = "margin",
    aggregation: str = "max",
    small_area_px: int = 32,
    rare_classes: Sequence[str] = (),
    rare_weights: dict[str, float] | None = None,
    hard_contexts: Sequence[str] = (),
    context_weights: dict[str, float] | None = None,
    secondary: dict[str, ImagePrediction] | None = None,
    stratum_counts: Counter | None = None,
) -> dict[str, ScoreSignals]:
    """Compute every raw signal for every image.

    ``stratum_counts`` may be passed in when the pool is scored in chunks: the
    diversity signal is defined against the *global* stratum distribution of
    the pool, so it must not be recomputed per chunk.
    """
    rare_weights = rare_weights or {}
    context_weights = context_weights or {}
    if stratum_counts is None:
        stratum_counts = Counter(meta.context_key for meta in metas.values())

    result: dict[str, ScoreSignals] = {}
    for image_id, meta in metas.items():
        prediction = predictions.get(image_id)
        if prediction is None:
            continue
        raw: dict[str, float] = {}
        raw["n_pred"] = float(prediction.n_pred)
        raw["max_conf"] = float(prediction.max_conf)

        unc_value, unc_details = compute_uncertainty(prediction, box_measure_name, aggregation)
        raw.update(unc_details)
        raw["uncertainty"] = unc_value

        dis_value, dis_details = compute_disagreement(prediction, (secondary or {}).get(image_id))
        raw.update(dis_details)
        raw["disagreement"] = dis_value

        small_value, small_details = compute_small_object(prediction, small_area_px)
        raw.update(small_details)
        raw["small_object"] = small_value

        rare_value, rare_details = compute_rare_class(prediction, taxonomy, rare_classes, rare_weights)
        raw.update(rare_details)
        raw["rare_class"] = rare_value

        ctx_value, ctx_details = compute_context(meta, hard_contexts, context_weights)
        raw.update(ctx_details)
        raw["context"] = ctx_value

        div_value, div_details = compute_diversity(meta, stratum_counts)
        raw.update(div_details)
        raw["diversity"] = div_value

        classes_pred = class_presence(prediction, taxonomy)
        meta_block: dict[str, Any] = {
            "group_id": meta.group_id,
            "scene": meta.context.get("scene", ""),
            "timeofday": meta.context.get("timeofday", ""),
            "weather": meta.context.get("weather", ""),
            "context_key": meta.context_key,
            "classes_pred": "|".join(classes_pred),
            "n_pred": float(prediction.n_pred),
            "max_conf": float(prediction.max_conf),
        }
        for name in classes_pred:
            meta_block["n_class_" + name] = float(
                sum(1 for b in prediction.boxes
                    if b.cls < len(taxonomy) and taxonomy[b.cls] == name)
            )

        result[image_id] = ScoreSignals(
            image_id=image_id,
            raw=raw,
            meta=meta_block,
            reason=_build_reason(raw, taxonomy, classes_pred),
        )
    return result


def _build_reason(raw: dict[str, float], taxonomy: Sequence[str],
                  classes_pred: Sequence[str] = ()) -> str:
    """Human readable explanation, stored in ``scores.csv``."""
    parts: list[str] = []
    parts.append(f"margin={raw.get('margin_max', 0.0):.3f}(n={int(raw.get('n_pred', 0))})")
    if raw.get("disagree_available"):
        parts.append(f"disagree={int(raw.get('disagree_box', 0))}miss,{int(raw.get('disagree_cls', 0))}cls")
    if raw.get("small_ratio"):
        parts.append(f"small={raw['small_ratio']:.2f}")
    if raw.get("n_rare_class"):
        parts.append(f"rare={int(raw['n_rare_class'])}")
    tags = raw.get("context_tags", 0.0)
    if tags:
        parts.append(f"ctx={int(tags)}")
    if classes_pred:
        parts.append("cls=" + ",".join(classes_pred))
    return " | ".join(parts)


def normalise_ranks(signals: dict[str, ScoreSignals], keys: Iterable[str]) -> None:
    """Fill ``signals[image].z[key]`` with rank-based normalisation in [0, 1].

    Rank normalisation is used instead of min-max because it is robust
    against the outliers produced by modern over-confident detectors.
    """
    keys = [k for k in keys]
    if not signals:
        return
    n = len(signals)
    for key in keys:
        ordered = sorted(signals.values(), key=lambda s: (s.raw.get(key, 0.0), s.image_id))
        for position, signal in enumerate(ordered):
            signal.z[key] = position / (n - 1) if n > 1 else 0.0


def aggregate_scores(signals: dict[str, ScoreSignals], weights: dict[str, float]) -> dict[str, float]:
    """Weighted sum of the normalised signals; returns the final score per image."""
    total_weight = sum(abs(w) for w in weights.values()) or 1.0
    scores: dict[str, float] = {}
    for image_id, signal in signals.items():
        value = 0.0
        for key, weight in weights.items():
            if weight == 0:
                continue
            value += weight * signal.z.get(key, 0.0)
        scores[image_id] = max(0.0, min(1.0, value / total_weight))
    return scores


def class_presence(prediction: ImagePrediction, taxonomy: Sequence[str]) -> list[str]:
    names: list[str] = []
    for box in prediction.boxes:
        if box.cls < len(taxonomy):
            name = taxonomy[box.cls]
            if name not in names:
                names.append(name)
    return names


def class_histogram(predictions: Iterable[ImagePrediction], taxonomy: Sequence[str]) -> Counter:
    counter: Counter = Counter()
    for prediction in predictions:
        for box in prediction.boxes:
            if box.cls < len(taxonomy):
                counter[taxonomy[box.cls]] += 1
    return counter


def entropy_of(distribution: Sequence[float]) -> float:
    return -sum(p * math.log(p) for p in distribution if p > 0)


def group_members_by_group(metas: dict[str, SampleMeta]) -> dict[str, list[str]]:
    mapping: dict[str, list[str]] = defaultdict(list)
    for image_id, meta in metas.items():
        mapping[meta.group_id].append(image_id)
    return {k: sorted(v) for k, v in mapping.items()}


def signal_summary(signals: dict[str, ScoreSignals]) -> dict[str, Any]:
    """Small statistics block used by the report."""
    if not signals:
        return {}
    summary: dict[str, Any] = {}
    for key in ("uncertainty", "disagreement", "small_object", "rare_class", "context", "diversity"):
        values = [s.raw.get(key, 0.0) for s in signals.values()]
        if values:
            summary[key] = {
                "min": min(values),
                "max": max(values),
                "mean": sum(values) / len(values),
            }
    return summary
