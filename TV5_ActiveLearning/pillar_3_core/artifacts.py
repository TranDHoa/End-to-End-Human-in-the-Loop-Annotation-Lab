"""Artefact writing (Pillar 3).

The artefact layout follows the repository convention documented in
``README.md``::

    TV5_ActiveLearning_TMP/outputs/round_N/
    ├── selected_images.csv    # hand-off file for scripts/04_update_al_round.py
    ├── scores.csv             # score of EVERY pool image, with the reason
    ├── mining_report.md       # human readable justification
    ├── rankings/              # optional full ranking
    └── run_meta.json          # provenance
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from ..shared.io_utils import write_csv, write_json
from ..shared.types import SampleMeta, ScoreSignals

SELECTION_FIELDS = ["image_id"]
SCORES_FIELDS = [
    # identity
    "image_id", "group_id", "scene", "timeofday", "weather",
    # T1 uncertainty
    "unc_margin_max", "unc_margin_sum", "unc_margin_mean",
    "unc_entropy_max", "unc_leastconf_max", "n_pred", "max_conf",
    # T2 disagreement
    "disagree_box", "disagree_cls", "disagree_iou", "disagree_available",
    # T3 small objects
    "n_small", "small_ratio", "min_box_area_px",
    # T4 rare class
    "classes_pred", "n_rare_class", "rare_weight",
    # T5 context
    "context_hard", "context_score",
    # T6 diversity
    "diversity", "stratum_size",
    # result
    "score", "rank", "selected", "reason",
    # provenance
    "model_id", "model2_id", "score_def_version", "config_sha256",
    "taxonomy_sha256", "seed", "imgsz", "conf_thresh", "nms_iou",
]


def write_selection(path: Path, selected: Sequence[str]) -> None:
    """Write the hand-off file. One column, one row per image (script 04 format)."""
    write_csv(Path(path), ({"image_id": image_id} for image_id in selected), SELECTION_FIELDS)


def build_score_rows(
    signals: dict[str, ScoreSignals],
    scores: dict[str, float],
    metas: dict[str, SampleMeta],
    selected: Sequence[str],
    *,
    model_id: str,
    model2_id: str,
    score_def_version: str,
    config_sha256: str,
    taxonomy_sha256: str,
    seed: int,
    imgsz: int,
    conf_thresh: float,
    nms_iou: float,
) -> list[dict[str, Any]]:
    """Build the rows of ``scores.csv`` (one row per pool image)."""
    chosen = set(selected)
    ordered = sorted(signals.values(), key=lambda s: (-scores.get(s.image_id, 0.0), s.image_id))
    rows: list[dict[str, Any]] = []
    for rank, signal in enumerate(ordered, start=1):
        raw = signal.raw
        meta = signal.meta
        rows.append({
            "image_id": signal.image_id,
            "group_id": meta.get("group_id", ""),
            "scene": meta.get("scene", ""),
            "timeofday": meta.get("timeofday", ""),
            "weather": meta.get("weather", ""),
            "unc_margin_max": f"{raw.get('margin_max', 0.0):.6f}",
            "unc_margin_sum": f"{raw.get('margin_sum', 0.0):.6f}",
            "unc_margin_mean": f"{raw.get('margin_mean', 0.0):.6f}",
            "unc_entropy_max": f"{raw.get('entropy_max', 0.0):.6f}",
            "unc_leastconf_max": f"{raw.get('leastconf_max', 0.0):.6f}",
            "n_pred": int(raw.get("n_pred", 0)),
            "max_conf": f"{raw.get('max_conf', 0.0):.6f}",
            "disagree_box": int(raw.get("disagree_box", 0)),
            "disagree_cls": int(raw.get("disagree_cls", 0)),
            "disagree_iou": f"{raw.get('disagree_iou', 0.0):.6f}",
            "disagree_available": int(raw.get("disagree_available", 0)),
            "n_small": int(raw.get("n_small", 0)),
            "small_ratio": f"{raw.get('small_ratio', 0.0):.6f}",
            "min_box_area_px": f"{raw.get('min_box_area_px', 0.0):.2f}",
            "classes_pred": meta.get("classes_pred", ""),
            "n_rare_class": int(raw.get("n_rare_class", 0)),
            "rare_weight": f"{raw.get('rare_weight', 0.0):.6f}",
            "context_hard": int(raw.get("context_hard", 0)),
            "context_score": f"{raw.get('context_score', 0.0):.6f}",
            "diversity": f"{raw.get('diversity', 0.0):.6f}",
            "stratum_size": int(raw.get("stratum_size", 0)),
            "score": f"{scores.get(signal.image_id, 0.0):.6f}",
            "rank": rank,
            "selected": 1 if signal.image_id in chosen else 0,
            "reason": signal.reason,
            "model_id": model_id,
            "model2_id": model2_id,
            "score_def_version": score_def_version,
            "config_sha256": config_sha256,
            "taxonomy_sha256": taxonomy_sha256,
            "seed": seed,
            "imgsz": imgsz,
            "conf_thresh": conf_thresh,
            "nms_iou": nms_iou,
        })
    return rows


def write_scores(path: Path, rows: list[dict[str, Any]]) -> None:
    write_csv(Path(path), rows, SCORES_FIELDS)


RANKING_FIELDS = ["rank", "image_id", "score", "selected", "reason"]


def write_rankings(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write the compact full ranking (a projection of ``scores.csv``)."""
    projected = [{key: row.get(key, "") for key in RANKING_FIELDS} for row in rows]
    write_csv(Path(path), projected, RANKING_FIELDS)


def write_meta(path: Path, meta: dict[str, Any]) -> None:
    write_json(Path(path), meta)
