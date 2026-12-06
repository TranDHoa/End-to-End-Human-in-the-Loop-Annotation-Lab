"""Core pipeline of Module 5 (Pillar 3).

This is the part that barely changes: it orchestrates inference, scoring and
selection, then writes the artefacts. Changes in *what* is scored belong in the
scoring module; changes in *how* images are picked belong in the selection
module; changes in *what* is accepted belong in Pillar 2.

Flow
----
    config ──► Pillar 2 (load + validate pool)
            ──► inference (primary model, optional secondary model)
            ──► scoring (raw signals)
            ──► normalisation + aggregation (final score)
            ──► selection (guardrail, quota, rank, group closure)
            ──► artefacts (selected_images.csv, scores.csv, mining_report.md)
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from ..pillar_2_input_loader.loader import load_pool, selection_is_valid
from ..shared.config import ALConfig, taxonomy_from
from ..shared.types import ALRequest, ImagePrediction, RunResult, SampleMeta
from .artifacts import build_score_rows, write_meta, write_rankings, write_scores, write_selection
from .inference import build_detector
from .reporting import build_report
from .scoring.selectors import check_quotas, select_batch
from .scoring.signals import aggregate_scores, compute_signals, normalise_ranks

SIGNAL_KEYS = ["uncertainty", "disagreement", "small_object", "rare_class", "context", "diversity"]


def _run_inference(detector, samples: list[SampleMeta], *, label: str) -> dict[str, ImagePrediction]:
    """Run the detector over the pool and report progress."""
    predictions: dict[str, ImagePrediction] = {}
    total = len(samples)
    started = time.time()
    for position, sample in enumerate(samples, start=1):
        try:
            predictions[sample.image_id] = detector.predict(sample.image_path)
        except (OSError, RuntimeError, ValueError) as exc:
            predictions[sample.image_id] = ImagePrediction(image_id=sample.image_id,
                                                          model_id=detector.model_id)
            if position == 1:
                print(f"[TV5] warning: inference failed on {sample.image_id}: {exc}")
        if position % 500 == 0 or position == total:
            elapsed = time.time() - started
            rate = position / elapsed if elapsed else 0.0
            print(f"[TV5] {label}: {position}/{total} images ({rate:.1f} img/s)", flush=True)
    return predictions


def _rare_weights(config: ALConfig, taxonomy: list[str]) -> dict[str, float]:
    """Weight of a class in the rare-class signal.

    Rarer classes (lower presence in the pool) get a higher weight. The
    weights are derived from the taxonomy order and the configured rare list;
    no dataset statistics are hard-coded.
    """
    weights: dict[str, float] = {}
    rare = set(config.scoring.rare_classes)
    if not rare:
        return weights
    total = max(1, len(taxonomy))
    for index, name in enumerate(taxonomy):
        if name in rare:
            weights[name] = 1.0 + (total - index) / total
    return weights


def _context_weights(config: ALConfig) -> dict[str, float]:
    weights: dict[str, float] = {}
    for name in config.scoring.hard_contexts:
        weights[name] = 1.0
    return weights


def run_round(config: ALConfig, request: ALRequest) -> RunResult:
    """Execute one full Active Learning round."""
    started = time.time()
    warnings: list[str] = []
    errors: list[str] = []

    # --- Pillar 2 --------------------------------------------------------
    bundle = load_pool(config, load_evaluation=False)
    warnings.extend(bundle.warnings)
    pool = bundle.pool
    metas: dict[str, SampleMeta] = pool.by_id()
    samples = pool.samples
    taxonomy = pool.taxonomy or taxonomy_from(config.dataset)[0]

    if config.limit_images:
        samples = samples[: config.limit_images]
        warnings.append(f"limit_images={config.limit_images}: only the first {len(samples)} pool images were scored")

    if len(samples) < config.budget.k:
        warnings.append(
            f"the pool holds {len(samples)} images but K={config.budget.k}; the batch will be smaller"
        )

    # --- inference --------------------------------------------------------
    if config.primary is None:
        raise ValueError("no primary model configured; cannot score the pool")
    primary = build_detector(config.primary, root=Path(config.dataset.root), n_classes=len(taxonomy))
    predictions = _run_inference(primary, samples, label="primary")
    primary.info()

    secondary_predictions: dict[str, ImagePrediction] = {}
    secondary_id = ""
    if config.secondary is not None and config.secondary.enabled:
        if config.scoring.weights.disagreement <= 0:
            warnings.append("a secondary model is configured but the disagreement weight is 0")
        try:
            secondary = build_detector(config.secondary, root=Path(config.dataset.root), n_classes=len(taxonomy))
            secondary_predictions = _run_inference(secondary, samples, label="secondary")
            secondary_id = secondary.id
        except (FileNotFoundError, RuntimeError) as exc:
            warnings.append(f"secondary model unavailable ({exc}); the disagreement signal is disabled")
            config.scoring.weights.disagreement = 0.0
    elif config.scoring.weights.disagreement > 0:
        warnings.append("no secondary model configured; the disagreement signal is disabled")
        config.scoring.weights.disagreement = 0.0

    # --- scoring ----------------------------------------------------------
    signals = compute_signals(
        predictions,
        metas,
        taxonomy,
        box_measure_name=config.scoring.box_measure,
        aggregation=config.scoring.aggregation,
        small_area_px=config.scoring.small_area_px or config.dataset.small_area_px,
        rare_classes=config.scoring.rare_classes,
        rare_weights=_rare_weights(config, taxonomy),
        hard_contexts=config.scoring.hard_contexts,
        context_weights=_context_weights(config),
        secondary=secondary_predictions or None,
    )
    # only the images that were actually scored
    signals = {k: v for k, v in signals.items() if k in {s.image_id for s in samples}}

    active_weights = {k: v for k, v in config.scoring.weights.as_dict().items() if v != 0}
    normalise_ranks(signals, active_weights.keys())
    scores = aggregate_scores(signals, active_weights)

    # --- selection -------------------------------------------------------
    selection = select_batch(
        signals, metas, scores,
        budget=config.budget.k,
        class_quota=config.quotas.classes,
        context_quota=config.quotas.context,
        context_max=config.quotas.context_max,
        taxonomy=taxonomy,
        min_predictions=config.guardrails.min_predictions,
        no_signal_conf=config.guardrails.no_signal_conf,
        unlearnable_small_ratio=config.guardrails.unlearnable_small_ratio,
        drop_empty=config.guardrails.drop_empty,
        max_per_stratum=config.diversity.max_per_stratum,
    )
    selected = selection["selected"]
    stats = selection["stats"]

    ok, problems = selection_is_valid(selected, bundle)
    if not ok:
        errors.extend(problems)
    quota_problems = check_quotas(
        selected, metas, signals,
        class_quota=config.quotas.classes,
        context_quota=config.quotas.context,
        context_max=config.quotas.context_max,
        taxonomy=taxonomy,
    )
    if quota_problems:
        warnings.append("quota not fully satisfied: " + "; ".join(quota_problems))

    # --- artefacts --------------------------------------------------------
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    selection_file = output_dir / "selected_images.csv"
    scores_file = output_dir / "scores.csv"
    report_file = output_dir / "mining_report.md"
    meta_file = output_dir / "run_meta.json"

    write_selection(selection_file, selected)

    taxonomy_digest = config.taxonomy_digest()
    rows = build_score_rows(
        signals, scores, metas, selected,
        model_id=config.primary.id,
        model2_id=secondary_id,
        score_def_version=config.score_def_version,
        config_sha256=config.digest,
        taxonomy_sha256=taxonomy_digest,
        seed=config.seed,
        imgsz=config.primary.imgsz,
        conf_thresh=config.primary.conf_thresh,
        nms_iou=config.primary.iou_thresh,
    )
    write_scores(scores_file, rows)

    if config.raw.get("output", {}).get("write_rankings", True):
        write_rankings(output_dir / "rankings" / "full.csv", rows)

    report = build_report(
        config,
        signals=signals, scores=scores, selected=selected, metas=metas, stats=stats,
        warnings=warnings, errors=errors,
    )
    from ..shared.io_utils import atomic_text

    atomic_text(report_file, report)

    runtime = round(time.time() - started, 2)
    meta_payload: dict[str, Any] = {
        **config.provenance(),
        "primary_model": config.primary.id,
        "primary_model_path": config.primary.path,
        "secondary_model": secondary_id or None,
        "n_pool_candidates": len(samples),
        "n_scored": len(signals),
        "n_selected": len(selected),
        "n_group_expanded": stats.get("n_group_expanded", 0),
        "n_rejected": stats.get("n_rejected", 0),
        "n_flagged": stats.get("n_flagged", 0),
        "n_eligible": stats.get("n_eligible", 0),
        "n_reserved": stats.get("n_reserved", 0),
        "overflow_vs_budget": stats.get("overflow_vs_budget", 0),
        "budget_k": config.budget.k,
        "runtime_sec": runtime,
        "dataset_info": pool.dataset_info,
        "selection_stats": {k: v for k, v in stats.items() if k != "flags"},
        "flags": stats.get("flags", {}),
        "warnings": warnings,
        "errors": errors,
        "output_dir": str(output_dir),
    }
    write_meta(meta_file, meta_payload)

    return RunResult(
        ok=not errors,
        round=config.round,
        dataset_id=config.dataset_id,
        output_dir=str(output_dir),
        selected_count=len(selected),
        selected_file=str(selection_file),
        scores_file=str(scores_file),
        report_file=str(report_file),
        manifest_file=str(meta_file),
        stats=meta_payload,
        errors=errors,
        warnings=warnings,
    )
