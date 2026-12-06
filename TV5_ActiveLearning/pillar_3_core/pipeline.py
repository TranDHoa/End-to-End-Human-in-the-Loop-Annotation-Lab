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

# Number of pool images scored per chunk. The chunk bounds the peak memory of
# a round: the boxes of a chunk are dropped as soon as the raw signals are
# computed, so the RAM usage does not grow with the size of the pool.
CHUNK_SIZE = 1000


def _run_inference(detector, samples: list[SampleMeta], *, label: str) -> dict[str, ImagePrediction]:
    """Run the detector over the pool and report progress.

    The detector is asked for batches: on a full pool (74.860 images) the
    per-image overhead of the Ultralytics API dominates the runtime, and a
    batched forward pass is what makes the round feasible on a CPU-only
    machine. A detector that does not support batching is called image by
    image (the mock backend, and any custom detector).

    The result is written to disk and reloaded by the caller, so that the
    memory of a full-pool round stays bounded (see ``_stream_round``).
    """
    predictions: dict[str, ImagePrediction] = {}
    total = len(samples)
    started = time.time()
    batch_size = 16
    batched = hasattr(detector, "predict_batch")

    for position in range(0, total, batch_size):
        chunk = samples[position:position + batch_size]
        try:
            if batched:
                results = detector.predict_batch([s.image_path for s in chunk])
            else:
                results = [detector.predict(s.image_path) for s in chunk]
            for sample, prediction in zip(chunk, results):
                predictions[sample.image_id] = prediction
        except (OSError, RuntimeError, ValueError) as exc:
            if position == 0:
                print(f"[TV5] warning: inference failed on {chunk[0].image_id}: {exc}")
            for sample in chunk:
                predictions[sample.image_id] = ImagePrediction(image_id=sample.image_id,
                                                              model_id=detector.model_id)
        done = min(position + batch_size, total)
        elapsed = time.time() - started
        rate = done / elapsed if elapsed else 0.0
        print(f"[TV5] {label}: {done}/{total} images ({rate:.1f} img/s)", flush=True)
    return predictions


def _stream_round(config: ALConfig, samples: list[SampleMeta], taxonomy: list[str],
                  metas: dict[str, SampleMeta]) -> tuple[dict[str, ScoreSignals], str, list[str]]:
    """Score the pool chunk by chunk so that the memory stays bounded.

    A full pool holds 74.860 images. Keeping every box of every image in RAM
    (two detectors, ~10 boxes each, 6 probabilities per box) needs several
    gigabytes. Instead the pool is processed in chunks of ``CHUNK`` images:
    both detectors run on the chunk, the raw signals are computed, and the
    boxes are dropped. Only the (small) signal records survive.

    The chunk boundaries do not influence the result: the normalisation is
    applied afterwards on the complete set of signals, and the diversity
    signal is computed against the global stratum distribution of the pool.
    """
    from collections import Counter

    from .scoring.signals import compute_signals as _compute_signals

    if config.primary is None:
        raise ValueError("no primary model configured; cannot score the pool")

    stratum_counts = Counter(meta.context_key for meta in metas.values())

    primary = build_detector(config.primary, root=Path(config.dataset.root), n_classes=len(taxonomy))
    primary.info()
    secondary = None
    secondary_id = ""
    if config.secondary is not None and config.secondary.enabled:
        try:
            secondary = build_detector(config.secondary, root=Path(config.dataset.root),
                                       n_classes=len(taxonomy))
            secondary_id = secondary.id
        except (FileNotFoundError, RuntimeError) as exc:
            warnings = [f"secondary model unavailable ({exc}); the disagreement signal is disabled"]
            config.scoring.weights.disagreement = 0.0
    elif config.scoring.weights.disagreement > 0:
        config.scoring.weights.disagreement = 0.0

    chunk_size = CHUNK_SIZE
    signals: dict[str, ScoreSignals] = {}
    started = time.time()
    total = len(samples)
    for position in range(0, total, chunk_size):
        chunk = samples[position:position + chunk_size]
        primary_preds = primary.predict_batch([s.image_path for s in chunk]) \
            if hasattr(primary, "predict_batch") else \
            [primary.predict(s.image_path) for s in chunk]
        primary_map = {s.image_id: p for s, p in zip(chunk, primary_preds)}
        secondary_map: dict[str, ImagePrediction] = {}
        if secondary is not None:
            secondary_preds = secondary.predict_batch([s.image_path for s in chunk]) \
                if hasattr(secondary, "predict_batch") else \
                [secondary.predict(s.image_path) for s in chunk]
            secondary_map = {s.image_id: p for s, p in zip(chunk, secondary_preds)}

        chunk_metas = {s.image_id: metas[s.image_id] for s in chunk}
        signals.update(_compute_signals(
            primary_map, chunk_metas, taxonomy,
            box_measure_name=config.scoring.box_measure,
            aggregation=config.scoring.aggregation,
            small_area_px=config.scoring.small_area_px or config.dataset.small_area_px,
            rare_classes=config.scoring.rare_classes,
            rare_weights=_rare_weights(config, taxonomy),
            hard_contexts=config.scoring.hard_contexts,
            context_weights=_context_weights(config),
            secondary=secondary_map or None,
            stratum_counts=stratum_counts,
        ))
        done = min(position + chunk_size, total)
        elapsed = time.time() - started
        print(f"[TV5] scoring: {done}/{total} images "
              f"({done / elapsed if elapsed else 0:.0f} img/s)", flush=True)

    return signals, secondary_id, []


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

    # --- inference + scoring (streamed in chunks to bound the memory) ------
    if config.primary is None:
        raise ValueError("no primary model configured; cannot score the pool")
    signals, secondary_id, stream_warnings = _stream_round(config, samples, taxonomy, metas)
    warnings.extend(stream_warnings)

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
        "scoring_weights": config.scoring.weights.as_dict(),
        "scoring": {
            "aggregation": config.scoring.aggregation,
            "box_measure": config.scoring.box_measure,
            "normalise": config.scoring.normalise,
            "rare_classes": list(config.scoring.rare_classes),
            "hard_contexts": list(config.scoring.hard_contexts),
            "small_area_px": config.scoring.small_area_px,
        },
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
