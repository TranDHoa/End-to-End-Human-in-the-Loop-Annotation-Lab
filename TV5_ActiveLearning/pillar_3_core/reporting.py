"""Reporting: produce the human readable mining report (Pillar 3).

The report is a deliverable, not a debug dump: it must explain *why* the
images were selected, and it must state its own limitations.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from ..shared.config import ALConfig
from ..shared.types import SampleMeta, ScoreSignals


def _fmt_pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def build_report(
    config: ALConfig,
    *,
    signals: dict[str, ScoreSignals],
    scores: dict[str, float],
    selected: Sequence[str],
    metas: dict[str, SampleMeta],
    stats: dict[str, Any],
    warnings: Sequence[str] = (),
    errors: Sequence[str] = (),
    top_n: int = 50,
) -> str:
    """Render ``mining_report.md``."""
    taxonomy = _taxonomy(config)
    lines: list[str] = []
    add = lines.append

    add(f"# Active Learning - Mining Report (round {config.round})")
    add("")
    add(f"- **Dataset**: `{config.dataset_id}` (adapter `{config.dataset.adapter}`)")
    add(f"- **Run id**: `{config.run_id}`")
    add(f"- **Budget K**: {config.budget.k}")
    add(f"- **Seed**: {config.seed}")
    add(f"- **Score definition**: `{config.score_def_version}`")
    add(f"- **Config sha256**: `{config.digest[:16]}...`")
    add("")

    # --- 1. method --------------------------------------------------------
    add("## 1. Method")
    add("")
    add("### 1.1 Signals")
    add("")
    add("| id | signal | weight | description |")
    add("|---|---|---|---|")
    descriptions = {
        "uncertainty": "margin / entropy / least-confidence over the predicted boxes (aggregation: "
                       f"`{config.scoring.aggregation}`)",
        "disagreement": "mismatch between the two detectors (Hungarian matching on IoU)",
        "small_object": "risk of unlearnably small objects",
        "rare_class": "presence of classes that are rare in the pool",
        "context": "difficult scene / time of day / weather",
        "diversity": "rarity of the metadata stratum",
    }
    for key, weight in config.scoring.weights.as_dict().items():
        add(f"| T | `{key}` | {weight:.2f} | {descriptions.get(key, '')} |")
    add("")
    add(f"Box measure: `{config.scoring.box_measure}`; normalisation: `{config.scoring.normalise}` "
        "(rank based, robust against detector over-confidence).")
    add("")
    add("### 1.2 Selection pipeline")
    add("")
    add("```text")
    add("guardrail -> quota -> rank&cut -> leakage-group closure -> re-check")
    add("```")
    add("")
    add(f"- Guardrail: drop images with < {config.guardrails.min_predictions} prediction(s) or "
        f"max confidence < {config.guardrails.no_signal_conf}; flag images with small-object ratio > "
        f"{config.guardrails.unlearnable_small_ratio} as `needs_senior_review`.")
    if config.quotas.classes:
        add("- Class quota: " + ", ".join(f"`{k}` >= {_fmt_pct(v)}" for k, v in config.quotas.classes.items()))
    if config.quotas.context:
        add("- Context quota: " + ", ".join(f"`{k}` >= {_fmt_pct(v)}" for k, v in config.quotas.context.items()))
    if config.quotas.context_max:
        add("- Context ceiling: " + ", ".join(f"`{k}` <= {_fmt_pct(v)}" for k, v in config.quotas.context_max.items()))
    add("")

    # --- 2. statistics ----------------------------------------------------
    add("## 2. Round statistics")
    add("")
    add("| metric | value |")
    add("|---|---|")
    add(f"| candidate pool | {len(metas)} |")
    add(f"| eligible after guardrail | {stats.get('n_eligible', 0)} |")
    add(f"| rejected by guardrail | {stats.get('n_rejected', 0)} |")
    add(f"| flagged for senior review | {stats.get('n_flagged', 0)} |")
    add(f"| reserved by quota | {stats.get('n_reserved', 0)} |")
    add(f"| selected | {stats.get('n_selected', 0)} |")
    add(f"| added by leakage-group closure | {stats.get('n_group_expanded', 0)} |")
    add(f"| overflow vs budget | {stats.get('overflow_vs_budget', 0)} |")
    add("")

    # --- 3. top-5 justification ------------------------------------------
    add("## 3. Why the top 5 (mandatory justification)")
    add("")
    ranked = sorted(selected, key=lambda i: (-scores.get(i, 0.0), i))
    for position, image_id in enumerate(ranked[:5], start=1):
        signal = signals.get(image_id)
        meta = metas.get(image_id)
        if signal is None:
            continue
        add(f"### #{position} - `{image_id}`")
        add("")
        raw = signal.raw
        add(f"- **Score**: {scores.get(image_id, 0.0):.4f} (rank "
            f"{_rank_of(selected, scores, image_id)} of {len(selected)})")
        add(f"- **Uncertainty**: max margin {raw.get('margin_max', 0.0):.3f} "
            f"(top-1 vs top-2 class), {int(raw.get('n_pred', 0))} predicted boxes, "
            f"max confidence {raw.get('max_conf', 0.0):.3f}")
        if raw.get("disagree_available"):
            add(f"- **Model disagreement**: {int(raw.get('disagree_box', 0))} unmatched box(es), "
                f"{int(raw.get('disagree_cls', 0))} class mismatch(es), "
                f"IoU deficit {raw.get('disagree_iou', 0.0):.3f}")
        else:
            add("- **Model disagreement**: not available (no second model configured)")
        if raw.get("small_ratio"):
            add(f"- **Small objects**: {int(raw.get('n_small', 0))} box(es) below "
                f"{config.scoring.small_area_px}px (ratio {raw.get('small_ratio', 0.0):.2f})")
        if signal.meta.get("classes_pred"):
            add(f"- **Classes predicted**: {signal.meta['classes_pred'].replace('|', ', ')}")
        if meta is not None:
            add(f"- **Context**: {meta.context.get('scene', '')} / {meta.context.get('timeofday', '')} / "
                f"{meta.context.get('weather', '')}")
        add(f"- **Why it is a hard case**: {signal.reason}")
        if image_id in stats.get("flags", {}):
            add(f"- **Guardrail**: {stats['flags'][image_id]}")
        add("")

    # --- 4. top table -----------------------------------------------------
    add(f"## 4. Top {top_n} of the batch")
    add("")
    add("| rank | image_id | score | margin | disagreement | small_ratio | classes | context |")
    add("|---|---|---|---|---|---|---|---|")
    for position, image_id in enumerate(ranked[:top_n], start=1):
        signal = signals.get(image_id)
        if signal is None:
            continue
        raw = signal.raw
        meta = metas.get(image_id)
        add(f"| {position} | `{image_id}` | {scores.get(image_id, 0.0):.4f} | "
            f"{raw.get('margin_max', 0.0):.3f} | "
            f"{int(raw.get('disagree_box', 0))}miss/{int(raw.get('disagree_cls', 0))}cls | "
            f"{raw.get('small_ratio', 0.0):.2f} | "
            f"{signal.meta.get('classes_pred', '')} | "
            f"{meta.context.get('scene', '')}/{meta.context.get('timeofday', '')}/"
            f"{meta.context.get('weather', '')} |" if meta else "| |")
    add("")

    # --- 5. coverage ------------------------------------------------------
    add("## 5. Coverage of the batch")
    add("")
    class_counter: Counter = Counter()
    context_counter: Counter = Counter()
    for image_id in selected:
        signal = signals.get(image_id)
        if signal:
            for name in str(signal.meta.get("classes_pred", "")).split("|"):
                if name:
                    class_counter[name] += 1
        meta = metas.get(image_id)
        if meta:
            context_counter[meta.context.get("timeofday", "")] += 1
    add("### 5.1 Classes present in the batch")
    add("")
    add("| class | images | share of batch |")
    add("|---|---|---|")
    total = len(selected) or 1
    for name in taxonomy:
        count = class_counter.get(name, 0)
        add(f"| {name} | {count} | {_fmt_pct(count / total)} |")
    add("")
    add("### 5.2 Time of day")
    add("")
    add("| timeofday | images | share |")
    add("|---|---|---|")
    for name, count in sorted(context_counter.items()):
        add(f"| {name} | {count} | {_fmt_pct(count / total)} |")
    add("")

    # --- 6. limitations ---------------------------------------------------
    add("## 6. Limitations and risks")
    add("")
    add("- Active Learning proposes *hypotheses* about model errors; only the human label is ground truth.")
    if not config.secondary:
        add("- **No second model**: the disagreement signal is disabled; only T1/T3/T4/T5/T6 are used.")
    add(f"- **Model coupling**: the scores are attached to a specific checkpoint "
        f"(`{config.primary.id if config.primary else 'n/a'}`); if the model changes, the ranking must be "
        "recomputed - annotated data outlives the model that selected it.")
    add("- Leakage groups are derived from perceptual hashes; they cover near-duplicates, not every possible leak.")
    add("- Quota targets are engineering heuristics, not proven optimal; they are re-evaluated every round.")
    if stats.get("overflow_vs_budget"):
        add(f"- The batch exceeds K by {stats['overflow_vs_budget']} image(s) because of the leakage-group closure.")
    add("")

    # --- 7. reproduction --------------------------------------------------
    add("## 7. Reproduction")
    add("")
    add("```bash")
    add(f"python TV5_ActiveLearning/scripts/run_module5.py --dataset {config.dataset_id} "
        f"--round {config.round} --budget-k {config.budget.k} --seed {config.seed}")
    add("```")
    add("")
    add(f"Configuration digest: `{config.digest}`")
    add(f"Score definition version: `{config.score_def_version}`")
    add("")

    if warnings:
        add("## 8. Warnings")
        add("")
        for message in warnings:
            add(f"- {message}")
        add("")
    if errors:
        add("## 9. Errors")
        add("")
        for message in errors:
            add(f"- {message}")
        add("")

    return "\n".join(lines) + "\n"


def _taxonomy(config: ALConfig) -> list[str]:
    from ..shared.config import taxonomy_from

    try:
        names, _ = taxonomy_from(config.dataset)
        return names
    except Exception:
        return []


def _rank_of(selected: Sequence[str], scores: dict[str, float], image_id: str) -> int:
    ordered = sorted(selected, key=lambda i: (-scores.get(i, 0.0), i))
    try:
        return ordered.index(image_id) + 1
    except ValueError:
        return 0


def write_report(path: Path, content: str) -> None:
    from ...shared.io_utils import atomic_text

    atomic_text(Path(path), content)
