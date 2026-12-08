"""Selection stage (Pillar 3): guardrails, quotas, group closure, ranking.

Order of operations (this order matters and is asserted by the unit tests):

1. **guardrail** - drop images that carry no usable signal (no prediction,
   the model is dead on the image); flag images that a human probably cannot
   annotate (too many unlearnably small objects).
2. **quota**   - reserve a minimum share of the batch for rare classes and
   for hard contexts, and a maximum share for noisy strata.
3. **group closure** - add every pool image that belongs to a leakage group
   already touched by the selection. This is a hard requirement of
   ``scripts/04_update_al_round.py``.
4. **rank & cut** - sort by (score DESC, image_id ASC) and cut at K.
5. **re-check**  - quotas and the group closure are validated again after the
   cut; problems are reported, never silently ignored.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Sequence

from ...shared.types import SampleMeta, ScoreSignals


def apply_guardrails(
    signals: dict[str, ScoreSignals],
    metas: dict[str, SampleMeta],
    *,
    min_predictions: int = 1,
    no_signal_conf: float = 0.05,
    unlearnable_small_ratio: float = 0.60,
    drop_empty: bool = True,
) -> tuple[list[str], list[str], dict[str, str]]:
    """Split the pool into eligible / rejected / flagged images.

    Returns ``(eligible, rejected, flags)`` where ``flags`` maps an image id
    to a warning tag (``needs_senior_review`` ...).
    """
    eligible: list[str] = []
    rejected: list[str] = []
    flags: dict[str, str] = {}

    for image_id in sorted(signals):
        signal = signals[image_id]
        n_pred = int(signal.raw.get("n_pred", 0))
        max_conf = float(signal.raw.get("max_conf", 0.0))
        small_ratio = float(signal.raw.get("small_ratio", 0.0))

        if drop_empty and n_pred < min_predictions:
            rejected.append(image_id)
            continue
        if max_conf and max_conf < no_signal_conf:
            rejected.append(image_id)
            continue
        if small_ratio > unlearnable_small_ratio:
            flags[image_id] = "needs_senior_review"
        eligible.append(image_id)
    return eligible, rejected, flags


def _matches_context(meta: SampleMeta, context_name: str) -> bool:
    """Does the image belong to the requested context slice?

    ``context_name`` may be a plain value (``night``), a ``field=value`` pair
    (``weather=rainy``) or a group name (``bad_weather``).
    """
    name = context_name.casefold()
    if "=" in name:
        key, _, value = name.partition("=")
        return str(meta.context.get(key, "")).casefold() == value
    groups = {
        "bad_weather": {"rainy", "snowy", "foggy", "overcast"},
        "night": {"night", "dawn/dusk"},
        "difficult": {"night", "dawn/dusk", "rainy", "snowy", "foggy"},
    }
    if name in groups:
        return (str(meta.context.get("weather", "")).casefold() in groups[name]
                or str(meta.context.get("timeofday", "")).casefold() in groups[name])
    for value in meta.context.values():
        if str(value).casefold() == name:
            return True
    return False


def apply_quota(
    candidates: Sequence[str],
    signals: dict[str, ScoreSignals],
    metas: dict[str, SampleMeta],
    *,
    class_quota: dict[str, float] | None = None,
    context_quota: dict[str, float] | None = None,
    context_max: dict[str, float] | None = None,
    budget: int,
    taxonomy: Sequence[str] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Reserve part of the batch for rare classes and hard contexts.

    The returned list contains the *reserved* images (at least
    ``quota * budget`` per stratum, rounded up). The remaining budget is
    filled later by the global ranking.
    """
    class_quota = class_quota or {}
    context_quota = context_quota or {}
    context_max = context_max or {}
    taxonomy = list(taxonomy or [])

    reserved: list[str] = []
    stats: dict[str, Any] = {"reserved": {}, "reasons": {}}

    # --- class quota -------------------------------------------------------
    for class_name, share in class_quota.items():
        if share <= 0 or not taxonomy:
            continue
        try:
            class_id = taxonomy.index(class_name)
        except ValueError:
            continue
        target = int(round(share * budget))
        if target <= 0:
            continue
        holders = [c for c in candidates
                   if int(signals[c].meta.get("n_class_" + class_name, 0)) > 0]
        if not holders:
            holders = [c for c in candidates
                       if class_name in str(signals[c].meta.get("classes_pred", "")).split("|")]
        chosen = holders[:target]
        for image_id in chosen:
            if image_id not in reserved:
                reserved.append(image_id)
                stats["reasons"][image_id] = f"quota:{class_name}"
        stats["reserved"][f"class:{class_name}"] = len(chosen)

    # --- context quota -----------------------------------------------------
    for context_name, share in context_quota.items():
        if share <= 0:
            continue
        target = int(round(share * budget))
        holders = [c for c in candidates
                   if _matches_context(metas[c], context_name)]
        chosen = holders[:target]
        for image_id in chosen:
            if image_id not in reserved:
                reserved.append(image_id)
                stats["reasons"][image_id] = f"quota:context:{context_name}"
        stats["reserved"][f"context:{context_name}"] = len(chosen)

    # --- context ceiling ---------------------------------------------------
    if context_max:
        for context_name, share in context_max.items():
            if share <= 0:
                continue
            ceiling = int(round(share * budget))
            holders = [c for c in candidates if _matches_context(metas[c], context_name)]
            if len(holders) <= ceiling:
                continue
            ranked = sorted(holders, key=lambda c: (-signals[c].z.get("score", 0.0), c))
            drop = set(ranked[ceiling:])
            candidates = [c for c in candidates if c not in drop or c in reserved]
            stats.setdefault("capped", {})[context_name] = len(drop)

    return reserved, stats


def expand_groups(selected: Sequence[str], image_to_members: dict[str, list[str]]) -> tuple[list[str], list[str]]:
    """Close the selection over the leakage groups.

    ``image_to_members`` maps an image id to every image of its leakage group
    (including itself). Returns ``(closed_selection, added_ids)``; the added
    images are reported explicitly, because the batch may grow beyond K.
    """
    chosen = set(selected)
    added: list[str] = []
    for image_id in sorted(list(chosen)):
        for member in image_to_members.get(image_id, [image_id]):
            if member not in chosen:
                chosen.add(member)
                added.append(member)
    return sorted(chosen), sorted(added)


def _group_index(metas: dict[str, SampleMeta]) -> dict[str, list[str]]:
    """Map every image id to the full list of images of its leakage group."""
    by_group: dict[str, list[str]] = defaultdict(list)
    for image_id, meta in metas.items():
        by_group[meta.group_id].append(image_id)
    members = {g: sorted(v) for g, v in by_group.items()}
    image_to_members: dict[str, list[str]] = {}
    for group_members in members.values():
        for image_id in group_members:
            image_to_members[image_id] = group_members
    return image_to_members


def select_batch(
    signals: dict[str, ScoreSignals],
    metas: dict[str, SampleMeta],
    scores: dict[str, float],
    *,
    budget: int,
    class_quota: dict[str, float] | None = None,
    context_quota: dict[str, float] | None = None,
    context_max: dict[str, float] | None = None,
    taxonomy: Sequence[str] | None = None,
    min_predictions: int = 1,
    no_signal_conf: float = 0.05,
    unlearnable_small_ratio: float = 0.60,
    drop_empty: bool = True,
    max_per_stratum: int | None = None,
) -> dict[str, Any]:
    """Full selection pipeline; returns the selection and the audit trail."""
    for image_id, score in scores.items():
        if image_id in signals:
            signals[image_id].z["score"] = score

    eligible, rejected, flags = apply_guardrails(
        signals, metas, min_predictions=min_predictions,
        no_signal_conf=no_signal_conf, unlearnable_small_ratio=unlearnable_small_ratio,
        drop_empty=drop_empty,
    )

    group_members = _group_index(metas)
    reserved, quota_stats = apply_quota(
        eligible, signals, metas, class_quota=class_quota, context_quota=context_quota,
        context_max=context_max, budget=budget, taxonomy=taxonomy,
    )

    def rank_key(image_id: str) -> tuple[float, str]:
        return (-scores.get(image_id, 0.0), image_id)

    chosen: list[str] = []
    seen: set[str] = set()

    for image_id in sorted(reserved, key=rank_key):
        if image_id in seen:
            continue
        chosen.append(image_id)
        seen.add(image_id)

    stratum_counts: Counter = Counter()
    for image_id in chosen:
        stratum_counts[metas[image_id].context_key] += 1

    for image_id in sorted(eligible, key=rank_key):
        if len(chosen) >= budget:
            break
        if image_id in seen:
            continue
        if max_per_stratum:
            key = metas[image_id].context_key
            if stratum_counts[key] >= max_per_stratum:
                continue
        chosen.append(image_id)
        seen.add(image_id)
        stratum_counts[metas[image_id].context_key] += 1

    closed, added = expand_groups(chosen, group_members)
    overflow = max(0, len(closed) - budget)

    stats: dict[str, Any] = {
        "n_eligible": len(eligible),
        "n_rejected": len(rejected),
        "n_flagged": len(flags),
        "n_reserved": len(reserved),
        "n_selected": len(closed),
        "n_group_expanded": len(added),
        "overflow_vs_budget": overflow,
        "quota": quota_stats,
        "flags": flags,
        "rejected_sample": rejected[:20],
    }
    return {"selected": closed, "added_by_group": added, "stats": stats, "flags": flags}


def check_quotas(selected: Sequence[str], metas: dict[str, SampleMeta],
                 signals: dict[str, ScoreSignals], *, class_quota: dict[str, float] | None,
                 context_quota: dict[str, float] | None,
                 context_max: dict[str, float] | None,
                 taxonomy: Sequence[str] | None) -> list[str]:
    """Verify that the final batch respects the quotas (post-cut check)."""
    problems: list[str] = []
    budget = len(selected) or 1

    if class_quota:
        counts: Counter = Counter()
        for image_id in selected:
            for name in str(signals[image_id].meta.get("classes_pred", "")).split("|"):
                if name:
                    counts[name] += 1
        for class_name, share in class_quota.items():
            if share <= 0:
                continue
            target = share * budget
            actual = counts.get(class_name, 0)
            if actual < target * 0.8:
                problems.append(
                    f"class quota '{class_name}': {actual}/{int(target)} images (target {share:.0%})"
                )
    if context_quota:
        for context_name, share in context_quota.items():
            if share <= 0:
                continue
            actual = sum(1 for i in selected if _matches_context(metas[i], context_name))
            target = share * budget
            if actual < target * 0.8:
                problems.append(
                    f"context quota '{context_name}': {actual}/{int(target)} images (target {share:.0%})"
                )
    if context_max:
        for context_name, share in context_max.items():
            if share <= 0:
                continue
            actual = sum(1 for i in selected if _matches_context(metas[i], context_name))
            if actual > share * budget * 1.2:
                problems.append(
                    f"context ceiling '{context_name}': {actual} images exceeds {share:.0%} of the batch"
                )
    return problems
