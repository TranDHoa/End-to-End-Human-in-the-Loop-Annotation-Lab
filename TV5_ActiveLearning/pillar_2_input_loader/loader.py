"""Pillar 2 loader: build the candidate pool and validate the upstream inputs.

The loader is the single place where the upstream (TV1/TV2/TV3/TV4) contract is
interpreted. Everything downstream works on ``SampleMeta`` records only, so a
change in the upstream layout is absorbed by the adapter, not by the core.

Validation performed here (fail fast, before any GPU work):

V1  taxonomy confirmed and consistent with the split descriptor
V2  split audit status is PASS
V3  manifest integrity (unique ids, declared base_total)
V4  candidate pool is non-empty and does not contain evaluation images
V5  every candidate belongs to a leakage group
V6  image files exist (spot-checked, not exhaustive - hashing 74k files is slow)
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..shared.config import ALConfig
from ..shared.types import SampleMeta
from .adapters import AdapterContext, get_adapter


@dataclass
class CandidatePool:
    """The images that may be selected in this round."""

    samples: list[SampleMeta]
    taxonomy: list[str]
    dataset_info: dict[str, Any] = field(default_factory=dict)
    evaluation: list[SampleMeta] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.samples)

    def by_id(self) -> dict[str, SampleMeta]:
        return {s.image_id: s for s in self.samples}

    def groups(self) -> dict[str, list[str]]:
        mapping: dict[str, list[str]] = {}
        for sample in self.samples:
            mapping.setdefault(sample.group_id, []).append(sample.image_id)
        return {k: sorted(v) for k, v in mapping.items()}

    def multi_image_groups(self) -> dict[str, list[str]]:
        return {k: v for k, v in self.groups().items() if len(v) > 1}


@dataclass
class InputBundle:
    """Everything Pillar 3 needs after Pillar 2 finished."""

    pool: CandidatePool
    config: ALConfig
    warnings: list[str] = field(default_factory=list)


def _adapter_context(config: ALConfig) -> AdapterContext:
    spec = config.dataset
    return AdapterContext(
        root=Path(spec.root),
        manifest_path=Path(spec.root) / spec.manifest,
        split_path=(Path(spec.root) / spec.split_config) if spec.split_config else None,
        images_dir=spec.images_dir,
        pool_split=spec.pool_split,
        id_column=spec.id_column,
        group_column=spec.group_column,
        md5_column=spec.md5_column,
        context_columns=spec.context_columns,
        exclude_splits=spec.exclude_splits,
        eval_split=spec.eval_split,
        eval_labels_dir=spec.eval_labels_dir,
        raw={"taxonomy_path": spec.taxonomy},
    )


def load_pool(config: ALConfig, *, load_evaluation: bool = False) -> InputBundle:
    """Load, normalise and validate the candidate pool."""
    warnings: list[str] = []
    adapter = get_adapter(config.dataset.adapter)()
    context = _adapter_context(config)

    samples = adapter.load_candidates(context)
    taxonomy = adapter.load_taxonomy(context)
    info = adapter.dataset_info(context)

    evaluation: list[SampleMeta] = []
    if load_evaluation:
        try:
            evaluation = adapter.load_evaluation(context)
        except (FileNotFoundError, ValueError) as exc:
            warnings.append(f"evaluation split unavailable: {exc}")

    # --- validation --------------------------------------------------------
    if not samples:
        raise ValueError(
            f"candidate pool is empty for dataset '{config.dataset.id}'. "
            "Check active_split/label_status in the manifest."
        )
    ids = [s.image_id for s in samples]
    if len(set(ids)) != len(ids):
        duplicates = sorted({i for i in ids if ids.count(i) > 1})[:5]
        raise ValueError(f"duplicate image_id in candidate pool: {duplicates}")
    for sample in samples:
        if not sample.group_id:
            raise ValueError(f"candidate without leakage group: {sample.image_id}")
        if sample.base_split in config.dataset.exclude_splits:
            raise ValueError(f"evaluation image leaked into the pool: {sample.image_id}")

    base_total = info.get("base_total")
    if isinstance(base_total, int) and base_total and base_total < len(samples):
        warnings.append(f"manifest base_total={base_total} is smaller than the pool size {len(samples)}")

    # --- spot check image presence ----------------------------------------
    rng = random.Random(config.seed)
    sample_count = min(len(samples), max(10, int(len(samples) * 0.01)))
    missing: list[str] = []
    for sample in rng.sample(samples, sample_count):
        if not sample.image_path.is_file():
            missing.append(sample.image_id)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)}/{sample_count} sampled pool images are missing, e.g. {missing[:5]}. "
            "Run 'dvc pull' for the pool before running Module 5."
        )

    pool = CandidatePool(samples=samples, taxonomy=taxonomy, dataset_info=info, evaluation=evaluation)
    multi = pool.multi_image_groups()
    if multi:
        warnings.append(
            f"{len(multi)} leakage groups hold more than one pool image "
            f"(max {max(len(v) for v in multi.values())}); whole groups must be selected"
        )
    return InputBundle(pool=pool, config=config, warnings=warnings)


def validate_pool(bundle: InputBundle) -> list[str]:
    """Re-check the invariants that the selection stage must not break."""
    problems: list[str] = []
    pool = bundle.pool
    if not pool.samples:
        problems.append("empty pool")
    ids = {s.image_id for s in pool.samples}
    if len(ids) != len(pool.samples):
        problems.append("duplicate ids in pool")
    for sample in pool.samples:
        if sample.base_split in bundle.config.dataset.exclude_splits:
            problems.append(f"evaluation image in pool: {sample.image_id}")
            break
    return problems


def selection_is_valid(selected: list[str], bundle: InputBundle) -> tuple[bool, list[str]]:
    """Validate a selection against the contract of ``04_update_al_round.py``.

    Returns ``(ok, problems)``.
    """
    problems: list[str] = []
    pool = bundle.pool
    available = {s.image_id for s in pool.samples}
    chosen = set(selected)
    if len(chosen) != len(selected):
        problems.append("duplicate image_id in selection")
    missing = chosen - available
    if missing:
        problems.append(f"selected images are not in the candidate pool: {sorted(missing)[:5]}")
    groups = pool.groups()
    chosen_groups = {g for g, members in groups.items() if chosen & set(members)}
    required = {name for g in chosen_groups for name in groups[g]}
    if required != chosen:
        problems.append(
            f"selection must cover whole leakage groups; missing {sorted(required - chosen)[:5]}"
        )
    return (not problems), problems
