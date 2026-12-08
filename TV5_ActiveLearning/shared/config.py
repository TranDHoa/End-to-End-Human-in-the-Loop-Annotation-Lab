"""Configuration loading for TV5 (dataset-agnostic).

Two YAML files drive everything:

* ``configs/datasets.yaml``  - registry of datasets (where the pool lives, which
  columns identify images, which splits are evaluation-only).
* ``configs/active_learning.yaml`` - algorithm parameters for one round.

No dataset name is hard-coded anywhere in the code; adding a dataset means
adding one entry to ``datasets.yaml``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .io_utils import file_digest, read_json
from .paths import (
    DEFAULT_AL_CONFIG,
    DEFAULT_DATASETS_CONFIG,
    PROJECT_ROOT,
    resolve,
    round_output_dir,
)


class ConfigError(ValueError):
    """Raised when configuration is missing, malformed or inconsistent."""


@dataclass
class DatasetSpec:
    """Everything the pipeline needs to know about one dataset."""

    id: str
    adapter: str
    root: str
    pool_split: str
    images_dir: str
    manifest: str
    manifest_key: str
    split_config: str | None
    taxonomy: str
    id_column: str
    group_column: str
    md5_column: str
    context_columns: list[str]
    eval_split: str | None
    eval_labels_dir: str | None
    image_size: list[int]
    small_area_px: int
    exclude_splits: list[str]
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DatasetSpec":
        data = dict(payload)
        dataset_id = str(data.pop("id", "")).strip()
        if not dataset_id:
            raise ConfigError("dataset entry requires a non-empty 'id'")
        spec = cls(
            id=dataset_id,
            adapter=str(data.pop("adapter", "manifest_csv")),
            root=str(data.pop("root", ".")),
            pool_split=str(data.pop("pool_split", "pool")),
            images_dir=str(data.pop("images_dir", "images")),
            manifest=str(data.pop("manifest", "metadata/data_manifest.csv")),
            manifest_key=str(data.pop("manifest_key", "image_id")),
            split_config=data.pop("split_config", None),
            taxonomy=str(data.pop("taxonomy", "config/classes.json")),
            id_column=str(data.pop("id_column", "image_id")),
            group_column=str(data.pop("group_column", "group_id")),
            md5_column=str(data.pop("md5_column", "md5")),
            context_columns=list(data.pop("context_columns", []) or []),
            eval_split=data.pop("eval_split", None),
            eval_labels_dir=data.pop("eval_labels_dir", None),
            image_size=[int(v) for v in (data.pop("image_size", []) or [])],
            small_area_px=int(data.pop("small_area_px", 32)),
            exclude_splits=[str(v) for v in (data.pop("exclude_splits", []) or [])],
            raw=data,
        )
        if not spec.adapter:
            raise ConfigError(f"dataset {dataset_id}: adapter is required")
        if not spec.id_column:
            raise ConfigError(f"dataset {dataset_id}: id_column is required")
        return spec

    def path(self, *parts: str) -> Path:
        return Path(self.root).joinpath(*parts)


@dataclass
class ModelSpec:
    id: str
    path: str
    enabled: bool = True
    imgsz: int = 640
    conf_thresh: float = 0.05
    iou_thresh: float = 0.5
    device: str = "cpu"
    class_map: dict[str, int] = field(default_factory=dict)
    framework: str = "ultralytics"
    cache_dir: str | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "ModelSpec | None":
        if payload is None:
            return None
        data = dict(payload)
        path = str(data.pop("path", "")).strip()
        if not path:
            return None
        model_id = str(data.pop("id", Path(path).stem))
        class_map = {str(k): int(v) for k, v in (data.pop("class_map", {}) or {}).items()}
        cache_dir = data.pop("cache_dir", None)
        return cls(
            id=model_id,
            path=path,
            enabled=bool(data.pop("enabled", True)),
            imgsz=int(data.pop("imgsz", 640)),
            conf_thresh=float(data.pop("conf_thresh", 0.05)),
            iou_thresh=float(data.pop("iou_thresh", 0.5)),
            device=str(data.pop("device", "cpu")),
            class_map=class_map,
            framework=str(data.pop("framework", "ultralytics")),
            cache_dir=str(cache_dir) if cache_dir else None,
        )


@dataclass
class Weights:
    uncertainty: float = 0.35
    disagreement: float = 0.30
    small_object: float = 0.15
    rare_class: float = 0.10
    context: float = 0.05
    diversity: float = 0.05

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "Weights":
        if not payload:
            return cls()
        data = dict(payload)
        return cls(**{k: float(data.get(k, getattr(cls(), k))) for k in cls.__dataclass_fields__})  # type: ignore[attr-defined]

    def as_dict(self) -> dict[str, float]:
        return dict(self.__dict__)

    def total(self) -> float:
        return sum(abs(v) for v in self.__dict__.values())

    def enabled_signals(self) -> list[str]:
        return [k for k, v in self.__dict__.items() if v > 0]


@dataclass
class ScoringSpec:
    weights: Weights
    aggregation: str = "max"
    box_measure: str = "margin"
    normalise: str = "rank"
    rare_classes: list[str] = field(default_factory=list)
    hard_contexts: list[str] = field(default_factory=list)
    small_area_px: int | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "ScoringSpec":
        data = dict(payload or {})
        return cls(
            weights=Weights.from_dict(data.get("weights")),
            aggregation=str(data.get("aggregation", "max")),
            box_measure=str(data.get("box_measure", "margin")),
            normalise=str(data.get("normalise", "rank")),
            rare_classes=[str(v) for v in (data.get("rare_classes") or [])],
            hard_contexts=[str(v) for v in (data.get("hard_contexts") or [])],
            small_area_px=(int(data["small_area_px"]) if data.get("small_area_px") else None),
        )


@dataclass
class RuntimeSpec:
    """Execution settings of the scoring stage (Pillar 3).

    ``workers``
        Number of worker **processes** used to score the pool with the
        primary detector. The scoring of one image is independent from the
        others (the rank normalisation happens afterwards on the complete set
        of signals), so the pool is embarrassingly parallel. ``0`` means
        "auto": one worker per physical core, capped at 4.

    ``secondary_workers``
        Number of worker processes used for the **secondary** detector. It
        defaults to 1, and that is deliberate: the ONNX Runtime session of
        the secondary model opens its own thread pool in every process, so
        several processes fight for the same cores and the aggregate
        throughput *drops* (measured on the BDD100K pool: 1,82 img/s in one
        process, 1,31 img/s in four).

    ``chunk_size``
        Number of images handed to a worker at once. It bounds the memory of
        a worker: the boxes of a chunk are dropped as soon as the raw signals
        are computed. The default (64) is deliberately small: a chunk of 250
        images keeps ~250 predictions alive at once, which was one of the
        causes of the memory pressure during a full-pool round.

    ``strategy``
        ``parallel``  - every image is scored by both models (primary and
        secondary) in the same worker. The disagreement signal T2 is
        therefore available for the whole pool.
        ``two_tier``  - the primary model scores the whole pool, then only the
        ``tier2_top_m`` best images are scored again with the secondary model
        to compute T2. This is much faster (the secondary model is the slow
        one) but T2 is only defined for the top of the ranking.

    ``tier2_top_m``
        Size of the short list handed to the secondary model in the
        ``two_tier`` strategy.
    """

    workers: int = 0
    secondary_workers: int = 1
    chunk_size: int = 64
    strategy: str = "parallel"
    tier2_top_m: int = 20000

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "RuntimeSpec":
        data = dict(payload or {})
        return cls(
            workers=int(data.get("workers", 0)),
            secondary_workers=int(data.get("secondary_workers", 1)),
            chunk_size=int(data.get("chunk_size", 64)),
            strategy=str(data.get("strategy", "parallel")),
            tier2_top_m=int(data.get("tier2_top_m", 20000)),
        )


@dataclass
class GuardrailSpec:
    min_predictions: int = 1
    no_signal_conf: float = 0.05
    unlearnable_small_ratio: float = 0.60
    drop_empty: bool = True
    max_small_box_px: int = 8

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "GuardrailSpec":
        data = dict(payload or {})
        return cls(
            min_predictions=int(data.get("min_predictions", 1)),
            no_signal_conf=float(data.get("no_signal_conf", 0.05)),
            unlearnable_small_ratio=float(data.get("unlearnable_small_ratio", 0.60)),
            drop_empty=bool(data.get("drop_empty", True)),
            max_small_box_px=int(data.get("max_small_box_px", 8)),
        )


@dataclass
class QuotaSpec:
    classes: dict[str, float] = field(default_factory=dict)
    context: dict[str, float] = field(default_factory=dict)
    context_max: dict[str, float] = field(default_factory=dict)
    max_per_stratum: int | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "QuotaSpec":
        data = dict(payload or {})
        return cls(
            classes={str(k): float(v) for k, v in (data.get("classes") or {}).items()},
            context={str(k): float(v) for k, v in (data.get("context") or {}).items()},
            context_max={str(k): float(v) for k, v in (data.get("context_max") or {}).items()},
            max_per_stratum=(int(data["max_per_stratum"]) if data.get("max_per_stratum") else None),
        )


@dataclass
class DiversitySpec:
    mode: str = "metadata_strata"
    strata: list[str] = field(default_factory=list)
    max_per_stratum: int | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "DiversitySpec":
        data = dict(payload or {})
        return cls(
            mode=str(data.get("mode", "metadata_strata")),
            strata=[str(v) for v in (data.get("strata") or [])],
            max_per_stratum=(int(data["max_per_stratum"]) if data.get("max_per_stratum") else None),
        )


@dataclass
class BudgetSpec:
    k: int = 2000
    control_random: int = 0

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "BudgetSpec":
        data = dict(payload or {})
        k = int(data.get("k", 2000))
        control = int(data.get("control_random", 0))
        if k <= 0:
            raise ConfigError("budget.k must be > 0")
        if control < 0:
            raise ConfigError("budget.control_random must be >= 0")
        return cls(k=k, control_random=control)


@dataclass
class ALConfig:
    """Fully resolved configuration for one Active Learning round."""

    run_id: str
    dataset_id: str
    round: int
    seed: int
    dataset: DatasetSpec
    primary: ModelSpec | None
    secondary: ModelSpec | None
    budget: BudgetSpec
    scoring: ScoringSpec
    guardrails: GuardrailSpec
    quotas: QuotaSpec
    diversity: DiversitySpec
    output_dir: str
    work_dir: str
    runtime: RuntimeSpec = field(default_factory=RuntimeSpec)
    score_def_version: str = "al-score-v1.0"
    limit_images: int | None = None
    mode: str = "full"
    raw: dict[str, Any] = field(default_factory=dict)
    digest: str = ""

    def model_by_id(self, model_id: str) -> ModelSpec | None:
        for model in (self.primary, self.secondary):
            if model and model.id == model_id:
                return model
        return None

    def provenance(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "dataset_id": self.dataset_id,
            "round": self.round,
            "seed": self.seed,
            "score_def_version": self.score_def_version,
            "config_sha256": self.digest,
            "taxonomy_sha256": self.taxonomy_digest(),
            "models": {
                "primary": {"id": self.primary.id, "path": self.primary.path} if self.primary else None,
                "secondary": {"id": self.secondary.id, "path": self.secondary.path} if self.secondary else None,
            },
            "budget_k": self.budget.k,
        }

    def taxonomy_digest(self) -> str:
        return file_digest(Path(self.dataset.taxonomy))


def _load_yaml(path: Path) -> dict[str, Any]:
    if not Path(path).is_file():
        raise ConfigError(f"config file not found: {path}")
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigError(f"config root must be a mapping: {path}")
    return data


def load_dataset_spec(dataset_id: str, path: Path) -> DatasetSpec:
    data = _load_yaml(Path(path))
    entries = data.get("datasets") or []
    for entry in entries:
        if str(entry.get("id")) == dataset_id:
            return DatasetSpec.from_dict(entry)
    available = ", ".join(sorted(str(e.get("id")) for e in entries))
    raise ConfigError(f"dataset '{dataset_id}' not found in {path}. Available: {available or '(none)'}")


def list_datasets(path: Path) -> list[str]:
    data = _load_yaml(Path(path))
    return sorted(str(e.get("id")) for e in (data.get("datasets") or []))


def load_al_config(
    config_path: Path,
    dataset_config_path: Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> ALConfig:
    """Load, merge and validate the AL configuration.

    ``overrides`` come from the caller's request (Pillar 0) and take precedence
    over YAML, but never over the dataset registry (which stays YAML-owned).
    """
    config_path = Path(config_path)
    data = _load_yaml(config_path)
    overrides = dict(overrides or {})

    dataset_id = str(overrides.get("dataset_id") or data.get("dataset_id") or "")
    if not dataset_id:
        raise ConfigError("dataset_id must be set in config or passed by the caller")
    registry = Path(dataset_config_path or config_path.parent / "datasets.yaml")
    dataset = load_dataset_spec(dataset_id, registry)
    # The dataset root and the taxonomy are relative to the project root.
    dataset.root = str(resolve(dataset.root))
    dataset.taxonomy = str(resolve(dataset.taxonomy))

    models = data.get("models") or {}
    primary = ModelSpec.from_dict(models.get("primary"))
    secondary = ModelSpec.from_dict(models.get("secondary"))
    if primary is None and "primary" not in models:
        raise ConfigError("models.primary is required (path may point to a not-yet-trained checkpoint)")

    # The raw predictions of a full pool round are expensive; the cache makes
    # a re-scoring (new weights, new quotas) cheap. It lives in the scratch
    # directory and is never committed.
    work_root = overrides.get("work_dir") or data.get("work_dir")
    cache_root = str(resolve(work_root)) if work_root else ""
    if cache_root:
        for model in (primary, secondary):
            if model is not None and not model.cache_dir:
                model.cache_dir = str(Path(cache_root) / "cache" / model.id)

    budget = BudgetSpec.from_dict(data.get("budget"))
    if overrides.get("budget_k"):
        budget.k = int(overrides["budget_k"])

    scoring = ScoringSpec.from_dict(data.get("scoring"))
    weights_override = overrides.get("weights_override")
    if weights_override:
        scoring.weights = Weights.from_dict({**scoring.weights.as_dict(), **weights_override})

    scoring.small_area_px = scoring.small_area_px or dataset.small_area_px
    quotas = QuotaSpec.from_dict(data.get("quotas"))
    diversity = DiversitySpec.from_dict(data.get("diversity"))
    if diversity.max_per_stratum is None:
        diversity.max_per_stratum = quotas.max_per_stratum

    cfg = ALConfig(
        run_id=str(overrides.get("run_id") or data.get("run_id") or f"{dataset_id}_r{data.get('round', 1)}"),
        dataset_id=dataset_id,
        round=int(overrides.get("round") if overrides.get("round") is not None else data.get("round", 1)),
        seed=int(overrides.get("seed") if overrides.get("seed") is not None else data.get("seed", 42)),
        dataset=dataset,
        primary=primary,
        secondary=secondary,
        budget=budget,
        scoring=scoring,
        guardrails=GuardrailSpec.from_dict(data.get("guardrails")),
        quotas=quotas,
        diversity=diversity,
        output_dir=str(resolve(overrides.get("output_dir") or data.get("output", {}).get("dir") or round_output_dir(int(overrides.get("round") if overrides.get("round") is not None else data.get("round", 1))))),
        work_dir=str(resolve(overrides.get("work_dir") or data.get("work_dir"))) if (overrides.get("work_dir") or data.get("work_dir")) else "",
        runtime=RuntimeSpec.from_dict({**(data.get("runtime") or {}), **(overrides.get("runtime") or {})}),
        limit_images=int(overrides["limit_images"]) if overrides.get("limit_images") else None,
        mode=str(overrides.get("mode") or data.get("mode", "full")),
        raw=data,
    )
    cfg.digest = file_digest(config_path)

    if cfg.round < 1:
        raise ConfigError("round must be >= 1 for a pool selection round")
    if cfg.scoring.aggregation not in ("max", "sum", "mean"):
        raise ConfigError(f"unknown scoring.aggregation: {cfg.scoring.aggregation}")
    if cfg.scoring.box_measure not in ("margin", "entropy", "leastconf"):
        raise ConfigError(f"unknown scoring.box_measure: {cfg.scoring.box_measure}")
    if cfg.scoring.weights.total() <= 0:
        raise ConfigError("at least one scoring weight must be positive")
    if cfg.scoring.weights.disagreement > 0 and cfg.secondary is None:
        # Not fatal: the signal is skipped and reported, never faked.
        pass
    if cfg.runtime.strategy not in ("parallel", "two_tier"):
        raise ConfigError(f"unknown runtime.strategy: {cfg.runtime.strategy}")
    if cfg.runtime.chunk_size < 1:
        raise ConfigError("runtime.chunk_size must be >= 1")
    if cfg.runtime.workers < 0:
        raise ConfigError("runtime.workers must be >= 0 (0 = auto)")
    if cfg.runtime.secondary_workers < 0:
        raise ConfigError("runtime.secondary_workers must be >= 0 (0 = auto)")
    return cfg


def taxonomy_from(spec: DatasetSpec) -> tuple[list[str], str]:
    """Return class names and the sha256 digest of the taxonomy file."""
    path = resolve(spec.taxonomy)
    if not path.is_file():
        raise ConfigError(f"taxonomy not found: {path}")
    data = read_json(path)
    if data.get("status") != "CONFIRMED":
        raise ConfigError(f"taxonomy must be CONFIRMED: {path}")
    entries = data.get("classes") or []
    names = [str(e.get("name", "")).strip() for e in entries]
    if len(names) < 2 or any(not n for n in names):
        raise ConfigError(f"invalid taxonomy entries in {path}")
    return names, file_digest(path)
