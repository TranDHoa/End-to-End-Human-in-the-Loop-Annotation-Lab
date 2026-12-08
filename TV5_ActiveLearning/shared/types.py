"""Shared types for the TV5 Active Learning pipeline (Pillar 0-3).

These dataclasses are the internal lingua franca between pillars. Each pillar
may evolve its own file format; these types are the stable contract that the
core (Pillar 3) consumes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

# --------------------------------------------------------------------------
# Domain constants (taxonomy-agnostic; class count comes from config)
# --------------------------------------------------------------------------
SPLIT_POOL = "pool"
SPLIT_SEED = "train_seed"
SPLIT_VAL = "val"
SPLIT_TEST = "test"


@dataclass(frozen=True)
class Box:
    """One detection with the FULL class-probability vector.

    ``probs`` is required: Ultralytics' public ``predict()`` API only returns
    the argmax probability, which makes margin / entropy sampling impossible.
    The core therefore needs a raw forward pass (see pillar_3_core/inference).
    """

    xyxy: tuple[float, float, float, float]
    probs: tuple[float, ...]
    cls: int
    conf: float

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.xyxy
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    @property
    def sorted_probs(self) -> list[float]:
        return sorted(self.probs, reverse=True)

    def margin(self) -> float:
        """1 - (p1 - p2); 1.0 means the model cannot separate two classes."""
        p = self.sorted_probs
        if len(p) < 2:
            return 0.0
        return 1.0 - (p[0] - p[1])

    def entropy(self) -> float:
        import math

        total = 0.0
        for value in self.probs:
            if value > 0.0:
                total -= value * math.log(value)
        return total

    def least_confidence(self) -> float:
        return 1.0 - self.conf


@dataclass
class SampleMeta:
    """Normalized view of one pool image (produced by Pillar 2)."""

    image_id: str
    image_path: Path
    md5: str
    group_id: str
    base_split: str
    active_split: str
    label_status: str
    context: dict[str, str] = field(default_factory=dict)
    width: int = 0
    height: int = 0

    @property
    def context_key(self) -> str:
        """Stable stratum key, e.g. ``city street|daytime|rainy``."""
        return "|".join(str(self.context.get(k, "")) for k in ("scene", "timeofday", "weather"))


@dataclass
class ImagePrediction:
    """Raw model output for one image, before any scoring."""

    image_id: str
    boxes: list[Box] = field(default_factory=list)
    model_id: str = ""

    @property
    def n_pred(self) -> int:
        return len(self.boxes)

    @property
    def max_conf(self) -> float:
        return max((b.conf for b in self.boxes), default=0.0)


@dataclass
class ScoreSignals:
    """Per-image signals computed by Pillar 3, each normalised to [0, 1].

    ``raw`` keeps the unnormalised values for auditability; ``z`` holds the
    rank-based normalised values actually used for aggregation.
    """

    image_id: str
    raw: dict[str, float] = field(default_factory=dict)
    z: dict[str, float] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    reason: str = ""

    def get(self, key: str, default: float = 0.0) -> float:
        return self.raw.get(key, default)


@dataclass
class SelectionResult:
    """Outcome of the selection stage."""

    selected: list[str]
    scores: dict[str, float]
    signals: dict[str, ScoreSignals]
    stats: dict[str, Any] = field(default_factory=dict)


@dataclass
class ALRequest:
    """Parameters handed to Pillar 0 by the pipeline / application.

    Every field is optional except ``dataset_id``; anything omitted falls back
    to the YAML config, so the caller may stay dumb.
    """

    dataset_id: str
    round: int = 1
    budget_k: int | None = None
    seed: int | None = None
    primary_model: str | None = None
    secondary_model: str | None = None
    output_dir: str | None = None
    mode: str = "full"  # full | score_only | select_only
    config_path: str | None = None
    dataset_config_path: str | None = None
    weights_override: dict[str, float] | None = None
    limit_images: int | None = None
    runtime: dict[str, Any] | None = None
    manifest_path: str | None = None
    split_path: str | None = None
    classes_path: str | None = None
    work_dir: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, payload: dict[str, Any]) -> "ALRequest":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        kwargs = {k: v for k, v in payload.items() if k in known and k != "extra"}
        extra = {k: v for k, v in payload.items() if k not in known}
        if "extra" in payload and isinstance(payload["extra"], dict):
            extra.update(payload["extra"])
        return cls(extra=extra, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in self.__dict__.items()}


@dataclass
class RunResult:
    """What Pillar 0 returns to the pipeline / application."""

    ok: bool
    round: int
    dataset_id: str
    output_dir: str
    selected_count: int = 0
    selected_file: str | None = None
    scores_file: str | None = None
    report_file: str | None = None
    manifest_file: str | None = None
    stats: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def unique_sorted(values: Iterable[str]) -> list[str]:
    return sorted(set(values))


def canonical_image_ids(values: Iterable[str]) -> list[str]:
    """Normalise to the contract expected by ``scripts/04_update_al_round.py``.

    Unique, lowercase, ``.jpg`` filename only, no directory component.
    """
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        name = str(value).strip().casefold()
        if not name:
            continue
        if "/" in name or "\\" in name:
            raise ValueError(f"image_id must be a bare filename: {value!r}")
        if not name.endswith(".jpg"):
            raise ValueError(f"image_id must end with .jpg: {value!r}")
        if name in seen:
            raise ValueError(f"duplicate image_id: {value!r}")
        seen.add(name)
        out.append(name)
    if not out:
        raise ValueError("empty selection")
    return sorted(out)


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if result != result or result in (float("inf"), float("-inf")):  # NaN / inf
        return default
    return result


def clamp01(value: float) -> float:
    return 0.0 if value < 0.0 else (1.0 if value > 1.0 else value)


def sequence_or_none(values: Sequence[Any]) -> Sequence[Any] | None:
    return list(values) if values else None
