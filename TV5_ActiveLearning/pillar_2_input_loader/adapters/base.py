"""Adapter base contract (Pillar 2)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ...shared.types import SampleMeta


@dataclass
class AdapterContext:
    """Everything an adapter needs in order to interpret the upstream files."""

    root: Path
    manifest_path: Path
    split_path: Path | None
    images_dir: str
    pool_split: str
    id_column: str
    group_column: str
    md5_column: str
    context_columns: list[str]
    exclude_splits: list[str]
    eval_split: str | None
    eval_labels_dir: str | None
    raw: dict[str, Any] = field(default_factory=dict)


class Adapter(ABC):
    """Turns an upstream dataset layout into ``SampleMeta`` records."""

    name: str = "base"

    @abstractmethod
    def load_candidates(self, context: AdapterContext) -> list[SampleMeta]:
        """Return every image that may be selected (the pool)."""

    @abstractmethod
    def load_evaluation(self, context: AdapterContext) -> list[SampleMeta]:
        """Return labelled evaluation images (calibration only, never test)."""

    @abstractmethod
    def load_taxonomy(self, context: AdapterContext) -> list[str]:
        """Return the class names, in id order."""

    def dataset_info(self, context: AdapterContext) -> dict[str, Any]:
        """Optional metadata used for provenance."""
        return {}
