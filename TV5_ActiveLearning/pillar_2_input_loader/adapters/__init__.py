"""Adapters: map a concrete upstream layout to the common internal structure."""
from __future__ import annotations

from .base import Adapter, AdapterContext
from .coco import CocoAdapter
from .generic_csv import GenericCsvAdapter
from .manifest_csv import ManifestCsvAdapter

ADAPTERS: dict[str, type[Adapter]] = {
    ManifestCsvAdapter.name: ManifestCsvAdapter,
    GenericCsvAdapter.name: GenericCsvAdapter,
    CocoAdapter.name: CocoAdapter,
}


def get_adapter(name: str) -> type[Adapter]:
    key = (name or "").strip().lower()
    if key not in ADAPTERS:
        raise ValueError(f"unknown adapter '{name}'. Available: {', '.join(sorted(ADAPTERS))}")
    return ADAPTERS[key]


__all__ = ["ADAPTERS", "Adapter", "AdapterContext", "CocoAdapter", "GenericCsvAdapter",
           "ManifestCsvAdapter", "get_adapter"]
