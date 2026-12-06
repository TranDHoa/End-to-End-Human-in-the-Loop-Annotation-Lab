"""Generic CSV adapter: any dataset described by a flat CSV table.

Required columns: ``image_id`` and ``path`` (or ``image_path``).
Optional: ``group_id``, ``split``, ``md5``, ``scene``, ``timeofday``, ``weather``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ...shared.io_utils import read_csv, read_json
from .base import Adapter, AdapterContext

PATH_KEYS = ("path", "image_path", "file_name", "filename")


class GenericCsvAdapter(Adapter):
    name = "generic_csv"

    def _rows(self, context: AdapterContext) -> list[dict[str, str]]:
        if not context.manifest_path.is_file():
            raise FileNotFoundError(f"manifest not found: {context.manifest_path}")
        rows = read_csv(context.manifest_path)
        if not rows:
            raise ValueError(f"manifest is empty: {context.manifest_path}")
        return rows

    @staticmethod
    def _path_of(row: dict[str, str], context: AdapterContext) -> Path:
        for key in PATH_KEYS:
            if row.get(key):
                candidate = Path(row[key])
                return candidate if candidate.is_absolute() else Path(context.root) / candidate
        name = row[context.id_column]
        return Path(context.root) / context.pool_split / context.images_dir / name

    def _to_meta(self, row: dict[str, str], context: AdapterContext) -> SampleMeta:
        image_id = str(row[context.id_column]).strip().casefold()
        split = str(row.get("split", context.pool_split)).strip()
        return SampleMeta(
            image_id=image_id,
            image_path=self._path_of(row, context),
            md5=str(row.get(context.md5_column, "")).strip(),
            group_id=str(row.get(context.group_column, "")).strip() or f"g_{image_id}",
            base_split=split,
            active_split=split,
            label_status=str(row.get("label_status", "unlabeled")).strip(),
            context={k: str(row.get(k, "")).strip() for k in context.context_columns},
            width=int(row.get("width") or 0),
            height=int(row.get("height") or 0),
        )

    def load_candidates(self, context: AdapterContext) -> list[SampleMeta]:
        out = [self._to_meta(r, context) for r in self._rows(context)
               if str(r.get("split", context.pool_split)).strip() == context.pool_split]
        return sorted(out, key=lambda s: s.image_id)

    def load_evaluation(self, context: AdapterContext) -> list[SampleMeta]:
        split = context.eval_split
        if not split:
            return []
        out = [self._to_meta(r, context) for r in self._rows(context)
               if str(r.get("split", "")).strip() == split]
        return sorted(out, key=lambda s: s.image_id)

    def load_taxonomy(self, context: AdapterContext) -> list[str]:
        path = Path(context.raw.get("taxonomy_path", "config/classes.json"))
        if not path.is_file():
            raise FileNotFoundError(f"taxonomy not found: {path}")
        data = read_json(path)
        return [str(e["name"]).strip() for e in data.get("classes", [])]

    def dataset_info(self, context: AdapterContext) -> dict[str, Any]:
        return {"adapter": self.name, "manifest": str(context.manifest_path)}
