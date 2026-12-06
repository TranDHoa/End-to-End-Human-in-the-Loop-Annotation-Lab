"""Production adapter: the 17-column manifest produced by TV1.

Layout (repository production):
    <root>/<split>/images/<image_id>.jpg
    <root>/metadata/data_manifest.csv
    <root>/metadata/split.json

Candidate rule (mirrors ``scripts/04_update_al_round.py``):
    base_split == pool_split AND active_split == pool_split AND label_status == unlabeled
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ...shared.io_utils import read_csv, read_json
from ...shared.types import SPLIT_VAL, SampleMeta
from .base import Adapter, AdapterContext

REQUIRED_COLUMNS = {"image_id", "base_split", "active_split", "label_status", "group_id"}


class ManifestCsvAdapter(Adapter):
    name = "manifest_csv"

    def _rows(self, context: AdapterContext) -> list[dict[str, str]]:
        if not context.manifest_path.is_file():
            raise FileNotFoundError(f"manifest not found: {context.manifest_path}")
        rows = read_csv(context.manifest_path)
        if not rows:
            raise ValueError(f"manifest is empty: {context.manifest_path}")
        missing = REQUIRED_COLUMNS - set(rows[0].keys())
        if missing:
            raise ValueError(f"manifest missing columns {sorted(missing)}: {context.manifest_path}")
        return rows

    def _to_meta(self, row: dict[str, str], context: AdapterContext) -> SampleMeta:
        image_id = str(row[context.id_column]).strip().casefold()
        if not image_id:
            raise ValueError("manifest row without image_id")
        if "/" in image_id or "\\" in image_id:
            raise ValueError(f"image_id must be a bare filename: {image_id}")
        split = str(row.get("base_split", "")).strip()
        image_path = Path(context.root) / split / context.images_dir / image_id
        if not image_path.is_file():
            # Fall back to searching the pool folder (robust to layout drift).
            fallback = Path(context.root) / context.pool_split / context.images_dir / image_id
            image_path = fallback if fallback.is_file() else image_path
        context_map = {
            key: str(row.get(key, "")).strip()
            for key in context.context_columns
        }
        return SampleMeta(
            image_id=image_id,
            image_path=image_path,
            md5=str(row.get(context.md5_column, "")).strip(),
            group_id=str(row.get(context.group_column, "")).strip() or f"g_{image_id}",
            base_split=split,
            active_split=str(row.get("active_split", split)).strip(),
            label_status=str(row.get("label_status", "")).strip(),
            context=context_map,
            width=int(row.get("width") or 0),
            height=int(row.get("height") or 0),
        )

    def load_candidates(self, context: AdapterContext) -> list[SampleMeta]:
        out: list[SampleMeta] = []
        for row in self._rows(context):
            if str(row.get("base_split", "")).strip() != context.pool_split:
                continue
            if str(row.get("active_split", "")).strip() != context.pool_split:
                continue
            if str(row.get("label_status", "")).strip() != "unlabeled":
                continue
            out.append(self._to_meta(row, context))
        return sorted(out, key=lambda s: s.image_id)

    def load_evaluation(self, context: AdapterContext) -> list[SampleMeta]:
        split = context.eval_split or SPLIT_VAL
        out: list[SampleMeta] = []
        for row in self._rows(context):
            if str(row.get("base_split", "")).strip() != split:
                continue
            out.append(self._to_meta(row, context))
        return sorted(out, key=lambda s: s.image_id)

    def load_taxonomy(self, context: AdapterContext) -> list[str]:
        path = Path(context.raw.get("taxonomy_path", "config/classes.json"))
        if not path.is_absolute():
            path = Path(context.root) / path if (Path(context.root) / path).exists() else path
        if not path.is_file():
            raise FileNotFoundError(f"taxonomy not found: {path}")
        data = read_json(path)
        if data.get("status") != "CONFIRMED":
            raise ValueError(f"taxonomy must be CONFIRMED: {path}")
        return [str(entry["name"]).strip() for entry in data.get("classes", [])]

    def dataset_info(self, context: AdapterContext) -> dict[str, Any]:
        info: dict[str, Any] = {"adapter": self.name, "manifest": str(context.manifest_path)}
        if context.split_path and Path(context.split_path).is_file():
            split = read_json(context.split_path)
            info["base_total"] = split.get("base_total")
            info["rounds"] = len(split.get("rounds", []) or [])
            info["audit_status"] = (split.get("audit") or {}).get("status")
            info["taxonomy_sha256"] = split.get("taxonomy_sha256")
        return info
