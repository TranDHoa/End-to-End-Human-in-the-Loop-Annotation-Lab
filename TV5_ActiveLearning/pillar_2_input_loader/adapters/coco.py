"""COCO-style adapter: reads ``instances_*.json`` detections.

The pool is defined as the images that are NOT part of the evaluation split
(``val``/``test``); the group id is derived from the file stem so that
near-duplicate frames of the same clip stay together.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .base import Adapter, AdapterContext


class CocoAdapter(Adapter):
    name = "coco"

    def _instances(self, context: AdapterContext) -> dict[str, Any]:
        if not context.manifest_path.is_file():
            raise FileNotFoundError(f"COCO instances file not found: {context.manifest_path}")
        return json.loads(context.manifest_path.read_text(encoding="utf-8-sig"))

    @staticmethod
    def _group_of(image_id: str) -> str:
        stem = Path(image_id).stem
        parts = stem.split("_")
        return "_".join(parts[:-1]) if len(parts) > 1 else stem

    def _to_meta(self, image_id: str, context: AdapterContext) -> SampleMeta:
        name = str(image_id).strip().casefold()
        return SampleMeta(
            image_id=name,
            image_path=Path(context.root) / context.pool_split / context.images_dir / name,
            md5="",
            group_id=self._group_of(name),
            base_split=context.pool_split,
            active_split=context.pool_split,
            label_status="unlabeled",
            context={k: "" for k in context.context_columns},
        )

    def load_candidates(self, context: AdapterContext) -> list[SampleMeta]:
        data = self._instances(context)
        excluded = set(context.exclude_splits)
        images = data.get("images", [])
        out: list[SampleMeta] = []
        for item in images:
            split = str(item.get("split", context.pool_split)).strip()
            if split in excluded:
                continue
            meta = self._to_meta(item.get("file_name", item.get("id", "")), context)
            meta.image_path = Path(context.root) / split / context.images_dir / meta.image_id
            out.append(meta)
        return sorted(out, key=lambda s: s.image_id)

    def load_evaluation(self, context: AdapterContext) -> list[SampleMeta]:
        if not context.eval_split:
            return []
        data = self._instances(context)
        out = []
        for item in data.get("images", []):
            if str(item.get("split", "")).strip() != context.eval_split:
                continue
            meta = self._to_meta(item.get("file_name", item.get("id", "")), context)
            meta.base_split = context.eval_split
            meta.active_split = context.eval_split
            meta.image_path = Path(context.root) / context.eval_split / context.images_dir / meta.image_id
            out.append(meta)
        return sorted(out, key=lambda s: s.image_id)

    def load_taxonomy(self, context: AdapterContext) -> list[str]:
        data = self._instances(context)
        categories = sorted(data.get("categories", []), key=lambda c: int(c.get("id", 0)))
        return [str(c.get("name", "")).strip() for c in categories]

    def dataset_info(self, context: AdapterContext) -> dict[str, Any]:
        data = self._instances(context)
        return {"adapter": self.name, "images": len(data.get("images", [])),
                "annotations": len(data.get("annotations", []))}
