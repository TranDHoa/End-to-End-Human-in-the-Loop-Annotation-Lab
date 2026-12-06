"""Synthetic generation of the Module 5 inputs (Pillar 1).

The generator reproduces the *shape* of the real upstream artefacts so that
Pillar 3 can be tested without TV1/TV2/TV3/TV4 being finished:

* images (small JPEGs) laid out as ``<root>/<split>/images/<name>.jpg``;
* ``metadata/data_manifest.csv`` with the exact 17 columns used by the
  production manifest;
* ``metadata/split.json`` with the audit / taxonomy digest / rounds structure
  that ``scripts/04_update_al_round.py`` expects;
* ``metadata/class_distribution.csv``;
* an optional deterministic pseudo-model checkpoint descriptor used by the
  mock inference backend.

Everything is deterministic: the same ``seed`` always yields byte-identical
files, so tests are reproducible.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..shared.hashing import group_id as _group_id
from ..shared.hashing import image_hashes
from ..shared.io_utils import atomic_text, file_sha256, write_csv, write_json

MANIFEST_COLUMNS = [
    "image_id",
    "base_split",
    "active_split",
    "selected_round",
    "image_path",
    "label_path",
    "label_status",
    "group_id",
    "md5",
    "pixel_md5",
    "phash",
    "width",
    "height",
    "scene",
    "timeofday",
    "weather",
    "sequence_id",
]

SCENES = ["city street", "highway", "residential", "parking lot", "tunnel", "gas stations", "rural road"]
TIMEOFDAY = ["daytime", "night", "dawn/dusk", "undefined"]
WEATHER = ["clear", "rainy", "snowy", "foggy", "overcast", "undefined"]
CLASS_NAMES = ["car", "bus", "truck", "traffic sign", "traffic light", "pedestrian"]

# Class presence probabilities roughly matching the BDD100K pool profile.
CLASS_PRESENCE = {
    "car": 0.989,
    "bus": 0.128,
    "truck": 0.270,
    "traffic sign": 0.819,
    "traffic light": 0.562,
    "pedestrian": 0.317,
}


@dataclass
class MockDatasetSpec:
    """Description of the synthetic dataset that was generated."""

    root: Path
    n_images: int
    seed: int
    pool_size: int
    seed_size: int
    val_size: int
    test_size: int
    multi_image_groups: int
    image_size: tuple[int, int]

    @property
    def manifest_path(self) -> Path:
        return self.root / "metadata" / "data_manifest.csv"

    @property
    def split_path(self) -> Path:
        return self.root / "metadata" / "split.json"


def _write_image(path: Path, rng: np.random.Generator, size: tuple[int, int], scene: str) -> None:
    """Write a simple synthetic street-like image.

    The content is intentionally structured (sky band, road band, coloured
    blobs standing in for vehicles) so that a mock detector can find
    plausible boxes with plausible confidences.
    """
    width, height = size
    array = np.zeros((height, width, 3), dtype=np.uint8)
    sky = rng.integers(60, 200, size=3)
    ground = rng.integers(30, 110, size=3)
    horizon = int(height * 0.45)
    array[:horizon, :] = sky
    array[horizon:, :] = ground
    if scene == "tunnel":
        array[:] = (40, 40, 48)
    for _ in range(rng.integers(1, 5)):
        bw = rng.integers(max(6, width // 24), max(10, width // 7))
        bh = rng.integers(max(6, height // 24), max(10, height // 7))
        x = int(rng.integers(0, max(1, width - bw)))
        y = int(rng.integers(horizon - bh // 2, max(horizon - bh // 2 + 1, height - bh)))
        color = tuple(int(v) for v in rng.integers(30, 250, size=3))
        array[y:y + bh, x:x + bw] = color
    Image.fromarray(array).save(path, quality=90)


def _mock_boxes(rng: random.Random, width: int, height: int, n_classes: int) -> list[dict[str, Any]]:
    """Produce plausible pseudo-detections with a full probability vector."""
    boxes: list[dict[str, Any]] = []
    for _ in range(rng.randrange(0, 6)):
        cls = rng.randrange(n_classes)
        w = rng.uniform(0.03, 0.28)
        h = rng.uniform(0.04, 0.32)
        cx = rng.uniform(w / 2, 1 - w / 2)
        cy = rng.uniform(h / 2, 1 - h / 2)
        # Confidence spread from confident to genuinely uncertain.
        conf = rng.choice([rng.uniform(0.85, 0.99), rng.uniform(0.5, 0.85), rng.uniform(0.08, 0.5)])
        probs = [0.0] * n_classes
        probs[cls] = conf
        leftover = 1.0 - conf
        others = [i for i in range(n_classes) if i != cls]
        # Spread the remaining mass, occasionally on a rival class (ambiguity).
        rival = rng.choice(others) if rng.random() < 0.45 else None
        if rival is not None:
            probs[rival] = leftover * rng.uniform(0.55, 0.95)
            rest = leftover - probs[rival]
        else:
            rest = leftover
        share = rest / max(1, len(others))
        for i in others:
            probs[i] += share * rng.uniform(0.5, 1.5)
        total = sum(probs) or 1.0
        probs = [p / total for p in probs]
        boxes.append({
            "cls": cls,
            "xyxy": [(cx - w / 2) * width, (cy - h / 2) * height,
                     (cx + w / 2) * width, (cy + h / 2) * height],
            "probs": probs,
            "conf": probs[cls],
        })
    return boxes


def generate_mock_dataset(
    root: Path,
    *,
    n_images: int = 240,
    seed: int = 7,
    pool_size: int | None = None,
    seed_size: int = 24,
    val_size: int = 24,
    test_size: int = 24,
    multi_image_groups: int = 6,
    image_size: tuple[int, int] = (320, 180),
    taxonomy_path: Path | None = None,
    overwrite: bool = False,
) -> MockDatasetSpec:
    """Create a complete synthetic dataset and return its description."""
    root = Path(root)
    if root.exists():
        if not overwrite:
            existing = list(root.glob("*"))
            if existing:
                raise FileExistsError(f"mock dataset already exists: {root}")
        else:
            import shutil

            shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)

    pool_size = pool_size if pool_size is not None else n_images - seed_size - val_size - test_size
    if pool_size + seed_size + val_size + test_size != n_images:
        raise ValueError("split sizes must sum to n_images")

    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # --- split assignment ---------------------------------------------------
    names: list[tuple[str, str]] = []
    for i in range(seed_size):
        names.append((f"mock_seed_{i:04d}.jpg", "train_seed"))
    for i in range(val_size):
        names.append((f"mock_val_{i:04d}.jpg", "val"))
    for i in range(test_size):
        names.append((f"mock_test_{i:04d}.jpg", "test"))
    for i in range(pool_size):
        names.append((f"mock_pool_{i:05d}.jpg", "pool"))
    names.sort(key=lambda item: item[0])

    # --- leakage groups: a few multi-image groups inside the pool -----------
    pool_names = [n for n, s in names if s == "pool"]
    group_members: dict[str, list[str]] = {}
    if multi_image_groups > 0 and pool_names:
        step = max(1, len(pool_names) // (multi_image_groups + 1))
        for g in range(multi_image_groups):
            start = g * step
            if start + 2 > len(pool_names):
                break
            members = pool_names[start:start + 2 + (g % 3)]
            group_members[_group_id(members)] = members

    # --- write images -------------------------------------------------------
    width, height = image_size
    manifest_rows: list[dict[str, Any]] = []
    for name, split in names:
        scene = rng.choice(SCENES)
        timeofday = rng.choices(TIMEOFDAY, weights=[0.526, 0.399, 0.05, 0.025])[0]
        weather = rng.choices(WEATHER, weights=[0.70, 0.068, 0.074, 0.002, 0.04, 0.116])[0]
        folder = root / split / "images"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / name
        _write_image(path, np_rng, image_size, scene)
        # The hashes are computed exactly like TV1 does, so the mock manifest
        # is verifiable by TV1's own audit code.
        hashes = image_hashes(path)
        manifest_rows.append({
            "image_id": name,
            "base_split": split,
            "active_split": split,
            "selected_round": "",
            "image_path": f"{split}/images/{name}",
            "label_path": "",
            "label_status": "unlabeled",
            "group_id": "",  # filled below
            "md5": hashes["md5"],
            "pixel_md5": hashes["pixel_md5"],
            "phash": hashes["phash"],
            "width": hashes["width"],
            "height": hashes["height"],
            "scene": scene,
            "timeofday": timeofday,
            "weather": weather,
            "sequence_id": "",  # BDD100K has empty sequence_id - kept for parity
            "_boxes": _mock_boxes(rng, width, height, len(CLASS_NAMES)),
        })

    # --- assign group ids ---------------------------------------------------
    name_to_group = {n: gid for gid, members in group_members.items() for n in members}
    for row in manifest_rows:
        row["group_id"] = name_to_group.get(row["image_id"], _group_id([row["image_id"]]))

    # --- persist the mock pre-label (TV2 style) ------------------------------
    prelabel_dir = root / "prelabel"
    prelabel_dir.mkdir(parents=True, exist_ok=True)
    prelabel_rows = []
    for row in manifest_rows:
        prelabel_rows.append({
            "image_id": row["image_id"],
            "model_id": "mock-prelabel-v0",
            "boxes": json.dumps(row["_boxes"], separators=(",", ":")),
        })
    write_csv(prelabel_dir / "prelabel_predictions.csv", prelabel_rows,
              ["image_id", "model_id", "boxes"])

    # --- manifest ------------------------------------------------------------
    public_rows = [{k: v for k, v in row.items() if not k.startswith("_")} for row in manifest_rows]
    write_csv(root / "metadata" / "data_manifest.csv", public_rows, MANIFEST_COLUMNS)

    # --- split descriptor ----------------------------------------------------
    taxonomy_path = Path(taxonomy_path) if taxonomy_path else Path("config/classes.json")
    taxonomy_digest = file_sha256(taxonomy_path) if taxonomy_path.is_file() else "unknown"
    split = {
        "version": "mock-1.0",
        "mode": "copy",
        "random_seed": seed,
        "phash_threshold": 4,
        "base_total": len(manifest_rows),
        "taxonomy_sha256": taxonomy_digest,
        "quotas": {"train_seed": seed_size, "val": val_size, "test": test_size, "pool": pool_size},
        "group_count": len(manifest_rows) - sum(len(v) - 1 for v in group_members.values()),
        "multi_image_groups": len(group_members),
        "max_group_size": max([len(v) for v in group_members.values()] + [1]),
        "active_pool_count": pool_size,
        "active_train_count": seed_size,
        "rounds": [{
            "round": 0,
            "source_split": "train_seed",
            "images": seed_size,
            "label_source": "human_reviewed",
            "instances": {name: 0 for name in CLASS_NAMES},
        }],
        # --- fields TV1's own split.json also carries -------------------
        "schema_version": 1,
        "classes": list(CLASS_NAMES),
        "algorithm": "synthetic_mock (Pillar 1) - not the TV1 greedy allocator",
        "slices": {
            split_name: {
                key: {value: 0 for value in sorted({r[key] for r in manifest_rows
                                                    if r["base_split"] == split_name})}
                for key in ("scene", "timeofday", "weather")
            }
            for split_name in ("train_seed", "val", "test", "pool")
        },
        "audit": {
            "status": "PASS",
            "cross_split_groups": 0,
            "affected_images": 0,
            "detected_leakage_pct": 0.0,
            "group_plan_mismatches": 0,
            "sequence_coverage_pct": 0.0,
            "checks": ["filename_casefold", "source_md5", "file_md5", "pixel_md5",
                       "phash_connected_components", "explicit_sequence_id"],
            "limitations": "scene/timeofday are slices, not sequence identifiers; "
                           "pHash cannot detect all semantic overlap",
            "notes": "synthetic dataset generated by TV5 Pillar 1; audit values are "
                     "asserted, not measured against real TV1 artefacts",
        },
    }
    write_json(root / "metadata" / "split.json", split)

    # --- class distribution --------------------------------------------------
    distribution = []
    for index, name in enumerate(CLASS_NAMES):
        presence = sum(
            1 for row in manifest_rows
            if any(b["cls"] == index for b in row["_boxes"])
        )
        instances = sum(
            1 for row in manifest_rows for b in row["_boxes"] if b["cls"] == index
        )
        distribution.append({
            "split": "pool", "label_source": "mock_prelabel", "class_id": str(index),
            "class_name": name, "images": str(pool_size),
            "images_with_class": str(presence), "instances": str(instances),
            "image_presence_pct": f"{100 * presence / max(1, pool_size):.4f}",
            "global_presence_pct": "", "deviation_pp": "",
        })
    write_csv(root / "metadata" / "class_distribution.csv", distribution, list(distribution[0]))

    atomic_text(root / "metadata" / "README.txt",
                "Synthetic dataset generated by TV5 Pillar 1 for testing only.\n")

    return MockDatasetSpec(
        root=root,
        n_images=len(manifest_rows),
        seed=seed,
        pool_size=pool_size,
        seed_size=seed_size,
        val_size=val_size,
        test_size=test_size,
        multi_image_groups=len(group_members),
        image_size=image_size,
    )


def ensure_mock_inputs(config, request) -> MockDatasetSpec:
    """Make sure a usable dataset exists for the given configuration.

    If the real dataset (from ``datasets.yaml``) is already present, nothing is
    generated and the real one is used. Otherwise a synthetic dataset is
    created under ``<work_dir>/mock_<dataset_id>`` and the configuration is
    redirected to it.
    """
    from ..shared.config import DatasetSpec

    spec = config.dataset
    if (Path(spec.root) / spec.manifest).is_file():
        return MockDatasetSpec(
            root=Path(spec.root),
            n_images=0, seed=config.seed, pool_size=0, seed_size=0,
            val_size=0, test_size=0, multi_image_groups=0, image_size=(0, 0),
        )

    mock_root = Path(config.work_dir) / f"mock_{spec.id}"
    size = int(request.extra.get("mock_images", 240))
    generated = generate_mock_dataset(
        mock_root,
        n_images=size,
        seed=config.seed,
        taxonomy_path=Path(spec.taxonomy),
        overwrite=True,
    )

    # Redirect the config to the synthetic dataset.
    config.dataset = DatasetSpec.from_dict({
        "id": spec.id,
        "adapter": "manifest_csv",
        "root": generated.root.as_posix(),
        "pool_split": spec.pool_split,
        "images_dir": spec.images_dir,
        "manifest": spec.manifest,
        "manifest_key": spec.manifest_key,
        "split_config": spec.split_config,
        "taxonomy": spec.taxonomy,
        "id_column": spec.id_column,
        "group_column": spec.group_column,
        "md5_column": spec.md5_column,
        "context_columns": spec.context_columns,
        "eval_split": spec.eval_split,
        "eval_labels_dir": spec.eval_labels_dir,
        "image_size": list(generated.image_size),
        "small_area_px": spec.small_area_px,
        "exclude_splits": spec.exclude_splits,
    })
    return generated
