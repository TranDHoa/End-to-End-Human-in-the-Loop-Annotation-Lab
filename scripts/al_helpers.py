"""Shared validation and metric helpers for the active-learning tools."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import yaml

from scripts.common import read_csv, taxonomy, validate_yolo


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
ROUND_PATTERN = re.compile(r"round_(\d+)$")
IOU_THRESHOLDS = tuple(round(0.5 + 0.05 * index, 2) for index in range(10))


def class_names(classes_path: Path) -> list[str]:
    names, _, _ = taxonomy(classes_path)
    return names


def validate_split(root: Path, num_classes: int, expected_images: int | None = None) -> list[Path]:
    images_dir = root / "images"
    labels_dir = root / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise FileNotFoundError(f"Expected images/ and labels/ under {root}")

    images = sorted(
        path for path in images_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    labels = sorted(labels_dir.rglob("*.txt"))
    image_stems = [path.relative_to(images_dir).with_suffix("").as_posix() for path in images]
    label_stems = [path.relative_to(labels_dir).with_suffix("").as_posix() for path in labels]
    if len(set(image_stems)) != len(image_stems):
        raise ValueError(f"{root}: duplicate image stems")
    if set(image_stems) != set(label_stems):
        missing = sorted(set(image_stems) - set(label_stems))
        extra = sorted(set(label_stems) - set(image_stems))
        raise ValueError(
            f"{root}: image/label mismatch; missing={missing[:5]}, extra={extra[:5]}"
        )
    if expected_images is not None and len(images) != expected_images:
        raise ValueError(f"{root}: expected {expected_images} images, found {len(images)}")
    if not images:
        raise ValueError(f"{root}: no images found")

    for label in labels:
        validate_yolo(label, num_classes)
    return images


def load_manifest(path: Path) -> list[dict[str, str]]:
    rows = read_csv(path)
    required = {
        "image_id", "base_split", "active_split", "label_status",
        "selected_round", "image_path", "group_id",
    }
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"{path}: manifest is empty or missing columns {sorted(required)}")
    ids = [row["image_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate image_id values")
    return rows


def validate_training_rounds(
    dataset_root: Path,
    round_number: int,
    manifest_path: Path,
    classes_path: Path,
) -> tuple[list[Path], list[Path], list[dict[str, str]]]:
    if round_number < 0:
        raise ValueError("round must be nonnegative")
    round_dirs: dict[int, Path] = {}
    for path in dataset_root.glob("round_*"):
        if path.is_dir():
            match = ROUND_PATTERN.fullmatch(path.name)
            if match:
                round_dirs[int(match.group(1))] = path
    expected_rounds = list(range(round_number + 1))
    if sorted(round_dirs) != expected_rounds:
        raise ValueError(
            f"Expected exactly released round directories {expected_rounds}; "
            f"found {sorted(round_dirs)} under {dataset_root}"
        )

    names = class_names(classes_path)
    manifest = load_manifest(manifest_path)
    manifest_by_round: dict[int, dict[str, dict[str, str]]] = {}
    for row in manifest:
        if row["active_split"] != "train" or row["label_status"] != "reviewed":
            continue
        try:
            selected_round = int(row["selected_round"])
        except (TypeError, ValueError):
            raise ValueError(f"Reviewed train image has invalid selected_round: {row['image_id']}")
        if selected_round < 0 or selected_round > round_number:
            continue
        manifest_by_round.setdefault(selected_round, {})[row["image_id"]] = row

    seen_names: set[str] = set()
    training_groups: set[str] = set()
    for current_round in expected_rounds:
        root = round_dirs[current_round]
        images = validate_split(root, len(names))
        found_names = {path.name for path in images}
        if len(found_names) != len(images):
            raise ValueError(f"{root}: image names are not unique")
        duplicates = seen_names & found_names
        if duplicates:
            raise ValueError(f"Images repeated across training rounds: {sorted(duplicates)[:5]}")
        seen_names.update(found_names)
        expected_paths = {
            path.name: f"round_{current_round}/images/{path.name}" for path in images
        }
        round_rows = manifest_by_round.get(current_round, {})
        actual_paths = {
            image_id: row["image_path"].replace("\\", "/")
            for image_id, row in round_rows.items()
        }
        if actual_paths != expected_paths:
            raise ValueError(f"{root}: images do not match reviewed entries in {manifest_path}")
        training_groups.update(
            row["group_id"] or row["image_id"] for row in round_rows.values()
        )

    validation_root = dataset_root / "val"
    validation_images = validate_split(validation_root, len(names))
    validation_rows = {
        row["image_id"]: row
        for row in manifest
        if row["base_split"] == "val" and row["active_split"] == "val"
    }
    validation_names = {path.name for path in validation_images}
    if set(validation_rows) != validation_names:
        raise ValueError(f"{validation_root}: images do not match val entries in {manifest_path}")
    overlap = seen_names & validation_names
    if overlap:
        raise ValueError(f"Training and validation images overlap: {sorted(overlap)[:5]}")
    validation_groups = {
        row["group_id"] or row["image_id"] for row in validation_rows.values()
    }
    group_overlap = training_groups & validation_groups
    if group_overlap:
        raise ValueError(
            f"Training and validation share leakage groups: {sorted(group_overlap)[:5]}"
        )
    return [round_dirs[index] / "images" for index in expected_rounds], validation_images, manifest


def write_dataset_yaml(
    path: Path,
    train_image_dirs: list[Path],
    validation_image_dir: Path,
    names: list[str],
) -> None:
    payload = {
        "path": ".",
        "train": [str(directory.resolve()) for directory in train_image_dirs],
        "val": str(validation_image_dir.resolve()),
        "names": {index: name for index, name in enumerate(names)},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _command_output(command: list[str], cwd: Path) -> str | None:
    """Return stripped stdout, or None when the tool is missing or the command fails."""
    try:
        completed = subprocess.run(
            command, cwd=cwd, check=True, text=True, capture_output=True, timeout=600
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return completed.stdout.strip()


def collect_data_version(
    repo_root: Path,
    dataset_root: Path,
    round_number: int,
    manifest_path: Path,
) -> dict[str, Any]:
    """Record which released data a model was trained on and whether it can be trusted.

    Reads the DVC pointers for rounds 0..N, metadata and val, the Git commit, and
    `dvc status` (does the workspace data still match the pointers?). `released` is
    true only when every check passes; `problems` lists what failed.
    """
    info: dict[str, Any] = {
        "source": "external_dataset_root",
        "manifest_sha256": sha256_file(manifest_path),
        "git_commit": None,
        "git_describe": None,
        "dvc_pointers": None,
        "pointer_files_modified": None,
        "dvc_status_clean": None,
        "released": False,
        "problems": ["dataset root is not the repository dataset/ directory"],
    }
    if dataset_root.resolve() != (repo_root / "dataset").resolve():
        return info

    pointer_names = [f"round_{index}.dvc" for index in range(round_number + 1)]
    pointer_names += ["metadata.dvc", "val.dvc"]
    pointers: dict[str, dict[str, Any] | None] = {}
    for name in pointer_names:
        path = repo_root / "dataset" / name
        if not path.is_file():
            pointers[name] = None
            continue
        outs = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("outs") or [{}]
        pointers[name] = {
            "md5": outs[0].get("md5"),
            "nfiles": outs[0].get("nfiles"),
            "size": outs[0].get("size"),
        }
    relative = [f"dataset/{name}" for name in pointer_names]
    existing = [path for path, name in zip(relative, pointer_names) if pointers[name]]
    git_status = _command_output(["git", "status", "--porcelain", "--", *relative], repo_root)
    dvc_status = (
        _command_output(["dvc", "status", "--json", *existing], repo_root) if existing else None
    )
    dvc_clean: bool | None = None
    if dvc_status is not None:
        try:
            dvc_clean = json.loads(dvc_status or "{}") == {}
        except json.JSONDecodeError:
            dvc_clean = None

    problems: list[str] = []
    missing = [name for name, value in pointers.items() if value is None]
    if missing:
        problems.append(f"DVC pointers not released: {missing}")
    if git_status is None:
        problems.append("could not run git status")
    elif git_status:
        problems.append("DVC pointer files have uncommitted changes")
    if dvc_clean is None:
        problems.append("could not run dvc status")
    elif not dvc_clean:
        problems.append("workspace data differs from DVC pointers (dvc status)")

    info.update(
        source="repository",
        git_commit=_command_output(["git", "rev-parse", "HEAD"], repo_root),
        git_describe=_command_output(
            ["git", "describe", "--tags", "--always", "--dirty"], repo_root
        ),
        dvc_pointers=pointers,
        pointer_files_modified=None if git_status is None else bool(git_status),
        dvc_status_clean=dvc_clean,
        released=not problems,
        problems=problems,
    )
    return info


def require_released_data(info: dict[str, Any]) -> None:
    if not info["released"]:
        raise ValueError(
            "Training data is not a released, unmodified round: "
            + "; ".join(info["problems"])
            + ". Run `git pull --ff-only origin main` and `--pull`, or pass "
            "--allow-unreleased-data for experiments that must not be handed off."
        )


def extract_metrics(results: Any, names: list[str]) -> dict[str, Any]:
    box = results.box
    ap = np.asarray(box.ap)
    ap_class_ids = [int(value) for value in box.ap_class_index]
    per_class_ap: dict[int, dict[str, float | None]] = {}
    for row_index, class_id in enumerate(ap_class_ids):
        if ap.ndim != 2 or row_index >= ap.shape[0]:
            continue
        per_class_ap[class_id] = {
            f"{threshold:.2f}": (
                float(ap[row_index, column])
                if column < ap.shape[1] and np.isfinite(ap[row_index, column])
                else None
            )
            for column, threshold in enumerate(IOU_THRESHOLDS)
        }
    maps = np.asarray(box.maps).reshape(-1)
    per_class = {
        str(class_id): {
            "name": name,
            "ap50": per_class_ap.get(class_id, {}).get("0.50"),
            "ap50_95": float(maps[class_id]) if class_id < len(maps) else None,
            "ap_by_iou": per_class_ap.get(class_id, {}),
        }
        for class_id, name in enumerate(names)
    }
    map_by_iou: dict[str, float | None] = {}
    for column, threshold in enumerate(IOU_THRESHOLDS):
        if ap.ndim != 2 or column >= ap.shape[1]:
            map_by_iou[f"{threshold:.2f}"] = None
            continue
        valid_ap = ap[:, column][np.isfinite(ap[:, column])]
        map_by_iou[f"{threshold:.2f}"] = (
            float(np.mean(valid_ap)) if valid_ap.size else None
        )
    return {
        "precision": float(box.mp),
        "recall": float(box.mr),
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "map_by_iou": map_by_iou,
        "per_class": per_class,
    }


def top_k_detections(
    model: Any,
    images: list[Path],
    names: list[str],
    limit: int,
    **predict_options: Any,
) -> list[dict[str, Any]]:
    if limit < 1:
        raise ValueError("Top-K limit must be positive")

    def values(value: Any) -> list[Any]:
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "tolist"):
            return value.tolist()
        return list(value)

    def predictions() -> Iterator[Any]:
        # Ultralytics turns a list source into ONE batch whatever `batch` says (300 val
        # images ran a 15 GB Kaggle GPU out of memory), so the list is fed `batch` at a time.
        sources = [str(image) for image in images]
        size = max(1, int(predict_options.get("batch") or 16))
        for start in range(0, len(sources), size):
            yield from model.predict(source=sources[start:start + size], stream=True, **predict_options)

    ranked: list[dict[str, Any]] = []
    for result in predictions():
        boxes = result.boxes
        confidences = values(boxes.conf)
        class_ids = values(boxes.cls)
        coordinates = values(boxes.xyxy)
        if not (len(confidences) == len(class_ids) == len(coordinates)):
            raise ValueError(f"Inconsistent prediction arrays for {result.path}")
        for confidence, class_id, xyxy in zip(confidences, class_ids, coordinates):
            class_index = int(class_id)
            if class_index < 0 or class_index >= len(names):
                raise ValueError(f"Prediction has unknown class ID {class_index}")
            ranked.append(
                {
                    "image_id": Path(result.path).name,
                    "class_id": class_index,
                    "class_name": names[class_index],
                    "confidence": float(confidence),
                    "x1": float(xyxy[0]),
                    "y1": float(xyxy[1]),
                    "x2": float(xyxy[2]),
                    "y2": float(xyxy[3]),
                }
            )
    ranked.sort(
        key=lambda row: (
            -row["confidence"],
            row["image_id"],
            row["class_id"],
            row["x1"],
            row["y1"],
            row["x2"],
            row["y2"],
        )
    )
    return [
        {"rank": rank, **row}
        for rank, row in enumerate(ranked[:limit], start=1)
    ]


def validate_previous_metrics(
    round_number: int,
    model: str,
    class_names_by_id: dict[str, str],
    previous: dict[str, Any],
) -> None:
    if model != previous.get("model"):
        raise ValueError("Cannot compare metrics from different model families")
    if previous.get("validation_split") != "val":
        raise ValueError("Round comparisons must use the validation split")
    if round_number != previous.get("round", -2) + 1:
        raise ValueError("Previous metrics must be from the immediately preceding round")
    if class_names_by_id.keys() != previous["per_class"].keys():
        raise ValueError("Class IDs differ between the current and previous metrics")
    for class_id, name in class_names_by_id.items():
        if name != previous["per_class"][class_id]["name"]:
            raise ValueError(f"Class name changed for ID {class_id}")


def metric_deltas(current: dict[str, Any], previous: dict[str, Any]) -> dict[str, Any]:
    validate_previous_metrics(
        current["round"],
        current["model"],
        {
            class_id: class_metrics["name"]
            for class_id, class_metrics in current["per_class"].items()
        },
        previous,
    )

    def difference(now: Any, before: Any) -> float | None:
        return round(float(now) - float(before), 6) if now is not None and before is not None else None

    scalar_deltas = {
        key: difference(current[key], previous[key])
        for key in ("precision", "recall", "map50", "map50_95")
    }
    per_class_deltas = {
        class_id: {
            "name": current["per_class"][class_id]["name"],
            "ap50": difference(
                current["per_class"][class_id]["ap50"],
                previous["per_class"][class_id]["ap50"],
            ),
            "ap50_95": difference(
                current["per_class"][class_id]["ap50_95"],
                previous["per_class"][class_id]["ap50_95"],
            ),
            "ap_by_iou": {
                threshold: difference(
                    current["per_class"][class_id].get("ap_by_iou", {}).get(threshold),
                    previous["per_class"][class_id].get("ap_by_iou", {}).get(threshold),
                )
                for threshold in current["per_class"][class_id].get("ap_by_iou", {})
            },
        }
        for class_id in current["per_class"]
    }
    iou_deltas = {
        threshold: difference(value, previous.get("map_by_iou", {}).get(threshold))
        for threshold, value in current.get("map_by_iou", {}).items()
    }
    return {
        "previous_round": previous["round"],
        "metrics": scalar_deltas,
        "map_by_iou": iou_deltas,
        "per_class": per_class_deltas,
    }


