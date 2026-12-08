#!/usr/bin/env python3
"""Train a released AL round, validate it, and export model metrics for handoff."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
import time
from pathlib import Path, PureWindowsPath
from typing import Any

import yaml

from scripts.al_helpers import (
    IMAGE_SUFFIXES,
    class_names,
    collect_data_version,
    extract_metrics,
    metric_deltas,
    require_released_data,
    sha256_file,
    top_k_detections,
    validate_previous_metrics,
    validate_training_rounds,
    write_dataset_yaml,
)
from scripts.common import read_json, write_csv, write_json


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS = {"yolo26n": "yolo26n.pt", "rtdetr_l": "rtdetr-l.pt"}
ULTRALYTICS_VERSION = "8.4.228"
TRAINING_RUN_DIR = "training_run"
HANDOFF_FILES = (
    "best.pt",
    "metrics.json",
    "round_metrics.csv",
    "training_report.md",
    "top_k_detections.csv",
    "run_metadata.json",
    "results.csv",
    "train_args.yaml",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, required=True, help="Latest released QC round to include")
    parser.add_argument("--dataset-root", type=Path, default=PROJECT_ROOT / "dataset")
    parser.add_argument("--manifest", type=Path, help="Defaults to dataset-root/metadata/data_manifest.csv")
    parser.add_argument("--classes", type=Path, default=PROJECT_ROOT / "config/classes.json")
    parser.add_argument("--model", choices=sorted(DEFAULT_WEIGHTS), default="yolo26n")
    parser.add_argument("--weights", help="Pretrained weights or a prior checkpoint")
    parser.add_argument("--output", type=Path, help="Defaults to artifacts/models/round_N")
    parser.add_argument(
        "--previous-metrics",
        type=Path,
        help="Metrics from round N-1; defaults to artifacts/models/round_N-1/metrics.json if present",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=100, help="Highest-confidence val detections to export")
    parser.add_argument("--device", default="0", help="Ultralytics device, e.g. 0 or cpu")
    parser.add_argument("--pull", action="store_true", help="Pull the released DVC rounds, val, and manifest first")
    parser.add_argument(
        "--allow-unreleased-data",
        action="store_true",
        help="Experiments only: train even if data does not match committed DVC pointers",
    )
    return parser.parse_args()


def pull_inputs(round_number: int) -> None:
    if round_number < 0:
        raise ValueError("--round must be nonnegative")
    team_targets = [f"dataset/round_{index}.dvc" for index in range(round_number + 1)]
    team_targets.append("dataset/metadata.dvc")
    base_targets = ["dataset/val.dvc"]
    for remote, targets in (("team_storage", team_targets), ("base_storage", base_targets)):
        command = ["dvc", "pull", "-r", remote, *targets, "-j", "2"]
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def stage_path(output: Path) -> Path:
    """Work-in-progress directory; it becomes `output` only when the package is complete."""
    return output.with_name(output.name + ".building")


def training_run_path(output: Path) -> Path:
    """Full Ultralytics run (last.pt, plots); kept locally beside the package, not in DVC."""
    return output.with_name(output.name + "_training_run")


def ensure_output_available(output: Path) -> None:
    """Fail early when a published package or its training history already exists."""
    if output.exists():
        if not output.is_dir():
            raise FileExistsError(f"Output path is not a directory: {output}")
        unexpected = [item for item in output.iterdir() if item.name != ".gitkeep"]
        if unexpected:
            raise FileExistsError(f"Output already contains files; choose a new path: {output}")
    history = training_run_path(output)
    if history.exists():
        raise FileExistsError(
            f"Training history from an earlier run exists: {history}; move it before retraining"
        )


def prepare_stage(output: Path) -> Path:
    """Create a fresh staging directory, preserving any interrupted earlier attempt."""
    ensure_output_available(output)
    stage = stage_path(output)
    if stage.exists():
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        failed = output.with_name(f"{output.name}.failed-{timestamp}")
        suffix = 1
        while failed.exists():
            failed = output.with_name(f"{output.name}.failed-{timestamp}-{suffix}")
            suffix += 1
        stage.rename(failed)
        print(f"An earlier run did not finish; its files were moved to {failed}")
    stage.mkdir(parents=True)
    return stage


def publish_stage(stage: Path, output: Path) -> None:
    """Publish a staged package as `output` only if every handoff file is present."""
    missing = [name for name in HANDOFF_FILES if not (stage / name).is_file()]
    if missing:
        raise RuntimeError(f"Round package is incomplete; kept {stage}. Missing: {missing}")
    unexpected = sorted(
        item.name for item in stage.iterdir()
        if item.name not in HANDOFF_FILES and item.name != TRAINING_RUN_DIR
    )
    if unexpected:
        raise RuntimeError(f"Unexpected files in {stage}: {unexpected}")
    ensure_output_available(output)
    run_dir = stage / TRAINING_RUN_DIR
    if run_dir.exists():
        run_dir.rename(training_run_path(output))
    if output.exists():
        shutil.rmtree(output)  # Verified empty or `.gitkeep` only; Windows cannot rename onto it.
    stage.rename(output)


def write_training_args(source: Path, destination: Path) -> None:
    """Keep the full hyperparameters without machine-specific absolute paths."""
    payload = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    for key in ("data", "project", "save_dir", "model"):
        value = payload.get(key)
        if isinstance(value, str) and value:
            payload[key] = PureWindowsPath(value).name
    destination.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def train(args: argparse.Namespace, output: Path, manifest: Path) -> tuple[Path, dict[str, Any]]:
    try:
        from ultralytics import RTDETR, YOLO
        import torch
        import ultralytics
    except ImportError as exc:
        raise RuntimeError(
            f"Ultralytics is required. Install it with "
            f"`python -m pip install ultralytics=={ULTRALYTICS_VERSION}`."
        ) from exc

    train_dirs, validation_images, _ = validate_training_rounds(
        args.dataset_root, args.round, manifest, args.classes
    )
    names = class_names(args.classes)
    data_version = getattr(args, "data_version", None) or collect_data_version(
        PROJECT_ROOT, args.dataset_root, args.round, manifest
    )
    previous_metrics_path = args.previous_metrics
    if previous_metrics_path is None and args.round > 0:
        candidate = PROJECT_ROOT / "artifacts" / "models" / f"round_{args.round - 1}" / "metrics.json"
        if candidate.is_file():
            previous_metrics_path = candidate
    previous_metrics = None
    if previous_metrics_path is not None:
        if not previous_metrics_path.is_file():
            raise FileNotFoundError(f"Previous metrics not found: {previous_metrics_path}")
        previous_metrics = read_json(previous_metrics_path)
        validate_previous_metrics(
            args.round,
            args.model,
            {str(class_id): name for class_id, name in enumerate(names)},
            previous_metrics,
        )
    val_dir = args.dataset_root / "val" / "images"
    model_class = YOLO if args.model == "yolo26n" else RTDETR
    weights = args.weights or DEFAULT_WEIGHTS[args.model]
    model = model_class(weights)
    checkpoint = output / "best.pt"
    with tempfile.TemporaryDirectory(prefix="al_training_data_") as temporary:
        temporary_root = Path(temporary)
        data_yaml = temporary_root / "data.yaml"
        write_dataset_yaml(data_yaml, train_dirs, val_dir, names)
        started = time.perf_counter()
        model.train(
            data=str(data_yaml),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            seed=args.seed,
            deterministic=True,
            device=args.device,
            workers=args.workers,
            # Written into the staging directory (not a temporary one) so epoch
            # history and last.pt survive both success and an interrupted run.
            project=str(output),
            name=TRAINING_RUN_DIR,
            exist_ok=False,
            plots=False,
        )
        train_seconds = time.perf_counter() - started
        training_dir = Path(model.trainer.save_dir)
        best_source = training_dir / "weights" / "best.pt"
        if not best_source.is_file():
            raise FileNotFoundError(f"Training did not produce checkpoint: {best_source}")
        for required in ("results.csv", "args.yaml"):
            if not (training_dir / required).is_file():
                raise FileNotFoundError(f"Training did not produce {training_dir / required}")

        shutil.copy2(best_source, checkpoint)
        shutil.copy2(training_dir / "results.csv", output / "results.csv")
        write_training_args(training_dir / "args.yaml", output / "train_args.yaml")
        evaluator = model_class(str(checkpoint))
        val_started = time.perf_counter()
        results = evaluator.val(
            data=str(data_yaml),
            split="val",
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            plots=False,
            project=str(temporary_root / "validation_runs"),
            name="val",
            exist_ok=False,
        )
        validation_seconds = time.perf_counter() - val_started
        top_k_started = time.perf_counter()
        top_detections = top_k_detections(
            evaluator,
            validation_images,
            names,
            args.top_k,
            conf=0.001,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            verbose=False,
        )
        top_k_seconds = time.perf_counter() - top_k_started
    validation = extract_metrics(results, names)
    metrics: dict[str, Any] = {
        "round": args.round,
        "model": args.model,
        "training_rounds": list(range(args.round + 1)),
        "training_images": sum(
            sum(
                1 for path in directory.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            )
            for directory in train_dirs
        ),
        "validation_images": len(validation_images),
        "validation_split": "val",
        "iou_thresholds": list(validation["map_by_iou"]),
        "top_k_requested": args.top_k,
        "top_k_score": "confidence",
        "top_k_detection_count": len(top_detections),
        "weights": Path(weights).name,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "top_k": args.top_k,
        "seed": args.seed,
        "device": args.device,
        "train_seconds": round(train_seconds, 2),
        "validation_seconds": round(validation_seconds, 2),
        "top_k_prediction_seconds": round(top_k_seconds, 2),
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": sha256_file(checkpoint),
        **validation,
    }
    comparison = metric_deltas(metrics, previous_metrics) if previous_metrics is not None else None
    metrics["change_vs_previous"] = comparison
    write_json(output / "metrics.json", metrics)
    write_json(
        output / "run_metadata.json",
        {
            "round": args.round,
            "model": args.model,
            "dataset_root": args.dataset_root.name,
            "manifest": manifest.name,
            "classes_file": args.classes.name,
            "classes_sha256": sha256_file(args.classes),
            "manifest_sha256": sha256_file(manifest),
            "training_rounds": list(range(args.round + 1)),
            "data_version": data_version,
            "validation_split": "val",
            "test_evaluated": False,
            "weights": Path(weights).name,
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "workers": args.workers,
            "top_k": args.top_k,
            "seed": args.seed,
            "device": args.device,
            "previous_metrics": previous_metrics_path.name if previous_metrics_path else None,
            "previous_metrics_sha256": (
                sha256_file(previous_metrics_path) if previous_metrics_path else None
            ),
            "checkpoint": checkpoint.name,
            "checkpoint_sha256": metrics["checkpoint_sha256"],
            "ultralytics_version": ultralytics.__version__,
            "torch_version": str(torch.__version__),
        },
    )
    traffic_sign_id = names.index("traffic sign")
    traffic_sign = metrics["per_class"][str(traffic_sign_id)]
    traffic_sign_ap = traffic_sign["ap50_95"]
    traffic_sign_text = f"{traffic_sign_ap:.4f}" if traffic_sign_ap is not None else "N/A"
    change_metrics = comparison["metrics"] if comparison else {}
    change_per_class = comparison["per_class"] if comparison else {}
    traffic_sign_change = change_per_class.get(str(traffic_sign_id), {})
    def delta_text(value: float | None) -> str:
        return f"{value:+.4f}" if value is not None else "N/A"
    report = [
        f"# Training report — round {args.round}",
        "",
        f"- Model: `{args.model}`",
        f"- Training data: QC-approved rounds 0–{args.round} ({metrics['training_images']} images)",
        f"- Validation: fixed `val` split ({len(validation_images)} images)",
        (
            f"- Data version: `{data_version.get('git_describe') or 'unknown'}` "
            f"(commit `{data_version.get('git_commit') or 'unknown'}`)"
        ),
        (
            "- Released data: yes"
            if data_version.get("released")
            else "- Released data: **NO — experiment only, do not hand off** ("
            + "; ".join(data_version.get("problems") or ["unknown"]) + ")"
        ),
        "- Test split: not used",
        f"- Checkpoint SHA-256: `{metrics['checkpoint_sha256']}`",
        "",
        "| Precision | Recall | mAP50 | mAP50–95 | Traffic sign AP50–95 |",
        "|---:|---:|---:|---:|---:|",
        (
            f"| {metrics['precision']:.4f} | {metrics['recall']:.4f} | "
            f"{metrics['map50']:.4f} | {metrics['map50_95']:.4f} | "
            f"{traffic_sign_text} |"
        ),
        "",
        "AP by IoU threshold (macro-average over evaluated classes):",
        "",
        "| IoU threshold | AP |",
        "|---:|---:|",
        *[
            f"| {threshold} | {value:.4f} |" if value is not None else f"| {threshold} | N/A |"
            for threshold, value in metrics["map_by_iou"].items()
        ],
        "",
        (
            f"Top-{args.top_k} confidence-ranked detections are in `top_k_detections.csv`. "
            "Confidence is a ranking score, not a correctness metric."
        ),
    ]
    if comparison:
        report.extend(
            [
                "",
                f"Change vs round {comparison['previous_round']}: "
                f"Precision {delta_text(change_metrics['precision'])}; "
                f"Recall {delta_text(change_metrics['recall'])}; "
                f"mAP50 {delta_text(change_metrics['map50'])}; "
                f"mAP50–95 {delta_text(change_metrics['map50_95'])}; "
                f"traffic sign AP50–95 {delta_text(traffic_sign_change.get('ap50_95'))}.",
                "",
                "| IoU threshold | Change in mAP |",
                "|---:|---:|",
                *[
                    (
                        f"| {threshold} | {delta_text(value)} |"
                        if value is not None
                        else f"| {threshold} | N/A |"
                    )
                    for threshold, value in comparison["map_by_iou"].items()
                ],
            ]
        )
    else:
        report.extend(["", "Previous-round metrics unavailable; change values are not calculated."])
    report.append("Validation metrics may guide model decisions. The test set was not used.")
    (output / "training_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    csv_row = {
        "round": args.round,
        "model": args.model,
        "compared_to_round": comparison["previous_round"] if comparison else None,
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "map50": metrics["map50"],
        "map50_95": metrics["map50_95"],
        **{
            f"map_iou_{threshold.replace('.', '_')}": value
            for threshold, value in metrics["map_by_iou"].items()
        },
        "traffic_sign_ap50": traffic_sign["ap50"],
        "traffic_sign_ap50_95": traffic_sign_ap,
        "delta_precision": change_metrics.get("precision"),
        "delta_recall": change_metrics.get("recall"),
        "delta_map50": change_metrics.get("map50"),
        "delta_map50_95": change_metrics.get("map50_95"),
        **{
            f"delta_map_iou_{threshold.replace('.', '_')}": value
            for threshold in metrics["map_by_iou"]
            for value in [(comparison or {}).get("map_by_iou", {}).get(threshold)]
        },
        "delta_traffic_sign_ap50": traffic_sign_change.get("ap50"),
        "delta_traffic_sign_ap50_95": traffic_sign_change.get("ap50_95"),
    }
    write_csv(
        output / "round_metrics.csv",
        [csv_row],
        list(csv_row),
    )
    write_csv(
        output / "top_k_detections.csv",
        top_detections,
        ["rank", "image_id", "class_id", "class_name", "confidence", "x1", "y1", "x2", "y2"],
    )
    return checkpoint, metrics


def main() -> None:
    args = parse_args()
    if args.round < 0 or min(args.epochs, args.imgsz, args.batch, args.workers, args.top_k) < 1:
        raise ValueError(
            "round must be nonnegative; epochs, imgsz, batch, workers, and top-k must be positive"
        )
    manifest = args.manifest or args.dataset_root / "metadata" / "data_manifest.csv"
    output = args.output or PROJECT_ROOT / "artifacts" / "models" / f"round_{args.round}"
    if args.pull:
        if args.dataset_root.resolve() != (PROJECT_ROOT / "dataset").resolve():
            raise ValueError("--pull currently requires the repository's dataset/ directory")
        pull_inputs(args.round)
    ensure_output_available(output)
    args.data_version = collect_data_version(PROJECT_ROOT, args.dataset_root, args.round, manifest)
    if not args.allow_unreleased_data:
        require_released_data(args.data_version)

    stage = prepare_stage(output)
    _, metrics = train(args, stage, manifest)
    publish_stage(stage, output)
    comparison = metrics["change_vs_previous"]
    change_summary = "No previous-round comparison."
    if comparison:
        change_summary = f"Compared with round {comparison['previous_round']}."
    print(
        f"Completed round {args.round}: package={output}; "
        f"training history={training_run_path(output)}; "
        f"val mAP50-95={metrics['map50_95']:.4f}; {change_summary}"
    )


if __name__ == "__main__":
    main()
