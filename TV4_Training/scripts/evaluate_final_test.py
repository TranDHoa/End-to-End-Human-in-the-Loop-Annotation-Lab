#!/usr/bin/env python3
"""Compare baseline and final checkpoints once on the sealed test split."""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Any

from scripts.al_helpers import (
    class_names,
    extract_metrics,
    validate_split,
    write_dataset_yaml,
)
from scripts.common import write_json


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Round 0 checkpoint")
    parser.add_argument("--final", type=Path, required=True, help="Final-round checkpoint")
    parser.add_argument("--model", choices=("yolo26n", "rtdetr_l"), required=True)
    parser.add_argument("--test-root", type=Path, required=True, help="Private test folder with images/ and labels/")
    parser.add_argument("--classes", type=Path, default=PROJECT_ROOT / "config/classes.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="0")
    parser.add_argument(
        "--confirm-final",
        action="store_true",
        help="Required acknowledgement: this is the one-time final test evaluation.",
    )
    return parser.parse_args()


def evaluate_checkpoint(
    checkpoint: Path,
    model_key: str,
    data_yaml: Path,
    names: list[str],
    args: argparse.Namespace,
    run_name: str,
) -> dict[str, Any]:
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    from ultralytics import RTDETR, YOLO

    model_class = YOLO if model_key == "yolo26n" else RTDETR
    evaluator = model_class(str(checkpoint))
    results = evaluator.val(
        data=str(data_yaml),
        split="val",
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        plots=False,
        project=str(args.output / "evaluation_runs"),
        name=run_name,
        exist_ok=False,
    )
    return {
        "checkpoint": checkpoint.name,
        **extract_metrics(results, names),
    }


def format_metric(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.4f}"


def main() -> None:
    args = parse_args()
    if not args.confirm_final:
        raise ValueError("Pass --confirm-final only after all AL rounds are complete")
    if min(args.imgsz, args.batch, args.workers) < 1:
        raise ValueError("imgsz, batch, and workers must be positive")
    if args.output.exists():
        if not args.output.is_dir() or any(args.output.iterdir()):
            raise FileExistsError(f"Output already contains files: {args.output}")
    names = class_names(args.classes)
    test_images = validate_split(args.test_root, len(names))
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="al_final_test_data_") as temporary:
        data_yaml = Path(temporary) / "test_data.yaml"
        write_dataset_yaml(
            data_yaml, [args.test_root / "images"], args.test_root / "images", names
        )
        baseline = evaluate_checkpoint(
            args.baseline, args.model, data_yaml, names, args, "baseline_round_0"
        )
        final = evaluate_checkpoint(
            args.final, args.model, data_yaml, names, args, "final_model"
        )
    traffic_sign_id = names.index("traffic sign")
    payload = {
        "evaluation": "one_time_final_test",
        "split": "test",
        "images": len(test_images),
        "model": args.model,
        "baseline_round": 0,
        "final_checkpoint": args.final.name,
        "baseline": baseline,
        "final": final,
        "test_metrics_for_training_decisions": False,
        "traffic_sign_class_id": traffic_sign_id,
        "traffic_sign_ap50_95": {
            "baseline": baseline["per_class"][str(traffic_sign_id)]["ap50_95"],
            "final": final["per_class"][str(traffic_sign_id)]["ap50_95"],
        },
    }
    write_json(args.output / "test_metrics.json", payload)
    report = [
        "# Final blind-test comparison",
        "",
        f"- Split: fixed private `test` ({len(test_images)} images)",
        f"- Model: `{args.model}`",
        "- This report is for final reporting only; do not use it to tune or select a future round.",
        "",
        "| Checkpoint | mAP50–95 | Traffic sign AP50–95 |",
        "|---|---:|---:|",
        (
            f"| Baseline round 0 | {baseline['map50_95']:.4f} | "
            f"{format_metric(payload['traffic_sign_ap50_95']['baseline'])} |"
        ),
        (
            f"| Final | {final['map50_95']:.4f} | "
            f"{format_metric(payload['traffic_sign_ap50_95']['final'])} |"
        ),
        "",
        "The test split was not used for training, checkpoint selection, or hard-case mining.",
    ]
    (args.output / "test_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Final test evaluation complete: {args.output / 'test_metrics.json'}")


if __name__ == "__main__":
    main()
