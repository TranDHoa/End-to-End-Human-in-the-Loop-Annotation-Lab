#!/usr/bin/env python3
"""Pull a released round, upload a private Kaggle dataset version, run training, and download outputs."""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from scripts.al_helpers import (
    collect_data_version,
    require_released_data,
    validate_training_rounds,
)
from scripts.common import read_csv, write_json
from TV4_Training.scripts.run_round import (
    PROJECT_ROOT,
    TRAINING_RUN_DIR,
    ULTRALYTICS_VERSION,
    ensure_output_available,
    prepare_stage,
    publish_stage,
    pull_inputs,
    training_run_path,
)


REFERENCE_PATTERN = re.compile(r"^[A-Za-z0-9_-]+/[A-Za-z0-9_-]+$")
CODE_FILES = (
    Path("scripts") / "__init__.py",
    Path("scripts") / "common.py",
    Path("scripts") / "al_helpers.py",
    Path("TV4_Training") / "scripts" / "run_round.py",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--kaggle-dataset", required=True, help="Existing private Kaggle dataset owner/slug")
    parser.add_argument("--kaggle-kernel", required=True, help="Kaggle kernel owner/slug to update and run")
    parser.add_argument("--dataset-root", type=Path, default=PROJECT_ROOT / "dataset")
    parser.add_argument("--manifest", type=Path, help="Defaults to dataset-root/metadata/data_manifest.csv")
    parser.add_argument("--classes", type=Path, default=PROJECT_ROOT / "config" / "classes.json")
    parser.add_argument("--model", choices=("yolo26n", "rtdetr_l"), default="yolo26n")
    parser.add_argument("--weights", help="Pretrained weights identifier available in Kaggle")
    parser.add_argument("--previous-metrics", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--machine-shape", default="NvidiaTeslaT4")
    parser.add_argument("--enable-internet", action="store_true")
    parser.add_argument("--timeout-seconds", type=int, default=43200)
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--skip-dvc-pull", action="store_true")
    parser.add_argument(
        "--allow-unreleased-data",
        action="store_true",
        help="Experiments only: upload even if data does not match committed DVC pointers",
    )
    parser.add_argument(
        "--confirm-upload",
        action="store_true",
        help="Acknowledge uploading QC train/val data to the existing private Kaggle dataset",
    )
    return parser.parse_args()


def validate_reference(value: str, argument: str) -> str:
    if not REFERENCE_PATTERN.fullmatch(value):
        raise ValueError(f"{argument} must use Kaggle owner/slug format: {value}")
    return value.lower()


def kaggle_command(*arguments: str) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["kaggle", *arguments],
            cwd=PROJECT_ROOT,
            check=True,
            text=True,
            encoding="utf-8",  # the CLI prints UTF-8; Windows' default code page cannot decode it
            errors="replace",
            capture_output=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Kaggle CLI is missing. Install it with `pipx install kaggle` and configure "
            "authentication using `kaggle auth login`."
        ) from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()
        raise RuntimeError(
            f"Kaggle command failed ({' '.join(exc.cmd)}): {detail or exc.returncode}"
        ) from exc


def copy_tree(source: Path, destination: Path) -> None:
    if not source.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {source}")
    shutil.copytree(source, destination)


def build_upload_dataset(
    stage: Path,
    dataset_root: Path,
    manifest: Path,
    classes: Path,
    round_number: int,
    kaggle_dataset: str,
    previous_metrics: Path | None,
    data_version: dict[str, Any],
) -> None:
    validate_training_rounds(dataset_root, round_number, manifest, classes)
    # Computed locally (Git/DVC are unavailable in the kernel) so the model can be
    # traced to the released round, not to the filtered manifest uploaded below.
    write_json(stage / "data_version.json", data_version)
    for current_round in range(round_number + 1):
        copy_tree(dataset_root / f"round_{current_round}", stage / f"round_{current_round}")
    copy_tree(dataset_root / "val", stage / "val")
    (stage / "metadata").mkdir(parents=True, exist_ok=True)
    (stage / "config").mkdir(parents=True, exist_ok=True)
    manifest_rows = read_csv(manifest)
    training_rows = [
        row for row in manifest_rows
        if row["active_split"] == "train"
        and row["label_status"] == "reviewed"
        and 0 <= int(row["selected_round"]) <= round_number
    ]
    validation_rows = [
        row for row in manifest_rows
        if row["base_split"] == "val" and row["active_split"] == "val"
    ]
    manifest_fields = list(manifest_rows[0])
    with (stage / "metadata" / "data_manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=manifest_fields)
        writer.writeheader()
        writer.writerows(training_rows + validation_rows)
    shutil.copy2(classes, stage / "config" / "classes.json")

    code_root = stage / "training_code"
    for relative_path in CODE_FILES:
        source = PROJECT_ROOT / relative_path
        destination = code_root / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    (code_root / "config").mkdir(parents=True, exist_ok=True)
    shutil.copy2(classes, code_root / "config" / "classes.json")
    if previous_metrics is not None:
        shutil.copy2(previous_metrics, stage / "previous_metrics.json")
    (stage / "dataset-metadata.json").write_text(
        json.dumps({"id": kaggle_dataset}, indent=2) + "\n",
        encoding="utf-8",
    )


def build_kernel_source(
    kernel_dir: Path,
    dataset_ref: str,
    kernel_ref: str,
    round_number: int,
    model: str,
    weights: str | None,
    epochs: int,
    imgsz: int,
    batch: int,
    seed: int,
    workers: int,
    top_k: int,
    machine_shape: str,
    enable_internet: bool,
) -> None:
    dataset_slug = dataset_ref.split("/", 1)[1]
    kernel_slug = kernel_ref.split("/", 1)[1]
    code = f'''#!/usr/bin/env python3
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from importlib.metadata import PackageNotFoundError, version

INPUT_ROOT = Path("/kaggle/input/{dataset_slug}")
CODE_ROOT = INPUT_ROOT / "training_code"
sys.path.insert(0, str(CODE_ROOT))

try:
    installed_ultralytics = version("ultralytics")
except PackageNotFoundError:
    installed_ultralytics = None
if installed_ultralytics != "{ULTRALYTICS_VERSION}":
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "ultralytics=={ULTRALYTICS_VERSION}"],
        check=True,
    )

import torch
import ultralytics

if ultralytics.__version__ != "{ULTRALYTICS_VERSION}":
    raise RuntimeError(
        f"Expected Ultralytics {ULTRALYTICS_VERSION}, found {{ultralytics.__version__}}"
    )
if not torch.cuda.is_available():
    raise RuntimeError("Enable a GPU accelerator for this Kaggle kernel.")

import json

from TV4_Training.scripts.run_round import prepare_stage, publish_stage, train

round_number = {round_number}
# Everything is written under /kaggle/working, which Kaggle keeps as kernel output.
# The `.building` directory (with training_run/ and last.pt) survives a crash.
output = Path("/kaggle/working/artifacts/models") / f"round_{{round_number}}"
stage = prepare_stage(output)
previous_metrics = INPUT_ROOT / "previous_metrics.json"
args = SimpleNamespace(
    data_version=json.loads((INPUT_ROOT / "data_version.json").read_text(encoding="utf-8")),
    dataset_root=INPUT_ROOT,
    round=round_number,
    classes=CODE_ROOT / "config" / "classes.json",
    model={model!r},
    weights={weights!r},
    previous_metrics=previous_metrics if previous_metrics.is_file() else None,
    epochs={epochs},
    imgsz={imgsz},
    batch={batch},
    seed={seed},
    workers={workers},
    top_k={top_k},
    device="0",
)
checkpoint, metrics = train(
    args,
    stage,
    INPUT_ROOT / "metadata" / "data_manifest.csv",
)
publish_stage(stage, output)
print(
    f"Round {{round_number}} complete: checkpoint={{checkpoint.name}}, "
    f"val mAP50-95={{metrics['map50_95']:.4f}}, "
    f"top-{{args.top_k}} detections={{metrics['top_k_detection_count']}}"
)
'''
    kernel_dir.mkdir(parents=True, exist_ok=True)
    (kernel_dir / "train_round.py").write_text(code, encoding="utf-8")
    metadata: dict[str, Any] = {
        "id": kernel_ref,
        "title": kernel_slug.replace("-", " ").replace("_", " "),
        "code_file": "train_round.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_internet": "true" if enable_internet else "false",
        "machine_shape": machine_shape,
        "dataset_sources": [dataset_ref],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (kernel_dir / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )


def wait_for_status(
    command: list[str],
    timeout_seconds: int,
    poll_seconds: int,
    completed_words: tuple[str, ...],
    pending_words: tuple[str, ...],
    require_pending: bool = False,
) -> str:
    deadline = time.monotonic() + timeout_seconds
    seen_pending = False
    while True:
        result = kaggle_command(*command)
        status = (result.stdout or result.stderr).strip()
        normalized = status.upper()

        def has_state(words: tuple[str, ...]) -> bool:
            return any(
                re.search(rf"(?<![A-Z0-9_]){re.escape(word)}(?![A-Z0-9_])", normalized)
                for word in words
            )

        if has_state(("ERROR", "FAILED", "CANCELLED")):
            raise RuntimeError(f"Kaggle job failed: {status}")
        if has_state(pending_words):
            seen_pending = True
        if has_state(completed_words) and (not require_pending or seen_pending):
            return status
        if not has_state(completed_words) and not has_state(pending_words):
            raise RuntimeError(f"Unrecognized Kaggle job status: {status}")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for Kaggle status: {status}")
        time.sleep(poll_seconds)


def install_kernel_output(download_root: Path, output: Path) -> None:
    """Copy a downloaded kernel package through a local staging directory."""
    packages = [
        path.parent for path in download_root.rglob("metrics.json")
        if path.parent.name == output.name
    ]
    if len(packages) != 1:
        raise FileNotFoundError(
            f"Expected one published {output.name}/metrics.json in Kaggle output, "
            f"found {len(packages)}; downloaded files are in {download_root}"
        )
    source_package = packages[0]
    source_history = training_run_path(source_package)
    stage = prepare_stage(output)
    for item in source_package.iterdir():
        if item.is_dir():
            shutil.copytree(item, stage / item.name)
        else:
            shutil.copy2(item, stage / item.name)
    if source_history.is_dir():
        shutil.copytree(source_history, stage / TRAINING_RUN_DIR)
    publish_stage(stage, output)


def salvage_kernel_output(kernel_ref: str, output: Path) -> Path | None:
    """After a failed kernel, keep whatever it wrote (results.csv, last.pt) for diagnosis."""
    salvage = output.with_name(f"{output.name}.failed-kaggle-{time.strftime('%Y%m%d-%H%M%S')}")
    try:
        salvage.mkdir(parents=True)
        kaggle_command("kernels", "output", kernel_ref, "-p", str(salvage), "-o")
    except (RuntimeError, OSError) as exc:
        print(f"Could not download partial Kaggle output: {exc}")
        return None
    print(f"Kaggle job failed; partial output saved to {salvage}")
    return salvage


def resolve_previous_metrics(args: argparse.Namespace) -> Path | None:
    if args.previous_metrics is not None:
        if not args.previous_metrics.is_file():
            raise FileNotFoundError(f"Previous metrics not found: {args.previous_metrics}")
        return args.previous_metrics
    if args.round > 0:
        candidate = PROJECT_ROOT / "artifacts" / "models" / f"round_{args.round - 1}" / "metrics.json"
        if candidate.is_file():
            return candidate
    return None


def main() -> None:
    args = parse_args()
    if not args.confirm_upload:
        raise ValueError(
            "Pass --confirm-upload only after confirming the target Kaggle dataset is private "
            "and approved for the QC train/val data."
        )
    if args.round < 0 or min(
        args.epochs, args.imgsz, args.batch, args.workers, args.top_k,
        args.timeout_seconds, args.poll_seconds,
    ) < 1:
        raise ValueError("round must be nonnegative and all training/polling values must be positive")
    dataset_ref = validate_reference(args.kaggle_dataset, "--kaggle-dataset")
    kernel_ref = validate_reference(args.kaggle_kernel, "--kaggle-kernel")
    if args.weights and (Path(args.weights).is_absolute() or "/" in args.weights or "\\" in args.weights):
        raise ValueError("--weights must be a Kaggle-available pretrained weights identifier, not a local path")
    dataset_root = args.dataset_root.resolve()
    if not args.skip_dvc_pull and dataset_root != (PROJECT_ROOT / "dataset").resolve():
        raise ValueError("DVC pull requires the repository's dataset/ directory; use --skip-dvc-pull otherwise")
    if not args.skip_dvc_pull:
        pull_inputs(args.round)

    manifest = args.manifest or dataset_root / "metadata" / "data_manifest.csv"
    validate_training_rounds(dataset_root, args.round, manifest, args.classes)
    data_version = collect_data_version(PROJECT_ROOT, dataset_root, args.round, manifest)
    if not args.allow_unreleased_data:
        require_released_data(data_version)
    previous_metrics = resolve_previous_metrics(args)
    output = args.output or PROJECT_ROOT / "artifacts" / "models" / f"round_{args.round}"
    ensure_output_available(output)
    kernel_timeout = min(args.timeout_seconds, 43200)

    print(
        f"Uploading rounds 0-{args.round} and val to {dataset_ref}, "
        f"then running {kernel_ref} with model={args.model}, top_k={args.top_k}."
    )
    with tempfile.TemporaryDirectory(prefix="tv4_kaggle_round_") as temporary:
        temporary_root = Path(temporary)
        upload_root = temporary_root / "dataset"
        upload_root.mkdir()
        build_upload_dataset(
            upload_root,
            dataset_root,
            manifest,
            args.classes,
            args.round,
            dataset_ref,
            previous_metrics,
            data_version,
        )
        kernel_root =temporary_root / "kernel" / kernel_ref.split("/", 1)[1]
        build_kernel_source(
            kernel_root,
            dataset_ref,
            kernel_ref,
            args.round,
            args.model,
            args.weights,
            args.epochs,
            args.imgsz,
            args.batch,
            args.seed,
            args.workers,
            args.top_k,
            args.machine_shape,
            args.enable_internet,
        )
        kaggle_command(
            "datasets", "version", "-p", str(upload_root),
            "-m", f"TV4 training round {args.round}: {args.model}", "-r", "zip", "-t",
        )
        wait_for_status(
            ["datasets", "status", dataset_ref],
            args.timeout_seconds,
            args.poll_seconds,
            ("COMPLETE", "READY", "SUCCEEDED"),
            ("RUNNING", "PROCESSING", "PENDING", "QUEUED"),
        )
        kaggle_command(
            "kernels", "push", "-p", str(kernel_root), "--timeout", str(kernel_timeout)
        )
        try:
            status = wait_for_status(
                ["kernels", "status", kernel_ref],
                args.timeout_seconds,
                args.poll_seconds,
                ("COMPLETE", "SUCCEEDED"),
                ("RUNNING", "PENDING", "QUEUED", "STARTING"),
                require_pending=True,
            )
        except RuntimeError:
            salvage_kernel_output(kernel_ref, output)
            raise
        print(f"Kaggle training finished: {status}")
        download_root = temporary_root / "output"
        download_root.mkdir()
        kaggle_command(
            "kernels", "output", kernel_ref, "-p", str(download_root), "-o"
        )
        install_kernel_output(download_root, output)
    print(f"Downloaded Kaggle artifacts to {output}; training history: {training_run_path(output)}")


if __name__ == "__main__":
    main()
