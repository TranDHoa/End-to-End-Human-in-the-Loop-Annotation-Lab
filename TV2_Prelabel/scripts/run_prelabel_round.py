#!/usr/bin/env python3
"""Run one TV2 pre-label round end to end and publish a package TV3 can import.

Which images (the same rules scripts/04_update_al_round.py enforces later):
  round 0  : every image TV1 released as seed (manifest active_split=train_seed,
             label_status=unlabeled). Script 04 rejects a partial seed.
  round N>0: exactly TV5's selection artifacts/hardcases/round_N/selected_images.csv
             (column image_id), all still in the pool and covering whole group_id groups.

Steps (the existing TV2 scripts, unchanged):
  prelabel.py -> merge_predictions.py --write-labels -> auto_qc.py -> make_package.py
then self-checks (images identical to TV1's manifest md5, one valid YOLO file per image,
class order == config/classes.json == cvat_labels.json) and an atomic publish:
everything is built in artifacts/prelabel/round_N.building/ and renamed to round_N/
only when complete. An interrupted run resumes from the cached model predictions.

  python TV2_Prelabel/scripts/run_prelabel_round.py --round 0 --pull --device 0
  python TV2_Prelabel/scripts/run_prelabel_round.py --round 0 --limit 20   # quick trial, never published

Round 0 can also take its predictions from Kaggle: pipeline/kaggle_round.py --prelabel-round0
writes artifacts/predictions/round_0/predictions_main.json + predictions_aux.json (TV2's
pretrained models, same settings); if they are there, prelabel.py is skipped.

Rounds mined by the automated pipeline (pipeline/kernel_round.py on Kaggle) come with the
predictions already made: next to selected_images.csv are predictions_main.json (new YOLO26n),
predictions_aux.json (new RT-DETR-L) and predictions_old.json (the previous model). Then
prelabel.py is skipped, the two new models are merged into the draft, and model_changes.py
compares the old model with the new draft: model_changes.csv per image, and the changes are
added to qc_candidates.csv so they become CVAT issues. --run-models ignores those files.

DVC/Git publishing stays manual by default; --dvc-push runs `dvc add` + `dvc push` only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Callable

import yaml

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from common import file_md5, read_csv, read_json, taxonomy, validate_yolo  # noqa: E402

DEFAULT_CONFIG = ROOT / "TV2_Prelabel" / "configs" / "prelabel_config.yaml"
CVAT_LABELS = ROOT / "TV2_Prelabel" / "configs" / "cvat_labels.json"
CLASSES = ROOT / "config" / "classes.json"
BATCH_FIELDS = ["file_name", "image_path", "round", "split", "source",
                "timeofday", "weather", "scene", "group_id"]
PACKAGE_NAME = "prelabeled_dataset.zip"
# Files TV3 and later rounds rely on; the build is not published without them.
REQUIRED_OUTPUTS = ("batch_r{n}.csv", "predictions.json", "predictions_merged.json",
                    "data.yaml", PACKAGE_NAME, "qc_candidates.csv", "prelabel_run.json")
# Intermediate files removed before publishing. r{n}_prelabel_yolo.zip holds the
# primary-model-only draft, not the merged labels, and must not reach CVAT by mistake.
INTERMEDIATE_PATTERNS = ("predictions_r{n}_*.json", "r{n}_prelabel_yolo.zip",
                         "prelabel_report.md", "*.tmp")
# Written by the Kaggle round beside selected_images.csv (pipeline/kernel_round.py).
GIVEN_PREDICTIONS = {"main": "predictions_main.json", "aux": "predictions_aux.json", "old": "predictions_old.json"}
MODEL_CHANGES = "model_changes.csv"


class RoundError(RuntimeError):
    pass


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "dataset")
    parser.add_argument("--selection", type=Path,
                        help="TV5 selection for round N>0; default artifacts/hardcases/round_N/selected_images.csv")
    parser.add_argument("--output", type=Path, help="Default artifacts/prelabel/round_N")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", help="Override the config device, e.g. 0 for the first GPU")
    parser.add_argument("--limit", type=int,
                        help="Trial only: first N images, written to .work/prelabel_trial, never published")
    parser.add_argument("--pull", action="store_true", help="dvc pull the inputs for this round first")
    parser.add_argument("--replace", action="store_true",
                        help="Replace an existing published round (old copy is moved aside, not deleted)")
    parser.add_argument("--dvc-push", action="store_true",
                        help="After publishing: dvc add + dvc push -r team_storage (no Git actions)")
    parser.add_argument("--predictions", type=Path,
                        help="Folder with Kaggle predictions; default artifacts/predictions/round_0 for round 0, "
                             "the selection's folder for later rounds")
    parser.add_argument("--run-models", action="store_true",
                        help="Run prelabel.py even if the selection comes with Kaggle predictions")
    args = parser.parse_args(argv)
    if args.round < 0:
        parser.error("--round must be nonnegative")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.limit is not None and (args.dvc_push or args.replace):
        parser.error("--limit is a trial run and cannot be combined with --dvc-push or --replace")
    if args.output is None:
        args.output = (ROOT / ".work" / "prelabel_trial" / f"round_{args.round}" if args.limit
                       else ROOT / "artifacts" / "prelabel" / f"round_{args.round}")
    if args.selection is None:
        args.selection = ROOT / "artifacts" / "hardcases" / f"round_{args.round}" / "selected_images.csv"
    args.given = None
    if not args.run_models:
        # Round 0: the seed predicted on Kaggle by the pretrained models (no old model to compare).
        # Round N>0: what the Kaggle round left beside the selection.
        folder = args.predictions or (args.output.parent.parent / "predictions" / f"round_{args.round}"
                                      if args.round == 0 else args.selection.parent)
        keys = ("main", "aux") if args.round == 0 else tuple(GIVEN_PREDICTIONS)
        given = {key: folder / GIVEN_PREDICTIONS[key] for key in keys}
        present = [key for key, path in given.items() if path.is_file()]
        if present and len(present) != len(given):
            parser.error(f"{folder} has only {present} of {list(given)} predictions; "
                         "re-install the Kaggle output, or pass --run-models")
        if present:
            args.given = given
    return args


# ---------------------------------------------------------------- inputs
def run(command: list[str], log: Path | None = None) -> None:
    print("$", subprocess.list2cmdline(command), flush=True)
    if log is None:
        result = subprocess.run(command, cwd=ROOT)
    else:
        with log.open("a", encoding="utf-8") as stream:
            stream.write(f"\n$ {subprocess.list2cmdline(command)}\n")
            stream.flush()
            result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        where = f"; see {log}" if log else ""
        raise RoundError(f"Command failed ({result.returncode}): {command[0]} {command[1:3]}{where}")


def pull_inputs(round_number: int) -> None:
    if round_number == 0:
        run(["dvc", "pull", "-r", "base_storage", "dataset/metadata.dvc", "dataset/train_seed.dvc", "-j", "2"])
        return
    print("Round >0 pulls the full pool (~75k images); this can take a long time.", flush=True)
    run(["dvc", "pull", "-r", "team_storage", "dataset/metadata.dvc",
         f"artifacts/hardcases/round_{round_number}.dvc", "-j", "2"])
    run(["dvc", "pull", "-r", "base_storage", "dataset/pool.dvc", "-j", "2"])


def read_selection(path: Path) -> list[str]:
    if not path.is_file():
        raise RoundError(f"TV5 selection not found: {path}")
    rows = read_csv(path)
    column = "image_id" if rows and "image_id" in rows[0] else "file_name"
    names = [row.get(column, "").strip() for row in rows]
    if not names or any(not name for name in names):
        raise RoundError(f"{path}: needs a non-empty image_id column")
    if len(names) != len(set(names)):
        raise RoundError(f"{path}: duplicate image_id values")
    bad = [name for name in names if Path(name).name != name or not name.lower().endswith(".jpg")]
    if bad:
        raise RoundError(f"{path}: image_id must be a bare .jpg filename: {bad[:5]}")
    return sorted(names)


def select_round_rows(dataset_root: Path, round_number: int, selection: Path) -> list[dict[str, str]]:
    """Return manifest rows for this round, checked with the rules script 04 applies."""
    metadata = dataset_root / "metadata"
    split = read_json(metadata / "split.json")
    released = len(split.get("rounds", []))
    if released != round_number:
        raise RoundError(
            f"Metadata has {released} released round(s); round {round_number} needs exactly "
            f"{round_number}. Pull the latest metadata, or check the round number."
        )
    manifest = read_csv(metadata / "data_manifest.csv")
    by_id = {row["image_id"]: row for row in manifest}
    source_split = "train_seed" if round_number == 0 else "pool"
    available = {
        row["image_id"] for row in manifest
        if row["active_split"] == source_split and row["label_status"] == "unlabeled"
    }
    if round_number == 0:
        chosen = available
        if not chosen:
            raise RoundError("No unlabeled train_seed images in the manifest")
    else:
        chosen = set(read_selection(selection))
        unavailable = sorted(chosen - available)
        if unavailable:
            raise RoundError(
                f"Selected images not in the unlabeled pool (already labeled, val/test, or unknown): {unavailable[:10]}"
            )
        groups = {by_id[name]["group_id"] for name in chosen}
        required = {name for name in available if by_id[name]["group_id"] in groups}
        if required != chosen:
            raise RoundError(
                f"Selection splits leakage groups; also select: {sorted(required - chosen)[:10]}"
            )
    return [by_id[name] for name in sorted(chosen)]


def write_batch(rows: list[dict[str, str]], path: Path, round_number: int) -> None:
    source = "all_released_seed" if round_number == 0 else "tv5_selection"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=BATCH_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "file_name": row["image_id"], "image_path": row["image_path"],
                "round": round_number, "split": row["base_split"], "source": source,
                "timeofday": row.get("timeofday", ""), "weather": row.get("weather", ""),
                "scene": row.get("scene", ""), "group_id": row.get("group_id", ""),
            })


# ---------------------------------------------------------------- staging
def request_fingerprint(args: argparse.Namespace, rows: list[dict[str, str]], config: dict[str, Any]) -> dict[str, Any]:
    names = "\n".join(row["image_id"] for row in rows)
    request = {
        "round": args.round,
        "images": len(rows),
        "images_sha256": hashlib.sha256(names.encode()).hexdigest(),
        "config": config,
        "device": args.device or config.get("device"),
    }
    if getattr(args, "given", None):  # a new Kaggle run must not resume an old build
        request["given_predictions_sha256"] = {key: sha256(path) for key, path in args.given.items()}
    return json.loads(json.dumps(request))  # normalise (YAML int keys) so it compares equal on resume


def prepare_stage(output: Path, request: dict[str, Any]) -> Path:
    """Reuse an interrupted build of the same request (model predictions resume); otherwise start clean."""
    stage = output.with_name(output.name + ".building")
    marker = stage / "request.json"
    if stage.exists():
        if marker.is_file() and read_json(marker) == request:
            print(f"Resuming interrupted build in {stage}", flush=True)
            return stage
        failed = output.with_name(f"{output.name}.failed-{time.strftime('%Y%m%d-%H%M%S')}")
        stage.rename(failed)
        print(f"An earlier build for a different request was moved to {failed}", flush=True)
    stage.mkdir(parents=True)
    marker.write_text(json.dumps(request, indent=2) + "\n", encoding="utf-8")
    return stage


def publish(stage: Path, output: Path, replace: bool, round_number: int) -> Path | None:
    required = [name.format(n=round_number) for name in REQUIRED_OUTPUTS]
    missing = [name for name in required if not (stage / name).exists()]
    if missing:
        raise RoundError(f"Build incomplete, kept {stage}; missing {missing}")
    previous = None
    if output.exists():
        if not replace:
            raise RoundError(
                f"{output} is already published. Re-run with --replace to publish a new version "
                "(agree with TV1 first; TV3 will import it as a new CVAT task)."
            )
        previous = output.with_name(f"{output.name}.previous-{time.strftime('%Y%m%d-%H%M%S')}")
        output.rename(previous)
    try:
        stage.rename(output)
    except OSError:
        if previous is not None:
            previous.rename(output)
        raise
    return previous


# ---------------------------------------------------------------- steps
PrelabelStep = Callable[[list[str], Path], None]  # replaceable in tests (no model download)


def use_given_predictions(given: dict[str, Path], rows: list[dict[str, str]], stage: Path) -> None:
    """Kaggle already ran the models: check they cover exactly this round, then write
    predictions.json in prelabel.py's format ({"models": {name: images}}) for merging."""
    names = {row["image_id"] for row in rows}
    loaded = {}
    for key, path in given.items():
        data = read_json(path)
        images = data.get("images")
        if not isinstance(images, dict) or set(images) != names:
            have = set(images or {})
            raise RoundError(f"{path.name}: predictions do not match the round's images "
                             f"(missing {sorted(names - have)[:5]}, extra {sorted(have - names)[:5]})")
        bad = [name for name, entry in images.items()
               if not ({"w", "h", "boxes", "aux"} <= set(entry)) or entry["w"] <= 0 or entry["h"] <= 0]
        if bad:
            raise RoundError(f"{path.name}: entries without w/h/boxes/aux: {bad[:5]}")
        loaded[key] = data
    models = {f"new_{key}:{Path(str(loaded[key].get('model', key))).name}": loaded[key]["images"]
              for key in ("main", "aux")}
    (stage / "predictions.json").write_text(
        json.dumps({"source": "kaggle", "models": models}, ensure_ascii=False), encoding="utf-8")
    if "old" in loaded:
        (stage / GIVEN_PREDICTIONS["old"]).write_text(json.dumps(loaded["old"], ensure_ascii=False),
                                                      encoding="utf-8")


def round_images_dir(dataset_root: Path, rows: list[dict[str, str]], n: int) -> Path:
    """The folder of the round's images. A resized seed (scripts/05_resize_seed.py) also
    holds pool images: then all of them are linked into one folder outside the artifact."""
    default = dataset_root / ("train_seed" if n == 0 else "pool") / "images"
    sources = {row["image_id"]: dataset_root / row["image_path"] for row in rows}
    missing = [name for name, path in sources.items() if not path.is_file()]
    if missing:
        raise RoundError(f"{len(missing)} images missing (use --pull): {missing[:5]}")
    if all(path.parent == default for path in sources.values()):
        return default
    gathered = dataset_root.parent / ".work" / f"prelabel_images_r{n}"
    if gathered.exists():
        shutil.rmtree(gathered)
    gathered.mkdir(parents=True)
    for name, path in sources.items():
        try:
            os.link(path, gathered / name)
        except OSError:
            shutil.copy2(path, gathered / name)
    return gathered


def build_round(
    args: argparse.Namespace,
    rows: list[dict[str, str]],
    config: dict[str, Any],
    stage: Path,
    prelabel_step: PrelabelStep = run,
) -> dict[str, Any]:
    n = args.round
    images_dir = round_images_dir(args.dataset_root, rows, n)
    batch = stage / f"batch_r{n}.csv"
    write_batch(rows, batch, n)
    log = stage / "steps.log"
    python = sys.executable
    started = time.time()

    given = getattr(args, "given", None)
    if given:
        use_given_predictions(given, rows, stage)
    else:
        prelabel_command = [
            python, str(SCRIPTS / "prelabel.py"), "--config", str(args.config),
            "--manifest", str(batch), "--images-dir", str(images_dir), "--out", str(stage),
            "--round", str(n), "--limit", "0",
        ]
        if args.device:
            prelabel_command += ["--device", str(args.device)]
        prelabel_step(prelabel_command, log)

    draft_options = [
        "--conf-draft", str(config.get("conf_draft", 0.2)),
        "--rider-policy", str(config.get("rider_policy", "keep")),
        "--dedupe-iou", str(config.get("dedupe_iou", 0.6)),
        "--hood-y", str(config.get("hood_y", 1.0)),
    ]
    if config.get("conf_cls"):
        draft_options += ["--conf-cls", str(config["conf_cls"])]
    merge_command = [
        python, str(SCRIPTS / "merge_predictions.py"), "--inputs", str(stage / "predictions.json"),
        "--out", str(stage), "--write-labels", "--round", str(n), *draft_options,
    ]
    run(merge_command, log)
    run([python, str(SCRIPTS / "auto_qc.py"), "--labels-dir", str(stage / "labels"),
         "--images-dir", str(images_dir), "--batch-csv", str(batch),
         "--merged", str(stage / "predictions_merged.json"),
         "--out", str(stage / "qc_candidates.csv")], log)
    compare_old = bool(given) and "old" in given  # round 0 has no older model
    if compare_old:
        run([python, str(SCRIPTS / "model_changes.py"), "--old", str(stage / GIVEN_PREDICTIONS["old"]),
             "--merged", str(stage / "predictions_merged.json"), "--labels-dir", str(stage / "labels"),
             "--qc", str(stage / "qc_candidates.csv"), "--out", str(stage / MODEL_CHANGES), *draft_options], log)
    run([python, str(SCRIPTS / "make_package.py"), "--images-dir", str(images_dir),
         "--labels-dir", str(stage / "labels"), "--batch-csv", str(batch),
         "--out", str(stage / PACKAGE_NAME)], log)

    for pattern in INTERMEDIATE_PATTERNS:
        for path in stage.glob(pattern.format(n=n)):
            path.unlink()
    summary = verify_package(stage, rows, n)
    if compare_old:
        changes = read_csv(stage / MODEL_CHANGES)
        if {row["image_id"] for row in changes} != {row["image_id"] for row in rows}:
            raise RoundError(f"{MODEL_CHANGES} does not cover exactly the round's images")
        changed = sum(int(row["changed"]) for row in changes)
        summary["model_changes"] = {"images_changed": changed, "images_unchanged": len(changes) - changed}
    summary.update(
        round=n,
        trial=args.limit is not None,
        source=("all_released_seed" if n == 0 else
                f"kaggle_round_predictions:{args.selection.parent.name}" if given else
                f"tv5_selection:{args.selection.name}"),
        predictions="kaggle" if given else "local_models",
        config=config,
        device=args.device or config.get("device"),
        seconds=round(time.time() - started, 1),
        package_sha256=sha256(stage / PACKAGE_NAME),
    )
    (stage / "prelabel_run.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                             encoding="utf-8")
    return summary


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_package(stage: Path, rows: list[dict[str, str]], round_number: int) -> dict[str, Any]:
    """Check what TV3's importer and TV1's script 04 will rely on."""
    names, _, _ = taxonomy(CLASSES)
    cvat_names = [item["name"] for item in json.loads(CVAT_LABELS.read_text(encoding="utf-8"))]
    if cvat_names != names:
        raise RoundError(f"cvat_labels.json order {cvat_names} != config/classes.json {names}")
    expected = {row["image_id"]: row for row in rows}
    labels_dir = stage / "labels"
    label_stems = {path.stem for path in labels_dir.glob("*.txt")}
    if label_stems != {Path(name).stem for name in expected}:
        raise RoundError("labels/ does not contain exactly one .txt per selected image")
    counts = [0] * len(names)
    empty = 0
    for path in labels_dir.glob("*.txt"):
        per_class = validate_yolo(path, len(names))
        counts = [a + b for a, b in zip(counts, per_class)]
        empty += sum(per_class) == 0

    with zipfile.ZipFile(stage / PACKAGE_NAME) as archive:
        members = set(archive.namelist())
        data = yaml.safe_load(archive.read("data.yaml"))
        zip_names = [str(data["names"][key]) for key in sorted(data["names"], key=int)]
        if zip_names != names:
            raise RoundError(f"Package class order {zip_names} != config/classes.json {names}")
        listed = [line.strip() for line in archive.read("train.txt").decode("utf-8").splitlines() if line.strip()]
        if sorted(Path(item).name for item in listed) != sorted(expected):
            raise RoundError("Package train.txt does not match the round's images")
        for name, row in expected.items():
            image = f"images/train/{name}"
            label = f"labels/train/{Path(name).stem}.txt"
            if image not in members or label not in members:
                raise RoundError(f"Package is missing {image} or its label")
            if hashlib.md5(archive.read(image), usedforsecurity=False).hexdigest() != row["md5"]:
                raise RoundError(f"{name}: image differs from TV1's manifest md5")
            if archive.read(label) != (labels_dir / f"{Path(name).stem}.txt").read_bytes():
                raise RoundError(f"{label} differs from labels/")
    return {
        "images": len(expected),
        "draft_boxes_per_class": dict(zip(names, counts)),
        "draft_empty_images": empty,
        "qc_candidates": len(read_csv(stage / "qc_candidates.csv")),
    }


# ---------------------------------------------------------------- main
def git_commands(output: Path, round_number: int) -> str:
    rel = output.resolve().relative_to(ROOT).as_posix()
    return (
        f"git add {rel}.dvc {Path(rel).parent.as_posix()}/.gitignore\n"
        "python scripts/preflight_dvc.py --staged\n"
        "git diff --cached --stat\n"
        f'git commit -m "prelabel: complete round {round_number}"\n'
        "# Confirm Google Drive has finished syncing, then push the TV2 branch and open a PR.\n"
    )


def main(argv: list[str] | None = None, prelabel_step: PrelabelStep = run) -> int:
    args = parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    if args.pull:
        pull_inputs(args.round)
    rows = select_round_rows(args.dataset_root, args.round, args.selection)
    if args.limit:
        rows = rows[: args.limit]
    if args.output.exists() and not args.replace:
        raise RoundError(f"{args.output} already exists; use --replace to publish a new version")
    print(f"Round {args.round}: {len(rows)} images{' (TRIAL)' if args.limit else ''}", flush=True)
    stage = prepare_stage(args.output, request_fingerprint(args, rows, config))
    summary = build_round(args, rows, config, stage, prelabel_step)
    previous = publish(stage, args.output, args.replace, args.round)
    print(f"Published {args.output}: {summary['images']} images, boxes {summary['draft_boxes_per_class']}, "
          f"{summary['draft_empty_images']} empty, {summary['qc_candidates']} QC candidates", flush=True)
    if previous:
        print(f"Previous version kept locally at {previous}", flush=True)
    if args.limit:
        print("Trial build: not for handoff.", flush=True)
        return 0
    try:
        rel = args.output.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        print("Output is outside the repository; publish it through DVC manually.", flush=True)
        return 0
    if args.dvc_push:
        run(["dvc", "add", rel])
        run(["dvc", "push", "-r", "team_storage", f"{rel}.dvc", "-j", "2"])
        print("DVC push done. Next (manual):\n" + git_commands(args.output, args.round), flush=True)
    else:
        print("Next (manual):\n"
              f"dvc add {rel}\ndvc push -r team_storage {rel}.dvc -j 2\n"
              + git_commands(args.output, args.round), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RoundError as exc:
        raise SystemExit(f"ERROR: {exc}")
