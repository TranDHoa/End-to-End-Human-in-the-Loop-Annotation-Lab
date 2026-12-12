#!/usr/bin/env python3
"""Run one active-learning round on Kaggle from this machine (TV4 trains on Kaggle only).

  python -m pipeline.kaggle_round --round N --kaggle-dataset owner/slug --kaggle-kernel owner/slug \
      --confirm-upload [--dry-run]

Uploads (one private dataset version): released rounds 0..N, val, the filtered manifest,
the next round's pool shard (candidates.csv + images), the previous round's two checkpoints
and their metrics, and the code. The kernel runs pipeline/kernel_round.py: train YOLO26n and
RT-DETR-L, both predict the shard, pick round N+1, and the old model predicts the picks.

Installed here, each through a staging directory (nothing is overwritten):
  artifacts/models/round_N/, artifacts/models/round_N_aux/, artifacts/hardcases/round_N+1/

Round 0 has nothing trained yet: --round 0 --prelabel-round0 uploads the seed images and
TV2's pretrained models predict them on Kaggle -> artifacts/predictions/round_0/, which
TV2's run_prelabel_round.py then uses instead of running the models on this machine.

The loop's last round (--final) trains both models and picks nothing. After the stop,
--final-test --round B uploads the test split and round B's YOLO26n -> artifacts/final_test/.

The pool shards are fixed once (artifacts/pool_shards/pool_shards.csv, commit it): later
manifests have fewer pool images, and re-sharding would move images between shards.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import yaml  # noqa: E402

from pipeline import hard_cases, pool_shards  # noqa: E402

CONFIG = PROJECT_ROOT / "pipeline" / "config.yaml"
SHARDS = PROJECT_ROOT / "artifacts" / "pool_shards" / "pool_shards.csv"
PIPELINE_CODE = (
    Path("pipeline") / "__init__.py",
    Path("pipeline") / "hard_cases.py",
    Path("pipeline") / "kernel_round.py",
    Path("TV2_Prelabel") / "scripts" / "prelabel.py",
    Path("TV4_Training") / "__init__.py",
    Path("TV4_Training") / "scripts" / "__init__.py",
)
PRETRAINED = {"yolo26n": "yolo26n.pt", "rtdetr_l": "rtdetr-l.pt"}
BATCH = {"yolo26n": 16, "rtdetr_l": 8}  # RT-DETR-L at 640 does not fit 16 on a T4


def load_config(path: Path = CONFIG) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- what to upload
def ensure_shards(manifest: Path, cfg: dict[str, Any], path: Path = SHARDS) -> list[dict[str, str]]:
    """Shards are created once, from the manifest as it is then, and reused every round."""
    if not path.is_file():
        rows = pool_shards.build_shards(pool_shards.unlabeled_pool(pool_shards.read_rows(manifest)),
                                        cfg["pool"]["shard_size"], cfg["pool"]["seed"])
        meta = {"seed": cfg["pool"]["seed"], "shard_size": cfg["pool"]["shard_size"],
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"), **pool_shards.summary(rows)}
        pool_shards.write_shards(path, rows, meta)
        print(f"Created {path} ({meta.get('shards')} shards); commit it so every round uses the same shards.")
    return pool_shards.read_rows(path)


def next_shard(round_number: int, shard_rows: list[dict[str, str]]) -> int:
    count = len({r["shard"] for r in shard_rows})
    return pool_shards.shard_for_round(round_number + 1, count)  # round N picks images for round N+1


def kernel_config(round_number: int, cfg: dict[str, Any], has_previous: bool) -> dict[str, Any]:
    t = cfg["training"]
    main, aux = t["main_model"], t["aux_model"]
    if has_previous:  # start from an earlier checkpoint (training.init_from); its YOLO26n is the "old model"
        weights = {"main": "weights/main.pt", "aux": "weights/aux.pt", "old": "weights/main.pt"}
    else:
        weights = {"main": PRETRAINED[main], "aux": PRETRAINED[aux], "old": PRETRAINED[main]}
    return {
        "round": round_number, "main_model": main, "aux_model": aux,
        "epochs": t["epochs_next"] if has_previous else t["epochs_first"], "imgsz": t["imgsz"],
        "batch": {**BATCH, **t.get("batch", {})}, "seed": t.get("seed", 42), "workers": t.get("workers", 2),
        "top_k": t.get("top_k", 100), "device": "0", "weights": weights,
        "old_model": {"coco": not has_previous},  # pretrained YOLO26n speaks COCO ids
        "selection": {**hard_cases.DEFAULTS, **cfg["selection"]},
    }


def previous_models(round_number: int, models_root: Path) -> tuple[Path, Path] | None:
    """Round N-1's two packages: their metrics are what TV4 reports round N's change against."""
    if round_number == 0:
        return None
    main, aux = models_root / f"round_{round_number - 1}", models_root / f"round_{round_number - 1}_aux"
    missing = [str(p / name) for p in (main, aux) for name in ("best.pt", "metrics.json") if not (p / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Round {round_number} continues from round {round_number - 1}; missing {missing}")
    return main, aux


INIT_FROM = ("best", "previous")


def start_round(round_number: int, models_root: Path, suffix: str, init_from: str) -> int:
    """Which earlier round's checkpoint round N starts from: the one with the best val
    mAP50-95 so far ("best", later round on a tie), or round N-1 ("previous"). Round N
    still trains on every released round 0..N; only the starting weights change."""
    if init_from not in INIT_FROM:
        raise ValueError(f"training.init_from must be one of {INIT_FROM}, got {init_from!r}")
    if init_from == "previous":
        return round_number - 1
    from pipeline.stopping import best_round  # noqa: PLC0415

    maps = {}
    for r in range(round_number):
        package = models_root / f"round_{r}{suffix}"
        if not (package / "metrics.json").is_file() or not (package / "best.pt").is_file():
            raise FileNotFoundError(f"{package} is missing best.pt or metrics.json (init_from: best reads every round)")
        maps[r] = float(json.loads((package / "metrics.json").read_text(encoding="utf-8"))["map50_95"])
    return best_round(maps)


def start_weights(round_number: int, models_root: Path, cfg: dict[str, Any]) -> dict[str, int]:
    init_from = cfg["training"].get("init_from", "best")
    return {"main": start_round(round_number, models_root, "", init_from),
            "aux": start_round(round_number, models_root, "_aux", init_from)}


def add_start_weights(stage: Path, round_number: int, models_root: Path, cfg: dict[str, Any]) -> dict[str, int]:
    start = start_weights(round_number, models_root, cfg)
    (stage / "weights").mkdir()
    shutil.copy2(models_root / f"round_{start['main']}" / "best.pt", stage / "weights" / "main.pt")
    shutil.copy2(models_root / f"round_{start['aux']}_aux" / "best.pt", stage / "weights" / "aux.pt")
    return start


def add_shard(stage: Path, dataset_root: Path, manifest: Path, candidates: list[dict[str, str]]) -> None:
    paths = {r["image_id"]: r["image_path"] for r in hard_cases.read_csv(manifest)}
    images = stage / "pool_shard" / "images"
    images.mkdir(parents=True)
    missing = [c["image_id"] for c in candidates if not (dataset_root / paths.get(c["image_id"], "?")).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} shard images are not on this machine (e.g. {missing[:3]}); "
            f"run `dvc pull dataset/pool.dvc` first")
    for c in candidates:
        shutil.copy2(dataset_root / paths[c["image_id"]], images / c["image_id"])
    hard_cases.write_csv(stage / "pool_shard" / "candidates.csv", candidates, pool_shards.FIELDS)


def add_code(stage: Path) -> None:
    code = stage / "training_code"
    for relative in PIPELINE_CODE:
        source = PROJECT_ROOT / relative
        target = code / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_file():
            shutil.copy2(source, target)
        else:
            target.write_text("", encoding="utf-8")  # package marker that only exists implicitly here


def reusable_packages(round_number: int, models_root: Path) -> dict[str, Path]:
    """Packages a failed Kaggle run of this round did finish (TV4 publishes a package only when
    it is complete), found in the salvaged outputs round_N.failed-kaggle-*/ (newest first)."""
    found: dict[str, Path] = {}
    salvaged = sorted(models_root.glob(f"round_{round_number}.failed-kaggle-*"), reverse=True)
    for key, name in (("main", f"round_{round_number}"), ("aux", f"round_{round_number}_aux")):
        for folder in salvaged:
            hits = [p.parent for p in folder.rglob("metrics.json")
                    if p.parent.name == name and (p.parent / "best.pt").is_file()]
            if hits:
                found[key] = hits[0]
                break
    return found


def add_reusable_packages(stage: Path, round_number: int, models_root: Path) -> list[str]:
    """Upload them as trained/<main|aux>: the kernel then skips training that model."""
    from TV4_Training.scripts.run_round import TRAINING_RUN_DIR

    packages = reusable_packages(round_number, models_root)
    for key, package in packages.items():
        shutil.copytree(package, stage / "trained" / key, ignore=shutil.ignore_patterns(TRAINING_RUN_DIR))
    return sorted(packages)


def draft_imgsz(tv2_config: Path | None = None) -> int:
    """TV2's inference size (round 0 drafts): later rounds draw their drafts at the same size,
    so small signs and lights are found as well as in round 0."""
    path = tv2_config or PROJECT_ROOT / "TV2_Prelabel" / "configs" / "prelabel_config.yaml"
    return int(yaml.safe_load(path.read_text(encoding="utf-8"))["imgsz"])


def build_upload(stage: Path, round_number: int, dataset_ref: str, dataset_root: Path, manifest: Path,
                 classes: Path, data_version: dict[str, Any], cfg: dict[str, Any],
                 models_root: Path, shards_path: Path = SHARDS, mine: bool = True) -> dict[str, Any]:
    """mine=False: the loop's last round; train only, no shard is uploaded."""
    from TV4_Training.scripts.run_kaggle_round import build_upload_dataset

    previous = previous_models(round_number, models_root)
    build_upload_dataset(stage, dataset_root, manifest, classes, round_number, dataset_ref,
                         previous[0] / "metrics.json" if previous else None, data_version)
    shard = None
    if mine:
        shard_rows = ensure_shards(manifest, cfg, shards_path)
        shard = next_shard(round_number, shard_rows)
        candidates = hard_cases.shard_candidates(shards_path, shard, manifest)
        if not candidates:
            raise ValueError(f"Shard {shard} has no unlabeled pool images left")
        add_shard(stage, dataset_root, manifest, candidates)
    start = None
    if previous:
        start = add_start_weights(stage, round_number, models_root, cfg)
        shutil.copy2(previous[1] / "metrics.json", stage / "previous_metrics_aux.json")
    reused = add_reusable_packages(stage, round_number, models_root)
    add_code(stage)
    kcfg = kernel_config(round_number, cfg, previous is not None)
    kcfg.update(shard=shard, mine=mine, start_from_round=start, reused=reused)
    kcfg["draft_imgsz"] = draft_imgsz()
    (stage / "kernel_config.json").write_text(json.dumps(kcfg, indent=2) + "\n", encoding="utf-8")
    return kcfg


def build_mine_upload(stage: Path, round_number: int, dataset_ref: str, dataset_root: Path, manifest: Path,
                      cfg: dict[str, Any], models_root: Path, shards_path: Path = SHARDS) -> dict[str, Any]:
    """Round N is already trained (it was the last round, then the loop was continued): upload
    its two packages and the next shard, and only pick round N+1 on Kaggle."""
    packages = {"main": models_root / f"round_{round_number}", "aux": models_root / f"round_{round_number}_aux"}
    for key, package in packages.items():
        if not all((package / f).is_file() for f in ("best.pt", "metrics.json")):
            raise FileNotFoundError(f"{package} needs best.pt and metrics.json to pick round {round_number + 1}")
        target = stage / "trained" / key
        target.mkdir(parents=True)
        for f in ("best.pt", "metrics.json"):
            shutil.copy2(package / f, target / f)
    shard = next_shard(round_number, ensure_shards(manifest, cfg, shards_path))
    candidates = hard_cases.shard_candidates(shards_path, shard, manifest)
    if not candidates:
        raise ValueError(f"Shard {shard} has no unlabeled pool images left")
    add_shard(stage, dataset_root, manifest, candidates)
    start = add_start_weights(stage, round_number, models_root, cfg) if round_number else None
    add_code(stage)
    kcfg = kernel_config(round_number, cfg, round_number > 0)
    kcfg.update(shard=shard, mine=True, reused=["aux", "main"], start_from_round=start, draft_imgsz=draft_imgsz())
    (stage / "kernel_config.json").write_text(json.dumps(kcfg, indent=2) + "\n", encoding="utf-8")
    (stage / "dataset-metadata.json").write_text(json.dumps({"id": dataset_ref}, indent=2) + "\n",
                                                 encoding="utf-8")
    return kcfg


KERNEL_STUB = '''#!/usr/bin/env python3
"""Generated by pipeline/kaggle_round.py for round {round}; what it does is set by kernel_config.json."""
import subprocess, sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

matches = [p.parent for p in Path("/kaggle/input").rglob("kernel_config.json")]
if len(matches) != 1:
    raise RuntimeError(f"expected one attached dataset with kernel_config.json, found {{matches}}")
INPUT = matches[0]
import shutil
shutil.copy2(INPUT / "kernel_config.json", "/kaggle/working/kernel_config_used.json")  # proves which upload ran
sys.path.insert(0, str(INPUT / "training_code"))
try:
    installed = version("ultralytics")
except PackageNotFoundError:
    installed = None
if installed != "{ultralytics}":
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics=={ultralytics}"], check=True)
import torch
if not torch.cuda.is_available():
    raise RuntimeError("Enable a GPU accelerator for this Kaggle kernel.")
from pipeline import kernel_round
sys.exit(kernel_round.main(["--input", str(INPUT), "--output", "/kaggle/working"]))
'''


def build_kernel(kernel_dir: Path, dataset_ref: str, kernel_ref: str, round_number: int,
                 machine_shape: str) -> None:
    from TV4_Training.scripts.run_round import ULTRALYTICS_VERSION

    kernel_dir.mkdir(parents=True, exist_ok=True)
    (kernel_dir / "kernel_round_stub.py").write_text(
        KERNEL_STUB.format(round=round_number, next_round=round_number + 1, ultralytics=ULTRALYTICS_VERSION),
        encoding="utf-8")
    metadata = {
        "id": kernel_ref, "title": kernel_ref.split("/", 1)[1].replace("-", " ").replace("_", " "),
        "code_file": "kernel_round_stub.py", "language": "python", "kernel_type": "script",
        "is_private": "true", "enable_gpu": "true",
        "enable_internet": "true",  # pip install ultralytics, pretrained weights in round 0
        "machine_shape": machine_shape, "dataset_sources": [dataset_ref],
        "competition_sources": [], "kernel_sources": [], "model_sources": [],
    }
    (kernel_dir / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- what comes back
def install_hardcases(download_root: Path, target: Path) -> None:
    found = [p.parent for p in download_root.rglob("selected_images.csv") if p.parent.name == target.name]
    if len(found) != 1:
        raise FileNotFoundError(f"Expected one {target.name}/selected_images.csv in {download_root}, found {len(found)}")
    if target.exists():
        raise FileExistsError(f"{target} already exists; move it before installing a new run")
    stage = target.with_name(target.name + ".building")
    if stage.exists():
        shutil.rmtree(stage)
    shutil.copytree(found[0], stage)
    receipt = next(download_root.rglob("kernel_round.json"), None)
    if receipt is not None:
        shutil.copy2(receipt, stage / "kernel_round.json")
    stage.rename(target)


def install_predictions(download_root: Path, target: Path) -> None:
    """Round 0: artifacts/predictions/round_0/ from the kernel output, through staging."""
    found = [p.parent for p in download_root.rglob("predictions_main.json")
             if p.parent.name == target.name and (p.parent / "predictions_aux.json").is_file()]
    if len(found) != 1:
        raise FileNotFoundError(f"Expected one {target.name}/predictions_main.json + predictions_aux.json "
                                f"in {download_root}, found {len(found)}")
    if target.exists():
        raise FileExistsError(f"{target} already exists; move it before installing a new run")
    stage = target.with_name(target.name + ".building")
    if stage.exists():
        shutil.rmtree(stage)
    shutil.copytree(found[0], stage)
    stage.rename(target)


# ---------------------------------------------------------------- round 0: pre-label on Kaggle
TV2_CONFIG = PROJECT_ROOT / "TV2_Prelabel" / "configs" / "prelabel_config.yaml"


def seed_images(manifest: Path) -> list[dict[str, str]]:
    rows = [r for r in hard_cases.read_csv(manifest)
            if r["active_split"] == "train_seed" and r["label_status"] == "unlabeled"]
    if not rows:
        raise ValueError("No unlabeled train_seed images in the manifest")
    return rows


def build_prelabel_upload(stage: Path, dataset_ref: str, dataset_root: Path, manifest: Path,
                          tv2_config: Path = TV2_CONFIG) -> dict[str, Any]:
    """The seed images + TV2's model settings (models, imgsz, conf_raw), so Kaggle predicts
    exactly what a local prelabel.py run would."""
    rows = seed_images(manifest)
    images = stage / "images"
    images.mkdir(parents=True)
    missing = [r["image_id"] for r in rows if not (dataset_root / r["image_path"]).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} seed images missing (e.g. {missing[:3]}); "
                                "run `dvc pull dataset/train_seed.dvc` first")
    for r in rows:
        shutil.copy2(dataset_root / r["image_path"], images / r["image_id"])
    tv2 = yaml.safe_load(tv2_config.read_text(encoding="utf-8"))
    models = tv2["models"]
    if len(models) != 2:
        raise ValueError(f"{tv2_config}: expected 2 models (main, aux), got {models}")
    kcfg = {"mode": "prelabel", "round": 0, "images": len(rows), "models": models,
            "imgsz": tv2["imgsz"], "conf_raw": tv2["conf_raw"], "device": "0"}
    add_code(stage)
    (stage / "kernel_config.json").write_text(json.dumps(kcfg, indent=2) + "\n", encoding="utf-8")
    (stage / "dataset-metadata.json").write_text(json.dumps({"id": dataset_ref}, indent=2) + "\n",
                                                 encoding="utf-8")
    return kcfg


def install_outputs(download_root: Path, round_number: int, project: Path = PROJECT_ROOT,
                    mine: bool = True) -> dict[str, Path]:
    from TV4_Training.scripts.run_kaggle_round import install_kernel_output

    """Everything is checked in the download before anything is installed; a target that an
    earlier, interrupted install already completed is kept (so --install-from can finish it)."""
    models = project / "artifacts" / "models"
    installed = {"main": models / f"round_{round_number}", "aux": models / f"round_{round_number}_aux"}
    if mine:
        installed["hardcases"] = project / "artifacts" / "hardcases" / f"round_{round_number + 1}"
    marker = {"main": "metrics.json", "aux": "metrics.json", "hardcases": "selected_images.csv"}
    missing = [f"{t.name}/{marker[k]}" for k, t in installed.items()
               if not any(p.parent.name == t.name for p in download_root.rglob(marker[k]))]
    if missing:
        raise FileNotFoundError(f"The Kaggle output in {download_root} lacks {missing}; nothing was installed")
    for key, target in installed.items():
        if (target / marker[key]).is_file():
            print(f"{target} is already installed; kept", flush=True)
        elif key == "hardcases":
            install_hardcases(download_root, target)
        else:
            install_kernel_output(download_root, target)
    return installed


# ---------------------------------------------------------------- after the stop: the test set, once
FINAL_TEST_CODE = (Path("scripts") / "__init__.py", Path("scripts") / "common.py", Path("scripts") / "al_helpers.py")


def build_final_test_upload(stage: Path, dataset_ref: str, dataset_root: Path, classes: Path,
                            model_dir: Path, round_number: int, cfg: dict[str, Any]) -> dict[str, Any]:
    """test/images + test/labels, the chosen round's YOLO26n and TV4's metric code. Nothing
    from this run goes back into selection or training: the loop has already stopped."""
    from scripts.al_helpers import class_names

    test = dataset_root / "test"
    images = sorted((test / "images").glob("*.jpg"))
    labels = {p.stem for p in (test / "labels").glob("*.txt")}
    if not images:
        raise FileNotFoundError(f"No test images in {test / 'images'}; run `dvc pull dataset/test.dvc` first")
    missing = [p.name for p in images if p.stem not in labels]
    if missing:
        raise FileNotFoundError(f"{len(missing)} test images have no label file, e.g. {missing[:3]}")
    if not (model_dir / "best.pt").is_file():
        raise FileNotFoundError(f"{model_dir / 'best.pt'} is missing")
    shutil.copytree(test / "images", stage / "test" / "images")
    shutil.copytree(test / "labels", stage / "test" / "labels")
    (stage / "weights").mkdir()
    shutil.copy2(model_dir / "best.pt", stage / "weights" / "main.pt")
    add_code(stage)
    for relative in FINAL_TEST_CODE:
        target = stage / "training_code" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PROJECT_ROOT / relative, target)
    val = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8")) \
        if (model_dir / "metrics.json").is_file() else {}
    t = cfg["training"]
    kcfg = {"mode": "final_test", "round": round_number, "main_model": t["main_model"],
            "images": len(images), "names": class_names(classes), "imgsz": t["imgsz"],
            "batch": {**BATCH, **t.get("batch", {})}[t["main_model"]], "device": "0",
            "val_map50_95": val.get("map50_95")}
    (stage / "kernel_config.json").write_text(json.dumps(kcfg, indent=2) + "\n", encoding="utf-8")
    (stage / "dataset-metadata.json").write_text(json.dumps({"id": dataset_ref}, indent=2) + "\n",
                                                 encoding="utf-8")
    return kcfg


def final_test_dir(project: Path, run: int) -> Path:
    """artifacts/final_test/run_K: every use of the test split is kept and counted."""
    return project / "artifacts" / "final_test" / f"run_{run}"


def install_final_test(download_root: Path, target: Path) -> None:
    found = [p.parent for p in download_root.rglob("metrics.json") if p.parent.name == "final_test"]
    if len(found) != 1:
        raise FileNotFoundError(f"Expected one final_test/metrics.json in {download_root}, found {len(found)}")
    if target.exists():
        raise FileExistsError(f"{target} already exists; move it before installing a new run")
    stage = target.with_name(target.name + ".building")
    if stage.exists():
        shutil.rmtree(stage)
    shutil.copytree(found[0], stage)
    stage.rename(target)


def install_mined(download_root: Path, round_number: int, project: Path = PROJECT_ROOT) -> Path:
    target = project / "artifacts" / "hardcases" / f"round_{round_number + 1}"
    install_hardcases(download_root, target)
    return target


# ---------------------------------------------------------------- main
def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--round", type=int, required=True, help="Released round to train on (picks round+1)")
    parser.add_argument("--prelabel-round0", action="store_true",
                        help="Round 0 only: TV2's pretrained models predict the seed images on Kaggle")
    parser.add_argument("--final", action="store_true",
                        help="The loop's last round: train both models, pick no next round")
    parser.add_argument("--final-test", action="store_true",
                        help="After the stop: this round's YOLO26n on the test split, once -> artifacts/final_test/")
    parser.add_argument("--test-run", type=int, default=1, help="With --final-test: -> artifacts/final_test/run_K")
    parser.add_argument("--mine-only", action="store_true",
                        help="Round N is already trained (continued after the stop): only pick round N+1")
    parser.add_argument("--kaggle-dataset", required=True, help="Existing private Kaggle dataset owner/slug")
    parser.add_argument("--kaggle-kernel", required=True, help="Kaggle kernel owner/slug to update and run")
    parser.add_argument("--dataset-root", type=Path, default=PROJECT_ROOT / "dataset")
    parser.add_argument("--classes", type=Path, default=PROJECT_ROOT / "config" / "classes.json")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--machine-shape", default="NvidiaTeslaT4")
    parser.add_argument("--timeout-seconds", type=int, default=43200)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--dataset-grace-seconds", type=int, default=120,
                        help="Wait after the new dataset version is ready before running the kernel")
    parser.add_argument("--skip-dvc-pull", action="store_true")
    parser.add_argument("--allow-unreleased-data", action="store_true", help="Experiments only")
    parser.add_argument("--dry-run", action="store_true", help="Build the upload in --keep and stop")
    parser.add_argument("--keep", type=Path, help="Build the upload here instead of .work/kaggle/<run>-<time>")
    parser.add_argument("--install-from", type=Path,
                        help="Install a kept Kaggle output (a failed install) instead of a new Kaggle run")
    parser.add_argument("--confirm-upload", action="store_true",
                        help="Acknowledge uploading QC data and pool images to the private Kaggle dataset")
    args = parser.parse_args(argv)
    if args.prelabel_round0 and args.round != 0:
        parser.error("--prelabel-round0 is for --round 0 only; later rounds get predictions from the Kaggle round")
    if sum([args.prelabel_round0, args.final, args.final_test, args.mine_only]) > 1:
        parser.error("use only one of --prelabel-round0, --final, --final-test, --mine-only")
    return args


def require_private(dataset_ref: str) -> None:
    """Refuse to upload unless Kaggle itself says the dataset is private (not just the config)."""
    from TV4_Training.scripts.run_kaggle_round import kaggle_command

    with tempfile.TemporaryDirectory(prefix="kaggle_meta_") as folder:
        kaggle_command("datasets", "metadata", dataset_ref, "-p", folder)
        meta = json.loads((Path(folder) / "dataset-metadata.json").read_text(encoding="utf-8"))
    info = meta.get("info", meta)
    if info.get("isPrivate") is not True:
        raise PermissionError(f"Kaggle dataset {dataset_ref} is not private (isPrivate={info.get('isPrivate')!r}); "
                              "make it private on kaggle.com before uploading BDD100K images and team labels")


USED_CONFIG = "kernel_config_used.json"  # the kernel copies the kernel_config.json it ran with
STALE_RUNS = 3


def stamp_run_id(upload: Path, run_id: str) -> None:
    """Mark this upload, so the downloaded output can prove it came from it (see run_on_kaggle)."""
    path = upload / "kernel_config.json"
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        data["run_id"] = run_id
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def used_run_id(download: Path) -> str | None:
    try:
        return json.loads((download / USED_CONFIG).read_text(encoding="utf-8")).get("run_id")
    except (OSError, ValueError):
        return None


def run_on_kaggle(upload: Path, kernel_dir: Path, work: Path, dataset_ref: str, kernel_ref: str,
                  args: argparse.Namespace, message: str, salvage_to: Path) -> Path:
    """New dataset version -> run the kernel -> download its output (TV4's Kaggle helpers).

    Kaggle can start the kernel on the PREVIOUS dataset version when it has only just been
    published (11/12/2026: round 0 training re-ran the pre-label upload and its output was
    taken for the training result). So the output must name this upload's run_id; if it
    does not, the old output is thrown away and the kernel is run again (STALE_RUNS times)."""
    from TV4_Training.scripts.run_kaggle_round import (
        kaggle_command, salvage_kernel_output, wait_for_status)

    config = upload / "kernel_config.json"
    expected = json.loads(config.read_text(encoding="utf-8")).get("run_id") if config.is_file() else None
    grace = int(getattr(args, "dataset_grace_seconds", 120) or 0)
    require_private(dataset_ref)
    kaggle_command("datasets", "version", "-p", str(upload), "-m", message, "-r", "zip", "-t")
    wait_for_status(["datasets", "status", dataset_ref], args.timeout_seconds, args.poll_seconds,
                    ("COMPLETE", "READY", "SUCCEEDED"), ("RUNNING", "PROCESSING", "PENDING", "QUEUED"))
    download = work / "output"
    for attempt in range(1, STALE_RUNS + 1):
        if grace:
            print(f"Waiting {grace} s for Kaggle to publish the new dataset version", flush=True)
            time.sleep(grace)
        kaggle_command("kernels", "push", "-p", str(kernel_dir), "--timeout", str(min(args.timeout_seconds, 43200)))
        try:
            status = wait_for_status(["kernels", "status", kernel_ref], args.timeout_seconds, args.poll_seconds,
                                     ("COMPLETE", "SUCCEEDED"), ("RUNNING", "PENDING", "QUEUED", "STARTING"),
                                     require_pending=True)
        except RuntimeError:
            salvage_kernel_output(kernel_ref, salvage_to)
            raise
        print(f"Kaggle run finished: {status}", flush=True)
        if download.exists():
            shutil.rmtree(download)
        download.mkdir()
        kaggle_command("kernels", "output", kernel_ref, "-p", str(download), "-o")
        found = used_run_id(download)
        if expected is None or found == expected:
            return download
        print(f"Kaggle output is from another upload (run_id {found!r}, expected {expected!r}): the kernel "
              f"ran on an older dataset version. Running it again ({attempt}/{STALE_RUNS}).", flush=True)
        shutil.rmtree(download)  # never leave a stale output where the pipeline would install it
    raise RuntimeError(f"Kaggle ran {kernel_ref} on an older version of {dataset_ref} {STALE_RUNS} times; "
                       "check the dataset's versions on kaggle.com, then run the stage again")


def upload_size(upload: Path) -> float:
    return sum(p.stat().st_size for p in upload.rglob("*") if p.is_file()) / 1e9


WORK_ROOT = PROJECT_ROOT / ".work" / "kaggle"


def latest_download(label: str, work_root: Path = WORK_ROOT) -> Path | None:
    """The newest kept Kaggle output for this kind of run (see execute)."""
    found = sorted(p / "output" for p in work_root.glob(f"{label}-*") if (p / "output").is_dir())
    return found[-1] if found else None


def new_work_dir(label: str) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for index in range(1000):
        work = WORK_ROOT / f"{label}-{stamp}" if index == 0 else WORK_ROOT / f"{label}-{stamp}-{index}"
        if not work.exists():
            return work
    raise FileExistsError(f"No free work folder for {label} in {WORK_ROOT}")


def execute(args: argparse.Namespace, label: str, dataset_ref: str, kernel_ref: str, message: str,
            salvage_to: Path, build: Callable[[Path, Path], str], install: Callable[[Path], None]) -> int:
    """Build the upload and kernel in .work/kaggle/<label>-<time>/, run it, install the output.
    The download stays there until it is installed: if installing fails, fix the cause and
    run the same command with --install-from <that folder>/output (no new Kaggle run)."""
    if args.install_from:
        install(args.install_from.resolve())
        print(f"Installed from {args.install_from}")
        return 0
    work = args.keep.resolve() if args.keep else new_work_dir(label)
    upload, kernel_dir = work / "dataset", work / "kernel"
    if upload.exists():
        raise FileExistsError(f"{upload} exists; choose an empty --keep directory")
    upload.mkdir(parents=True)
    summary = build(upload, kernel_dir)
    stamp_run_id(upload, work.name)
    print(f"{summary}, upload {upload_size(upload):.2f} GB in {upload}", flush=True)
    if args.dry_run:
        print("Dry run: nothing uploaded.")
        return 0
    download = run_on_kaggle(upload, kernel_dir, work, dataset_ref, kernel_ref, args, message, salvage_to)
    shutil.rmtree(upload)  # the copy sent to Kaggle; the download is what matters now
    try:
        install(download)
    except Exception:
        print(f"Installing failed; the Kaggle output is kept in {download}. After fixing the cause, run the same "
              f"command with --install-from {download} (no new Kaggle run).", flush=True)
        raise
    if not args.keep:
        shutil.rmtree(work)
    return 0


def main(argv: list[str] | None = None) -> int:
    from TV4_Training.scripts.run_kaggle_round import validate_reference

    args = parse_args(argv)
    if not (args.dry_run or args.confirm_upload or args.install_from):
        raise SystemExit("Pass --confirm-upload once the Kaggle dataset is confirmed private (or use --dry-run).")
    dataset_ref = validate_reference(args.kaggle_dataset, "--kaggle-dataset")
    kernel_ref = validate_reference(args.kaggle_kernel, "--kaggle-kernel")
    dataset_root = args.dataset_root.resolve()
    manifest = dataset_root / "metadata" / "data_manifest.csv"
    if args.prelabel_round0:
        return main_prelabel(args, dataset_ref, kernel_ref, dataset_root, manifest)
    if args.final_test:
        return main_final_test(args, dataset_ref, kernel_ref, dataset_root)
    if args.mine_only:
        return main_mine_only(args, dataset_ref, kernel_ref, dataset_root, manifest)

    from scripts.al_helpers import collect_data_version, require_released_data
    from TV4_Training.scripts.run_round import ensure_output_available, pull_inputs

    cfg = load_config(args.config)
    n = args.round
    mine = not args.final
    models = PROJECT_ROOT / "artifacts" / "models"

    def install(download: Path) -> None:
        installed = install_outputs(download, n, mine=mine)
        for key, path in installed.items():
            print(f"{key}: {path}")
        if mine:
            report = json.loads((installed["hardcases"] / "mining_report.json").read_text(encoding="utf-8"))
            print(json.dumps(report["unseen_data"], indent=2))

    if not args.install_from:
        if not args.skip_dvc_pull:
            pull_inputs(n)
        for target in (models / f"round_{n}", models / f"round_{n}_aux"):
            ensure_output_available(target)
        hard_target = PROJECT_ROOT / "artifacts" / "hardcases" / f"round_{n + 1}"
        if mine and hard_target.exists():
            raise FileExistsError(f"{hard_target} already exists")

    def build(upload: Path, kernel_dir: Path) -> str:
        data_version = collect_data_version(PROJECT_ROOT, dataset_root, n, manifest)
        if not args.allow_unreleased_data:
            require_released_data(data_version)
        kcfg = build_upload(upload, n, dataset_ref, dataset_root, manifest, args.classes, data_version, cfg,
                            models, mine=mine)
        build_kernel(kernel_dir, dataset_ref, kernel_ref, n, args.machine_shape)
        shard_text = (f"shard {kcfg['shard']} ({len(list((upload / 'pool_shard' / 'images').iterdir()))} images)"
                      if mine else "last round, no mining")
        reused = f", reusing trained {sorted(kcfg['reused'])} from a failed run" if kcfg.get("reused") else ""
        return f"Round {n}: {shard_text}, epochs {kcfg['epochs']}{reused}"

    return execute(args, f"round_{n}", dataset_ref, kernel_ref, f"pipeline round {n}", models / f"round_{n}",
                   build, install)


def main_mine_only(args: argparse.Namespace, dataset_ref: str, kernel_ref: str, dataset_root: Path,
                   manifest: Path) -> int:
    n = args.round
    target = PROJECT_ROOT / "artifacts" / "hardcases" / f"round_{n + 1}"
    if target.exists():
        raise FileExistsError(f"{target} already exists")
    cfg = load_config(args.config)
    models = PROJECT_ROOT / "artifacts" / "models"

    def build(upload: Path, kernel_dir: Path) -> str:
        kcfg = build_mine_upload(upload, n, dataset_ref, dataset_root, manifest, cfg, models)
        build_kernel(kernel_dir, dataset_ref, kernel_ref, n, args.machine_shape)
        return f"Round {n} (already trained): pick round {n + 1} from shard {kcfg['shard']}"

    return execute(args, f"mine_{n}", dataset_ref, kernel_ref, f"pipeline round {n} mine only", target,
                   build, lambda download: print(f"hardcases: {install_mined(download, n)}"))


def main_final_test(args: argparse.Namespace, dataset_ref: str, kernel_ref: str, dataset_root: Path) -> int:
    target = final_test_dir(PROJECT_ROOT, args.test_run)
    if target.exists():
        raise FileExistsError(f"{target} already exists")
    cfg = load_config(args.config)
    model_dir = PROJECT_ROOT / "artifacts" / "models" / f"round_{args.round}"

    def build(upload: Path, kernel_dir: Path) -> str:
        kcfg = build_final_test_upload(upload, dataset_ref, dataset_root, args.classes, model_dir, args.round, cfg)
        build_kernel(kernel_dir, dataset_ref, kernel_ref, args.round, args.machine_shape)
        return f"Final test: round {args.round} {kcfg['main_model']} on {kcfg['images']} test images"

    def install(download: Path) -> None:
        install_final_test(download, target)
        print(f"final test: {target}")

    return execute(args, f"final_test_{args.test_run}", dataset_ref, kernel_ref,
                   f"pipeline final test (round {args.round})", target, build, install)


def main_prelabel(args: argparse.Namespace, dataset_ref: str, kernel_ref: str, dataset_root: Path,
                  manifest: Path) -> int:
    target = PROJECT_ROOT / "artifacts" / "predictions" / "round_0"
    if target.exists():
        raise FileExistsError(f"{target} already exists")

    def build(upload: Path, kernel_dir: Path) -> str:
        kcfg = build_prelabel_upload(upload, dataset_ref, dataset_root, manifest)
        build_kernel(kernel_dir, dataset_ref, kernel_ref, 0, args.machine_shape)
        return f"Round 0 pre-label: {kcfg['images']} seed images, models {kcfg['models']}, imgsz {kcfg['imgsz']}"

    def install(download: Path) -> None:
        install_predictions(download, target)
        print(f"predictions: {target}")

    return execute(args, "prelabel_0", dataset_ref, kernel_ref, "pipeline round 0 pre-label", target, build, install)


if __name__ == "__main__":
    raise SystemExit(main())
