#!/usr/bin/env python3
"""One active-learning round on a GPU (the Kaggle kernel runs this; it also runs locally).

  1. train YOLO26n (the project's model) on released rounds 0..N, evaluate on val
  2. train RT-DETR-L (second opinion) on the same data
  3. both trained models predict the round's pool shard
  4. pick round N+1: hard cases (where the two disagree / YOLO is unsure) + random control
  5. the OLD model (round N-1's YOLO26n; pretrained YOLO26n for N = 0) predicts the
     selected images, so TV2 can flag where the new model changed its mind

Input root layout (built by pipeline/kaggle_round.py):
  round_0..round_N/, val/, metadata/data_manifest.csv, config/classes.json, data_version.json
  kernel_config.json, pool_shard/candidates.csv, pool_shard/images/, weights/*.pt
  previous_metrics.json, previous_metrics_aux.json   (optional)
Output root:
  artifacts/models/round_N/        YOLO26n package (best.pt, metrics.json, ...)
  artifacts/models/round_N_aux/    RT-DETR-L package
  artifacts/hardcases/round_N+1/   selected_images.csv, scores.csv, mining_report.json,
                                   predictions_main.json, predictions_aux.json,
                                   predictions_old.json   (TV2 format, selected images)

Round 0 (kernel_config mode=prelabel): nothing is trained yet; TV2's pretrained models
predict the uploaded seed images -> artifacts/predictions/round_0/ (see run_prelabel).
The loop's last round (mine=false) trains both models and stops after step 2. An uploaded
trained/main or trained/aux (round N's package: the loop was continued, or a failed run
finished that model) skips that model's training.
Drafts for round N+1 (predictions_*.json) are drawn at draft_imgsz, TV2's inference size;
the hard-case scores use the training size.
After the stop (mode=final_test): the best round's YOLO26n on the test split, once
-> artifacts/final_test/metrics.json (see run_final_test).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent
for path in (CODE_ROOT, CODE_ROOT / "TV2_Prelabel" / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from pipeline import hard_cases  # noqa: E402

PREDICT_CONF = 0.05  # low on purpose: borderline boxes are a signal, TV2 applies its own draft thresholds


# ---------------------------------------------------------------- prediction
def to_project_boxes(dets: list[tuple], w: int, h: int, coco: bool) -> tuple[list[dict], list[dict]]:
    """(cls, conf, x1, y1, x2, y2) -> TV2-format boxes. Pretrained COCO models are mapped to
    the project's classes exactly as TV2 does; trained models already use the project ids."""
    if coco:
        import prelabel as P  # TV2's mapping, so drafts mean the same thing in every round

        return P.split_detections(dets, w, h)
    boxes = []
    for cls, conf, x1, y1, x2, y2 in dets:
        x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        boxes.append({"cls": int(cls), "conf": round(float(conf), 4), "x1": round(x1, 1),
                      "y1": round(y1, 1), "x2": round(x2, 1), "y2": round(y2, 1)})
    return boxes, []


def ultralytics_predict(weights: str, kind: str, files: list[Path], imgsz: int, device: str,
                        coco: bool, batch: int = 8) -> dict[str, Any]:
    # 8 images per predict call: 32 at the 1280 px draft size ran a 15 GB Kaggle GPU out of memory
    from ultralytics import RTDETR, YOLO

    model = RTDETR(weights) if kind == "rtdetr" else YOLO(weights)
    images: dict[str, Any] = {}
    started = time.time()
    for start in range(0, len(files), batch):
        chunk = files[start:start + batch]
        for result in model.predict([str(p) for p in chunk], imgsz=imgsz, conf=PREDICT_CONF, device=device,
                                    verbose=False, max_det=300):
            h, w = result.orig_shape
            dets = list(zip(result.boxes.cls.int().tolist(), result.boxes.conf.tolist(),
                            *zip(*result.boxes.xyxy.tolist()))) if len(result.boxes) else []
            boxes, aux = to_project_boxes(dets, w, h, coco)
            images[Path(result.path).name] = {"w": w, "h": h, "boxes": boxes, "aux": aux}
        print(f"[predict {Path(weights).name}] {min(start + batch, len(files))}/{len(files)} "
              f"{time.time() - started:.0f}s", flush=True)
    return {"model": str(weights), "kind": kind, "coco_mapped": coco, "imgsz": imgsz,
            "conf_raw": PREDICT_CONF, "images": images}


def subset(predictions: dict[str, Any], names: set[str]) -> dict[str, Any]:
    return {**predictions, "images": {k: v for k, v in predictions["images"].items() if k in names}}


# ---------------------------------------------------------------- training
def tv4_train(input_root: Path, output: Path, round_number: int, model: str, weights: str,
              previous_metrics: Path | None, cfg: dict[str, Any]) -> dict[str, Any]:
    """TV4's own training (validation, metrics, report), staged and published atomically."""
    from TV4_Training.scripts.run_round import prepare_stage, publish_stage, train

    stage = prepare_stage(output)
    args = SimpleNamespace(
        data_version=json.loads((input_root / "data_version.json").read_text(encoding="utf-8")),
        dataset_root=input_root, round=round_number, classes=input_root / "config" / "classes.json",
        model=model, weights=weights, previous_metrics=previous_metrics,
        epochs=cfg["epochs"], imgsz=cfg["imgsz"], batch=cfg["batch"][model], seed=cfg.get("seed", 42),
        workers=cfg.get("workers", 2), top_k=cfg.get("top_k", 100), device=cfg.get("device", "0"),
    )
    _, metrics = train(args, stage, input_root / "metadata" / "data_manifest.csv")
    publish_stage(stage, output)
    return metrics


# ---------------------------------------------------------------- the round
def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def run_round(
    input_root: Path,
    output_root: Path,
    cfg: dict[str, Any],
    train_fn: Callable[..., dict[str, Any]] = tv4_train,
    predict_fn: Callable[..., dict[str, Any]] = ultralytics_predict,
) -> dict[str, Any]:
    n = cfg["round"]
    models_dir = output_root / "artifacts" / "models"
    main_dir, aux_dir = models_dir / f"round_{n}", models_dir / f"round_{n}_aux"
    hard_dir = output_root / "artifacts" / "hardcases" / f"round_{n + 1}"
    timings: dict[str, float] = {}
    receipt: dict[str, Any] = {"round": n, "next_round": n + 1, "config": cfg}

    def step(name: str, done: Path, action: Callable[[], Any]) -> None:
        if done.exists():  # resume: a finished step is not repeated
            print(f"[{name}] already done ({done})", flush=True)
            return
        started = time.time()
        action()
        timings[name] = round(time.time() - started, 1)
        print(f"[{name}] {timings[name]}s", flush=True)

    optional = lambda name: (input_root / name) if (input_root / name).is_file() else None
    weights = lambda key: str(input_root / cfg["weights"][key]) if cfg["weights"][key].endswith(".pt") \
        and (input_root / cfg["weights"][key]).is_file() else cfg["weights"][key]

    # trained/<main|aux>: a model of this round that is already trained (the loop was continued,
    # or a failed run finished it); its training step is then skipped
    import shutil

    for key, target in (("main", main_dir), ("aux", aux_dir)):
        if (input_root / "trained" / key / "metrics.json").is_file() and not target.exists():
            shutil.copytree(input_root / "trained" / key, target)
            print(f"[train_{key}] reusing the uploaded package", flush=True)
    step("train_main", main_dir / "metrics.json", lambda: train_fn(
        input_root, main_dir, n, cfg["main_model"], weights("main"), optional("previous_metrics.json"), cfg))
    step("train_aux", aux_dir / "metrics.json", lambda: train_fn(
        input_root, aux_dir, n, cfg["aux_model"], weights("aux"), optional("previous_metrics_aux.json"), cfg))
    if not cfg.get("mine", True):  # the loop's last round: nothing to pick for a round that will not run
        receipt["timings_seconds"] = timings
        write_json(output_root / "artifacts" / "kernel_round.json", receipt)
        return receipt

    shard_dir = input_root / "pool_shard"
    candidates = hard_cases.read_csv(shard_dir / "candidates.csv")
    files = [shard_dir / "images" / c["image_id"] for c in candidates]
    missing = [p.name for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} shard images missing, e.g. {missing[:5]}")
    work = output_root / "work"
    device, imgsz = cfg.get("device", "0"), cfg["imgsz"]
    step("predict_main", work / "shard_main.json", lambda: write_json(work / "shard_main.json", predict_fn(
        str(main_dir / "best.pt"), "yolo", files, imgsz, device, False)))
    step("predict_aux", work / "shard_aux.json", lambda: write_json(work / "shard_aux.json", predict_fn(
        str(aux_dir / "best.pt"), "rtdetr", files, imgsz, device, False)))

    def mine() -> None:
        main_preds = json.loads((work / "shard_main.json").read_text(encoding="utf-8"))
        aux_preds = json.loads((work / "shard_aux.json").read_text(encoding="utf-8"))
        stage = hard_dir.with_name(hard_dir.name + ".building")
        report = hard_cases.mine(candidates, main_preds["images"], aux_preds["images"], stage,
                                 cfg["selection"], seed=f"round-{n + 1}")
        chosen = {r["image_id"] for r in hard_cases.read_csv(stage / "selected_images.csv")}
        chosen_files = [shard_dir / "images" / name for name in sorted(chosen)]
        draft = int(cfg.get("draft_imgsz") or imgsz)
        if draft == imgsz:  # the shard predictions are already at the draft size
            write_json(stage / "predictions_main.json", subset(main_preds, chosen))
            write_json(stage / "predictions_aux.json", subset(aux_preds, chosen))
        else:  # TV2 drafts at its own size (round 0: 1280); scores above stay at the training size
            write_json(stage / "predictions_main.json", predict_fn(
                str(main_dir / "best.pt"), "yolo", chosen_files, draft, device, False))
            write_json(stage / "predictions_aux.json", predict_fn(
                str(aux_dir / "best.pt"), "rtdetr", chosen_files, draft, device, False))
        old = cfg["old_model"]
        write_json(stage / "predictions_old.json", predict_fn(
            weights("old"), "yolo", chosen_files, draft, device, bool(old["coco"])))
        receipt["mining"] = {k: report[k] for k in ("candidates", "selected", "hard", "control_random")}
        stage.rename(hard_dir)

    step("mine_and_old_model", hard_dir / "selected_images.csv", mine)
    receipt["timings_seconds"] = timings
    write_json(output_root / "artifacts" / "kernel_round.json", receipt)
    return receipt


# ---------------------------------------------------------------- round 0: pre-label only
def tv2_run_model(weights: str, files: list[Path], out_json: Path, imgsz: int, conf_raw: float,
                  device: str) -> None:
    """TV2's own inference (COCO -> project classes, rider aux boxes), so the drafts are the
    same as a local prelabel.py run; it writes out_json itself."""
    import prelabel as P

    P.run_model(weights, files, out_json, imgsz, conf_raw, device)


def run_prelabel(
    input_root: Path,
    output_root: Path,
    cfg: dict[str, Any],
    model_fn: Callable[..., None] = tv2_run_model,
) -> dict[str, Any]:
    """Round 0 has no trained model yet: TV2's pretrained models predict the seed images.
    Input: kernel_config.json (mode=prelabel), images/. Output:
    artifacts/predictions/round_0/predictions_main.json, predictions_aux.json (TV2 format)."""
    n = cfg["round"]
    images = sorted((input_root / "images").glob("*.jpg"))
    expected = cfg["images"]
    if len(images) != expected:
        raise FileNotFoundError(f"{len(images)} images uploaded, kernel_config expects {expected}")
    target = output_root / "artifacts" / "predictions" / f"round_{n}"
    stage = target.with_name(target.name + ".building")
    stage.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}
    for key, weights in (("main", cfg["models"][0]), ("aux", cfg["models"][1])):
        started = time.time()
        model_fn(weights, images, stage / f"predictions_{key}.json", cfg["imgsz"], cfg["conf_raw"],
                 cfg.get("device", "0"))
        data = json.loads((stage / f"predictions_{key}.json").read_text(encoding="utf-8"))
        if len(data["images"]) != expected:
            raise RuntimeError(f"{weights}: {len(data['images'])} of {expected} images predicted")
        timings[key] = round(time.time() - started, 1)
    receipt = {"round": n, "mode": "prelabel", "config": cfg, "timings_seconds": timings}
    write_json(stage / "kernel_round.json", receipt)
    if target.exists():
        raise FileExistsError(f"{target} exists")
    stage.rename(target)
    return receipt


# ---------------------------------------------------------------- after the stop: the test set, once
def ultralytics_test(weights: str, test_images: Path, names: list[str], imgsz: int, batch: int,
                     device: str, work: Path) -> dict[str, Any]:
    """TV4's metrics (scripts.al_helpers.extract_metrics) for one checkpoint on the test split."""
    from scripts.al_helpers import extract_metrics, write_dataset_yaml
    from ultralytics import YOLO

    data_yaml = work / "test_data.yaml"
    write_dataset_yaml(data_yaml, [test_images], test_images, names)  # train is unused by val
    results = YOLO(weights).val(data=str(data_yaml), split="val", imgsz=imgsz, batch=batch, device=device,
                                plots=False, project=str(work / "runs"), name="test", exist_ok=False)
    return extract_metrics(results, names)


def run_final_test(
    input_root: Path,
    output_root: Path,
    cfg: dict[str, Any],
    test_fn: Callable[..., dict[str, Any]] = ultralytics_test,
) -> dict[str, Any]:
    """Input: kernel_config.json (mode=final_test, names), test/images, test/labels,
    weights/main.pt. Output: artifacts/final_test/metrics.json."""
    images = input_root / "test" / "images"
    count = len(list(images.glob("*.jpg")))
    if count != cfg["images"]:
        raise FileNotFoundError(f"{count} test images uploaded, kernel_config expects {cfg['images']}")
    names = cfg["names"]  # from config/classes.json on the machine that built the upload
    target = output_root / "artifacts" / "final_test"
    stage = target.with_name(target.name + ".building")
    stage.mkdir(parents=True, exist_ok=True)
    started = time.time()
    metrics = test_fn(str(input_root / "weights" / "main.pt"), images, names, cfg["imgsz"], cfg["batch"],
                      cfg.get("device", "0"), output_root / "work")
    receipt = {"mode": "final_test", "split": "test", "images": count, "round": cfg["round"],
               "model": cfg["main_model"], "val_map50_95": cfg.get("val_map50_95"),
               "seconds": round(time.time() - started, 1), **metrics}
    write_json(stage / "metrics.json", receipt)
    stage.rename(target)
    return receipt


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    cfg = json.loads((args.input / "kernel_config.json").read_text(encoding="utf-8"))
    if cfg.get("mode") == "prelabel":
        receipt = run_prelabel(args.input, args.output, cfg)
        print(json.dumps({"round": receipt["round"], "mode": "prelabel", "timings": receipt["timings_seconds"]}))
        return 0
    if cfg.get("mode") == "final_test":
        receipt = run_final_test(args.input, args.output, cfg)
        print(json.dumps({k: receipt[k] for k in ("round", "images", "map50", "map50_95")}))
        return 0
    receipt = run_round(args.input, args.output, cfg)
    print(json.dumps({"round": receipt["round"], "mining": receipt.get("mining"),
                      "timings": receipt["timings_seconds"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
