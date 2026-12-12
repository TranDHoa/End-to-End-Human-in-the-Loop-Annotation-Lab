from __future__ import annotations

import csv
import json
import sys
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import yaml

from scripts.al_helpers import (
    IOU_THRESHOLDS,
    class_names,
    collect_data_version,
    extract_metrics,
    require_released_data,
    top_k_detections,
    validate_training_rounds,
)
from TV4_Training.scripts.run_round import (
    HANDOFF_FILES,
    prepare_stage,
    publish_stage,
    stage_path,
    train,
    training_run_path,
)
from TV4_Training.scripts.run_kaggle_round import (
    build_kernel_source,
    build_upload_dataset,
    install_kernel_output,
    wait_for_status,
)


PROJECT = Path(__file__).resolve().parents[1]
CLASSES = PROJECT / "config" / "classes.json"


class ActiveLearningToolsTest(unittest.TestCase):
    def create_split(self, root: Path, images: dict[str, str]) -> None:
        image_dir = root / "images"
        label_dir = root / "labels"
        image_dir.mkdir(parents=True)
        label_dir.mkdir()
        for name, label in images.items():
            (image_dir / name).write_bytes(b"synthetic-image")
            (label_dir / f"{Path(name).stem}.txt").write_text(label, encoding="utf-8")

    def write_manifest(self, path: Path, rows: list[dict[str, str]]) -> None:
        fields = [
            "image_id", "base_split", "active_split", "label_status",
            "selected_round", "image_path", "group_id",
        ]
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def make_dataset(self, root: Path) -> tuple[Path, Path]:
        dataset = root / "dataset"
        rows = []
        for round_number, name in ((0, "seed.jpg"), (1, "next.jpg")):
            self.create_split(
                dataset / f"round_{round_number}",
                {name: "3 0.5 0.5 0.2 0.2\n"},
            )
            rows.append(
                {
                    "image_id": name,
                    "base_split": "train_seed" if round_number == 0 else "pool",
                    "active_split": "train",
                    "label_status": "reviewed",
                    "selected_round": str(round_number),
                    "image_path": f"round_{round_number}/images/{name}",
                    "group_id": name,
                }
            )
        self.create_split(dataset / "val", {"val.jpg": ""})
        rows.append(
            {
                "image_id": "val.jpg",
                "base_split": "val",
                "active_split": "val",
                "label_status": "evaluation_gt",
                "selected_round": "",
                "image_path": "val/images/val.jpg",
                "group_id": "val-group",
            }
        )
        metadata = dataset / "metadata"
        metadata.mkdir()
        manifest = metadata / "data_manifest.csv"
        self.write_manifest(manifest, rows)
        return dataset, manifest

    def previous_round_metrics(self) -> dict[str, object]:
        names = class_names(CLASSES)
        return {
            "round": 0,
            "model": "yolo26n",
            "validation_split": "val",
            "precision": 0.75,
            "recall": 0.65,
            "map50": 0.70,
            "map50_95": 0.60,
            "map_by_iou": {f"{value:.2f}": 0.60 for value in IOU_THRESHOLDS},
            "per_class": {
                str(class_id): {
                    "name": name,
                    "ap50": 0.30,
                    "ap50_95": 0.20,
                    "ap_by_iou": {f"{value:.2f}": 0.20 for value in IOU_THRESHOLDS},
                }
                for class_id, name in enumerate(names)
            },
        }

    def test_training_rounds_require_manifest_match_and_no_group_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            dataset, manifest = self.make_dataset(Path(temporary))
            train_dirs, val_images, _ = validate_training_rounds(dataset, 1, manifest, CLASSES)
            self.assertEqual(len(train_dirs), 2)
            self.assertEqual(len(val_images), 1)

            rows = [
                {
                    "image_id": "seed.jpg",
                    "base_split": "train_seed",
                    "active_split": "train",
                    "label_status": "reviewed",
                    "selected_round": "0",
                    "image_path": "round_0/images/seed.jpg",
                    "group_id": "val-group",
                },
                {
                    "image_id": "next.jpg",
                    "base_split": "pool",
                    "active_split": "train",
                    "label_status": "reviewed",
                    "selected_round": "1",
                    "image_path": "round_1/images/next.jpg",
                    "group_id": "next-group",
                },
                {
                    "image_id": "val.jpg",
                    "base_split": "val",
                    "active_split": "val",
                    "label_status": "evaluation_gt",
                    "selected_round": "",
                    "image_path": "val/images/val.jpg",
                    "group_id": "val-group",
                },
            ]
            self.write_manifest(manifest, rows)
            with self.assertRaisesRegex(ValueError, "share leakage groups"):
                validate_training_rounds(dataset, 1, manifest, CLASSES)

    def test_training_exports_checkpoint_validation_metrics_and_round_deltas(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset, manifest = self.make_dataset(root)
            previous_path = root / "previous_metrics.json"
            previous = self.previous_round_metrics()
            previous_path.write_text(json.dumps(previous), encoding="utf-8")

            class FakeModel:
                def __init__(self, weights: str) -> None:
                    self.weights = weights
                    self.trainer = None

                def train(self, **kwargs: object) -> None:
                    dataset_config = yaml.safe_load(Path(str(kwargs["data"])).read_text())
                    self.assert_dataset_is_tv4_only(dataset_config)
                    run_dir = Path(str(kwargs["project"])) / str(kwargs["name"])
                    checkpoint = run_dir / "weights" / "best.pt"
                    checkpoint.parent.mkdir(parents=True)
                    checkpoint.write_bytes(b"synthetic-checkpoint")
                    (run_dir / "weights" / "last.pt").write_bytes(b"synthetic-last")
                    (run_dir / "results.csv").write_text(
                        "epoch,metrics/mAP50-95(B)\n1,0.5\n2,0.65\n", encoding="utf-8"
                    )
                    (run_dir / "args.yaml").write_text(
                        yaml.safe_dump(
                            {
                                "data": str(kwargs["data"]),
                                "project": str(kwargs["project"]),
                                "save_dir": str(run_dir),
                                "epochs": kwargs["epochs"],
                                "lr0": 0.01,
                            }
                        ),
                        encoding="utf-8",
                    )
                    self.trainer = SimpleNamespace(save_dir=run_dir)

                def val(self, **kwargs: object) -> SimpleNamespace:
                    if kwargs.get("split") != "val":
                        raise AssertionError("Training must validate on val only")
                    dataset_config = yaml.safe_load(Path(str(kwargs["data"])).read_text())
                    self.assert_dataset_is_tv4_only(dataset_config)
                    box = SimpleNamespace(
                        mp=0.8,
                        mr=0.7,
                        map50=0.75,
                        map=0.65,
                        ap_class_index=np.array([3]),
                        ap=np.array(
                            [[0.7, 0.69, 0.68, 0.67, 0.66, 0.65, 0.64, 0.63, 0.62, 0.6]]
                        ),
                        maps=np.array([0.0, 0.0, 0.0, 0.6, 0.0, 0.0]),
                    )
                    return SimpleNamespace(box=box)

                def predict(self, **kwargs: object) -> list[SimpleNamespace]:
                    return [
                        SimpleNamespace(
                            path=kwargs["source"][0],
                            boxes=SimpleNamespace(
                                conf=np.array([0.9, 0.4]),
                                cls=np.array([3, 0]),
                                xyxy=np.array([[1, 2, 3, 4], [4, 5, 6, 7]]),
                            ),
                        )
                    ]

                def assert_dataset_is_tv4_only(self, dataset_config: dict[str, Any]) -> None:
                    self_outer.assertEqual(
                        {Path(path).parent.name for path in dataset_config["train"]},
                        {"round_0", "round_1"},
                    )
                    self_outer.assertEqual(Path(dataset_config["val"]).parent.name, "val")
                    self_outer.assertNotIn("test", dataset_config)
                    self_outer.assertNotIn("pool", dataset_config)

            self_outer = self
            fake_ultralytics = SimpleNamespace(
                YOLO=FakeModel,
                RTDETR=FakeModel,
                __version__="test",
            )
            fake_torch = SimpleNamespace(__version__="test")
            output = root / "models" / "round_1"
            output.mkdir(parents=True)
            args = SimpleNamespace(
                dataset_root=dataset,
                round=1,
                classes=CLASSES,
                model="yolo26n",
                weights="yolo26n.pt",
                previous_metrics=previous_path,
                epochs=2,
                imgsz=640,
                batch=4,
                seed=42,
                device="cpu",
                workers=2,
                top_k=1,
            )
            with patch.dict(
                sys.modules,
                {"ultralytics": fake_ultralytics, "torch": fake_torch},
            ):
                checkpoint, metrics = train(args, output, manifest)

            self.assertTrue(checkpoint.is_file())
            self.assertEqual(metrics["training_images"], 2)
            self.assertEqual(metrics["validation_images"], 1)
            self.assertEqual(metrics["per_class"]["3"]["ap50_95"], 0.6)
            self.assertEqual(metrics["map_by_iou"]["0.50"], 0.7)
            self.assertEqual(metrics["map_by_iou"]["0.95"], 0.6)
            self.assertEqual(metrics["top_k_detection_count"], 1)
            self.assertEqual(metrics["change_vs_previous"]["previous_round"], 0)
            self.assertAlmostEqual(metrics["change_vs_previous"]["metrics"]["map50_95"], 0.05)
            self.assertAlmostEqual(metrics["change_vs_previous"]["map_by_iou"]["0.50"], 0.1)
            self.assertFalse((output / "data.yaml").exists())
            self.assertTrue((output / "training_report.md").is_file())
            self.assertIn("0.65", (output / "results.csv").read_text(encoding="utf-8"))
            train_args = yaml.safe_load((output / "train_args.yaml").read_text(encoding="utf-8"))
            self.assertEqual(train_args["lr0"], 0.01)
            for key in ("data", "project", "save_dir"):
                self.assertNotIn(temporary, train_args[key])
                self.assertNotIn("/", train_args[key])
                self.assertNotIn("\\", train_args[key])
            self.assertTrue((output / "training_run" / "weights" / "last.pt").is_file())
            with (output / "top_k_detections.csv").open(
                newline="", encoding="utf-8"
            ) as stream:
                detections = list(csv.DictReader(stream))
            self.assertEqual(detections[0]["class_name"], "traffic sign")
            self.assertEqual(detections[0]["confidence"], "0.9")
            metadata = json.loads((output / "run_metadata.json").read_text(encoding="utf-8"))
            self.assertFalse(metadata["test_evaluated"])
            self.assertEqual(metadata["data_version"]["source"], "external_dataset_root")
            self.assertFalse(metadata["data_version"]["released"])
            self.assertIn(
                "do not hand off", (output / "training_report.md").read_text(encoding="utf-8")
            )
            with (output / "round_metrics.csv").open(newline="", encoding="utf-8") as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row["compared_to_round"], "0")
            self.assertAlmostEqual(float(row["delta_map50_95"]), 0.05)

    def test_invalid_previous_round_fails_before_model_initialization(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset, manifest = self.make_dataset(root)
            previous_path = root / "previous_metrics.json"
            previous = self.previous_round_metrics()
            previous["round"] = -1
            previous_path.write_text(json.dumps(previous), encoding="utf-8")

            class UnexpectedModel:
                def __init__(self, _weights: str) -> None:
                    raise AssertionError(
                        f"Model should not initialize with invalid comparison metrics: {_weights}"
                    )

            fake_ultralytics = SimpleNamespace(
                YOLO=UnexpectedModel,
                RTDETR=UnexpectedModel,
                __version__="test",
            )
            args = SimpleNamespace(
                dataset_root=dataset,
                round=1,
                classes=CLASSES,
                model="yolo26n",
                weights="yolo26n.pt",
                previous_metrics=previous_path,
                epochs=2,
                imgsz=640,
                batch=4,
                seed=42,
                device="cpu",
                workers=2,
                top_k=1,
            )
            output = root / "models"
            output.mkdir()
            with patch.dict(sys.modules, {"ultralytics": fake_ultralytics}):
                with self.assertRaisesRegex(ValueError, "immediately preceding"):
                    train(args, output, manifest)

    def test_interrupted_run_is_never_published_and_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "models" / "round_1"
            stage = prepare_stage(output)
            self.assertEqual(stage, stage_path(output))
            (stage / "best.pt").write_bytes(b"checkpoint-before-crash")
            (stage / "training_run").mkdir()
            (stage / "training_run" / "results.csv").write_text("epoch\n1\n", encoding="utf-8")

            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                publish_stage(stage, output)
            self.assertFalse(output.exists())
            self.assertTrue((stage / "best.pt").is_file())

            with patch("builtins.print"):
                retry_stage = prepare_stage(output)
            self.assertEqual(list(retry_stage.iterdir()), [])
            failed = [path for path in output.parent.iterdir() if ".failed-" in path.name]
            self.assertEqual(len(failed), 1)
            self.assertEqual(
                (failed[0] / "best.pt").read_bytes(), b"checkpoint-before-crash"
            )
            self.assertTrue((failed[0] / "training_run" / "results.csv").is_file())

    def test_complete_run_is_published_without_heavy_training_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "models" / "round_0"
            output.mkdir(parents=True)
            (output / ".gitkeep").write_text("", encoding="utf-8")
            stage = prepare_stage(output)
            for name in HANDOFF_FILES:
                (stage / name).write_text(name, encoding="utf-8")
            (stage / "training_run" / "weights").mkdir(parents=True)
            (stage / "training_run" / "weights" / "last.pt").write_bytes(b"last")

            publish_stage(stage, output)

            self.assertFalse(stage.exists())
            self.assertEqual(sorted(path.name for path in output.iterdir()), sorted(HANDOFF_FILES))
            self.assertTrue(
                (training_run_path(output) / "weights" / "last.pt").is_file()
            )
            with self.assertRaisesRegex(FileExistsError, "already contains"):
                prepare_stage(output)

    def test_top_k_detections_are_confidence_sorted_and_threshold_ap_is_extracted(self) -> None:
        names = class_names(CLASSES)
        first = SimpleNamespace(
            path="z.jpg",
            boxes=SimpleNamespace(
                conf=np.array([0.3, 0.95]),
                cls=np.array([0, 3]),
                xyxy=np.array([[0, 1, 2, 3], [4, 5, 6, 7]]),
            ),
        )
        second = SimpleNamespace(
            path="a.jpg",
            boxes=SimpleNamespace(
                conf=np.array([0.95]),
                cls=np.array([1]),
                xyxy=np.array([[8, 9, 10, 11]]),
            ),
        )
        model = SimpleNamespace(
            predict=lambda **kwargs: iter([first, second]) if kwargs.get("conf") == 0.001 else iter([])
        )
        ranked = top_k_detections(
            model,
            [Path("z.jpg"), Path("a.jpg")],
            names,
            2,
            conf=0.001,
        )
        self.assertEqual(
            [(row["rank"], row["image_id"]) for row in ranked],
            [(1, "a.jpg"), (2, "z.jpg")],
        )

        # The images go to predict `batch` at a time, never all at once (one batch of 300
        # val images ran a 15 GB GPU out of memory); the ranking is the same.
        sources = []
        chunked = SimpleNamespace(predict=lambda **kwargs: (
            sources.append(kwargs["source"]) or iter([first if kwargs["source"] == ["z.jpg"] else second])))
        ranked = top_k_detections(model=chunked, images=[Path("z.jpg"), Path("a.jpg")], names=names,
                                  limit=2, conf=0.001, batch=1)
        self.assertEqual(sources, [["z.jpg"], ["a.jpg"]])
        self.assertEqual([(row["rank"], row["image_id"]) for row in ranked], [(1, "a.jpg"), (2, "z.jpg")])

        metrics = extract_metrics(
            SimpleNamespace(
                box=SimpleNamespace(
                    mp=0.8,
                    mr=0.7,
                    map50=0.75,
                    map=0.65,
                    ap_class_index=np.array([3]),
                    ap=np.array([[0.7] * len(IOU_THRESHOLDS)]),
                    maps=np.array([0.0, 0.0, 0.0, 0.6, 0.0, 0.0]),
                )
            ),
            names,
        )
        self.assertEqual(
            list(metrics["map_by_iou"]),
            [f"{value:.2f}" for value in IOU_THRESHOLDS],
        )
        self.assertEqual(metrics["per_class"]["3"]["ap_by_iou"]["0.95"], 0.7)

    def test_kaggle_staging_uploads_only_rounds_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset, manifest = self.make_dataset(root)
            with manifest.open(newline="", encoding="utf-8") as stream:
                original_rows = list(csv.DictReader(stream))
            original_rows.extend(
                [
                    {
                        "image_id": "test-secret.jpg",
                        "base_split": "test",
                        "active_split": "test",
                        "label_status": "evaluation_gt",
                        "selected_round": "",
                        "image_path": "test/images/test-secret.jpg",
                        "group_id": "test-group",
                    },
                    {
                        "image_id": "pool.jpg",
                        "base_split": "pool",
                        "active_split": "pool",
                        "label_status": "unlabeled",
                        "selected_round": "",
                        "image_path": "pool/images/pool.jpg",
                        "group_id": "pool-group",
                    },
                ]
            )
            self.write_manifest(manifest, original_rows)
            stage = root / "upload"
            stage.mkdir()
            build_upload_dataset(
                stage,
                dataset,
                manifest,
                CLASSES,
                1,
                "owner/private-round-data",
                None,
                {"git_commit": "abc123", "released": True},
            )
            self.assertEqual(
                json.loads((stage / "data_version.json").read_text(encoding="utf-8"))["git_commit"],
                "abc123",
            )
            self.assertTrue((stage / "round_0" / "images" / "seed.jpg").is_file())
            self.assertTrue((stage / "val" / "images" / "val.jpg").is_file())
            self.assertFalse((stage / "pool").exists())
            self.assertFalse((stage / "test").exists())
            with (stage / "metadata" / "data_manifest.csv").open(
                newline="", encoding="utf-8"
            ) as stream:
                staged_rows = list(csv.DictReader(stream))
            staged_ids = {row["image_id"] for row in staged_rows}
            self.assertNotIn("test-secret.jpg", staged_ids)
            self.assertNotIn("pool.jpg", staged_ids)
            self.assertEqual(
                json.loads((stage / "dataset-metadata.json").read_text())["id"],
                "owner/private-round-data",
            )

    def test_kaggle_kernel_metadata_defaults_to_private_and_gates_internet(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            kernel_dir = Path(temporary) / "train-round-1"
            build_kernel_source(
                kernel_dir,
                "owner/private-round-data",
                "owner/train-round-1",
                1,
                "yolo26n",
                None,
                20,
                640,
                16,
                42,
                2,
                100,
                "NvidiaTeslaT4",
                False,
            )
            metadata = json.loads((kernel_dir / "kernel-metadata.json").read_text())
            self.assertEqual(metadata["id"], "owner/train-round-1")
            self.assertEqual(metadata["dataset_sources"], ["owner/private-round-data"])
            self.assertEqual(metadata["is_private"], "true")
            self.assertEqual(metadata["enable_gpu"], "true")
            self.assertEqual(metadata["enable_internet"], "false")
            source = (kernel_dir / "train_round.py").read_text(encoding="utf-8")
            compile(source, str(kernel_dir / "train_round.py"), "exec")
            self.assertIn("ultralytics==8.4.228", source)
            self.assertNotIn("requirements", source)
            self.assertIn("publish_stage(stage, output)", source)
            self.assertIn("data_version.json", source)

    def test_kaggle_download_is_published_through_staging(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            remote = root / "download" / "artifacts" / "models"
            package = remote / "round_2"
            package.mkdir(parents=True)
            for name in HANDOFF_FILES:
                (package / name).write_text(name, encoding="utf-8")
            (remote / "round_2_training_run" / "weights").mkdir(parents=True)
            (remote / "round_2_training_run" / "weights" / "last.pt").write_bytes(b"last")
            output = root / "local" / "round_2"

            install_kernel_output(root / "download", output)

            self.assertEqual(sorted(path.name for path in output.iterdir()), sorted(HANDOFF_FILES))
            self.assertTrue((training_run_path(output) / "weights" / "last.pt").is_file())

            (package / "metrics.json").unlink()
            broken_output = root / "local_broken" / "round_2"
            with self.assertRaisesRegex(FileNotFoundError, "Expected one published"):
                install_kernel_output(root / "download", broken_output)
            self.assertFalse(broken_output.exists())

    def test_data_version_flags_unreleased_rounds(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            dataset = repo / "dataset"
            dataset.mkdir()
            manifest = dataset / "manifest.csv"
            manifest.write_text("image_id\n", encoding="utf-8")
            (dataset / "round_0.dvc").write_text(
                "outs:\n- md5: aaa.dir\n  size: 10\n  nfiles: 2\n  path: round_0\n",
                encoding="utf-8",
            )
            (dataset / "val.dvc").write_text(
                "outs:\n- md5: vvv.dir\n  size: 5\n  nfiles: 1\n  path: val\n",
                encoding="utf-8",
            )
            info = collect_data_version(repo, dataset, 1, manifest)
            self.assertEqual(info["source"], "repository")
            self.assertEqual(info["dvc_pointers"]["round_0.dvc"]["md5"], "aaa.dir")
            self.assertIsNone(info["dvc_pointers"]["round_1.dvc"])
            self.assertFalse(info["released"])
            self.assertTrue(any("round_1.dvc" in problem for problem in info["problems"]))
            with self.assertRaisesRegex(ValueError, "allow-unreleased-data"):
                require_released_data(info)

            external = collect_data_version(repo, repo / "elsewhere", 0, manifest)
            self.assertEqual(external["source"], "external_dataset_root")
            self.assertFalse(external["released"])

    def test_kaggle_status_waits_for_completion_and_rejects_unknown_states(self) -> None:
        running = subprocess.CompletedProcess(["kaggle"], 0, "KernelWorkerStatus.RUNNING", "")
        completed = subprocess.CompletedProcess(["kaggle"], 0, "KernelWorkerStatus.COMPLETE", "")
        stale_complete = subprocess.CompletedProcess(
            ["kaggle"], 0, "KernelWorkerStatus.COMPLETE", ""
        )
        with patch(
            "TV4_Training.scripts.run_kaggle_round.kaggle_command",
            side_effect=[stale_complete, running, completed],
        ), patch("TV4_Training.scripts.run_kaggle_round.time.sleep"):
            status = wait_for_status(
                ["kernels", "status", "owner/kernel"],
                5,
                1,
                ("COMPLETE",),
                ("RUNNING",),
                require_pending=True,
            )
        self.assertIn("COMPLETE", status)

        incomplete = subprocess.CompletedProcess(["kaggle"], 0, "KernelWorkerStatus.INCOMPLETE", "")
        with patch(
            "TV4_Training.scripts.run_kaggle_round.kaggle_command",
            return_value=incomplete,
        ):
            with self.assertRaisesRegex(RuntimeError, "Unrecognized Kaggle job status"):
                wait_for_status(
                    ["kernels", "status", "owner/kernel"],
                    5,
                    1,
                    ("COMPLETE",),
                    ("RUNNING",),
                )


if __name__ == "__main__":
    unittest.main()
