"""TV2 round automation: selection rules, real merge/auto-QC/package steps, TV3 compatibility."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "TV2_Prelabel" / "scripts"))
sys.path.insert(0, str(PROJECT / "TV3_CVAT_QC" / "scripts"))
sys.path.insert(0, str(PROJECT / "scripts"))

import run_prelabel_round as R  # noqa: E402
from auto_import_prelabel import load_labels, validate_dataset_package  # noqa: E402
from common import file_md5  # noqa: E402

MANIFEST_FIELDS = ["image_id", "base_split", "active_split", "selected_round", "image_path",
                   "label_path", "label_status", "group_id", "md5", "timeofday", "weather", "scene"]


def fake_prelabel(command: list[str], log: Path, fail: list[bool] | None = None) -> None:
    """Stand-in for prelabel.py: same outputs, no model download."""
    if fail:
        fail.pop()
        raise R.RoundError("simulated crash during model inference")
    value = lambda flag: command[command.index(flag) + 1]
    out, round_number = Path(value("--out")), int(value("--round"))
    with open(value("--manifest"), newline="", encoding="utf-8") as stream:
        names = [row["file_name"] for row in csv.DictReader(stream)]
    models: dict[str, dict] = {"yolo26n": {}, "rtdetr-l": {}}
    for index, name in enumerate(names):
        boxes = [] if index == 1 else [
            dict(cls=0, conf=0.9, x1=10.0, y1=10.0, x2=40.0, y2=30.0),
            dict(cls=3, conf=0.8, x1=50.0, y1=5.0, x2=60.0, y2=15.0),
        ]
        for tag in models:
            models[tag][name] = dict(w=64, h=48, boxes=boxes, aux=[])
    (out / "predictions.json").write_text(json.dumps({"round": round_number, "models": models}), encoding="utf-8")
    # Intermediates the real prelabel.py also leaves behind; the runner must remove them.
    (out / f"predictions_r{round_number}_yolo26n.json").write_text("{}", encoding="utf-8")
    (out / f"r{round_number}_prelabel_yolo.zip").write_bytes(b"primary-only draft")
    (out / "prelabel_report.md").write_text("primary-only counts\n", encoding="utf-8")


class PrelabelRoundTest(unittest.TestCase):
    def make_dataset(self, root: Path, rounds_released: int = 0) -> Path:
        dataset = root / "dataset"
        rows = []
        layout = [("train_seed", "seed_a.jpg", "g1"), ("train_seed", "seed_b.jpg", "g2"),
                  ("train_seed", "seed_c.jpg", "g3"), ("pool", "pool_a.jpg", "p1"),
                  ("pool", "pool_b.jpg", "p1"), ("pool", "pool_c.jpg", "p2"),
                  ("val", "val_a.jpg", "v1")]
        for index, (split, name, group) in enumerate(layout):
            path = dataset / split / "images" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (64, 48), (index * 30, 80, 120)).save(path, "JPEG")
            rows.append(dict(image_id=name, base_split=split, active_split=split, selected_round="",
                             image_path=f"{split}/images/{name}", label_path="",
                             label_status="evaluation_gt" if split == "val" else "unlabeled",
                             group_id=group, md5=file_md5(path), timeofday="daytime",
                             weather="clear", scene="city street"))
        metadata = dataset / "metadata"
        metadata.mkdir()
        with (metadata / "data_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        (metadata / "split.json").write_text(
            json.dumps({"rounds": [{"round": i} for i in range(rounds_released)]}), encoding="utf-8")
        return dataset

    def run_round(self, root: Path, dataset: Path, *extra: str, step=fake_prelabel) -> Path:
        output = root / "artifacts" / "prelabel" / "round_X"
        with patch("builtins.print"):
            R.main(["--dataset-root", str(dataset), "--output", str(output), *extra], prelabel_step=step)
        return output

    def test_round0_uses_every_seed_image_and_tv3_accepts_package(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = self.make_dataset(root)
            output = self.run_round(root, dataset, "--round", "0")

            self.assertFalse(output.with_name("round_X.building").exists())
            with (output / "batch_r0.csv").open(encoding="utf-8") as stream:
                batch = sorted(row["file_name"] for row in csv.DictReader(stream))
            self.assertEqual(batch, ["seed_a.jpg", "seed_b.jpg", "seed_c.jpg"])  # all seed, no pool/val
            for leftover in ("predictions_r0_yolo26n.json", "r0_prelabel_yolo.zip", "prelabel_report.md"):
                self.assertFalse((output / leftover).exists(), leftover)

            labels = load_labels(PROJECT / "TV2_Prelabel" / "configs" / "cvat_labels.json")
            images, classes = validate_dataset_package(output / "prelabeled_dataset.zip", labels)
            self.assertEqual(len(images), 3)
            self.assertEqual(classes[3], "traffic sign")
            self.assertEqual((output / "labels" / "seed_b.txt").read_text(encoding="utf-8"), "")
            self.assertTrue((output / "labels" / "seed_a.txt").read_text(encoding="utf-8").startswith("0 "))

            summary = json.loads((output / "prelabel_run.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["images"], 3)
            self.assertEqual(summary["draft_empty_images"], 1)
            self.assertEqual(summary["draft_boxes_per_class"]["traffic sign"], 2)
            self.assertFalse(summary["trial"])
            self.assertTrue((output / "qc_candidates.csv").is_file())

    def test_round_must_match_released_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = self.make_dataset(root, rounds_released=1)
            with self.assertRaisesRegex(R.RoundError, "1 released round"):
                self.run_round(root, dataset, "--round", "0")

    def test_round1_follows_tv5_selection_and_whole_groups(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = self.make_dataset(root, rounds_released=1)
            selection = root / "selected_images.csv"

            selection.write_text("image_id\npool_a.jpg\n", encoding="utf-8")  # group p1 also has pool_b
            with self.assertRaisesRegex(R.RoundError, "leakage groups"):
                self.run_round(root, dataset, "--round", "1", "--selection", str(selection))

            selection.write_text("image_id\nval_a.jpg\n", encoding="utf-8")
            with self.assertRaisesRegex(R.RoundError, "not in the unlabeled pool"):
                self.run_round(root, dataset, "--round", "1", "--selection", str(selection))

            selection.write_text("image_id\npool_a.jpg\npool_b.jpg\n", encoding="utf-8")
            output = self.run_round(root, dataset, "--round", "1", "--selection", str(selection))
            with zipfile.ZipFile(output / "prelabeled_dataset.zip") as archive:
                listed = archive.read("train.txt").decode("utf-8").split()
            self.assertEqual(listed, ["images/train/pool_a.jpg", "images/train/pool_b.jpg"])

    def test_interrupted_build_resumes_and_is_not_published_early(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = self.make_dataset(root)
            fail = [True]
            step = lambda command, log: fake_prelabel(command, log, fail)
            with self.assertRaisesRegex(R.RoundError, "simulated crash"):
                self.run_round(root, dataset, "--round", "0", step=step)
            stage = root / "artifacts" / "prelabel" / "round_X.building"
            self.assertTrue((stage / "request.json").is_file())
            self.assertFalse((root / "artifacts" / "prelabel" / "round_X").exists())

            output = self.run_round(root, dataset, "--round", "0", step=step)
            self.assertTrue((output / "prelabeled_dataset.zip").is_file())
            self.assertFalse(any(p.name.startswith("round_X.failed") for p in output.parent.iterdir()))

    def test_existing_round_requires_replace_and_keeps_old_copy(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = self.make_dataset(root)
            output = self.run_round(root, dataset, "--round", "0")
            with self.assertRaisesRegex(R.RoundError, "--replace"):
                self.run_round(root, dataset, "--round", "0")
            self.run_round(root, dataset, "--round", "0", "--replace")
            previous = [p for p in output.parent.iterdir() if p.name.startswith("round_X.previous-")]
            self.assertEqual(len(previous), 1)
            self.assertTrue((previous[0] / "prelabeled_dataset.zip").is_file())

    def write_kaggle_round(self, folder: Path, names: list[str], old_boxes: dict, skip: str = "") -> Path:
        """What pipeline/kernel_round.py leaves in artifacts/hardcases/round_N/."""
        folder.mkdir(parents=True, exist_ok=True)
        selection = folder / "selected_images.csv"
        selection.write_text("image_id,group_id,reason,score\n"
                             + "".join(f"{n},g,hard,0.9\n" for n in names), encoding="utf-8")
        new = [dict(cls=0, conf=0.9, x1=10.0, y1=10.0, x2=40.0, y2=30.0),
               dict(cls=3, conf=0.8, x1=50.0, y1=5.0, x2=60.0, y2=15.0)]
        files = {"main": {n: new for n in names}, "aux": {n: new for n in names},
                 "old": {n: old_boxes.get(n, new) for n in names}}
        for key, per_image in files.items():
            if key == skip:
                continue
            images = {n: dict(w=64, h=48, boxes=boxes, aux=[]) for n, boxes in per_image.items()}
            (folder / R.GIVEN_PREDICTIONS[key]).write_text(json.dumps({"model": f"{key}.pt", "images": images}),
                                                           encoding="utf-8")
        return selection

    def test_kaggle_predictions_skip_the_models_and_flag_model_changes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = self.make_dataset(root, rounds_released=1)
            old = {"pool_b.jpg": [dict(cls=2, conf=0.9, x1=10.0, y1=10.0, x2=40.0, y2=30.0),  # truck -> car
                                  dict(cls=5, conf=0.7, x1=0.0, y1=20.0, x2=8.0, y2=46.0)]}  # dropped
            selection = self.write_kaggle_round(root / "hard" / "round_1", ["pool_a.jpg", "pool_b.jpg"], old)

            def no_models(command, log):
                raise AssertionError("prelabel.py must not run when Kaggle predictions are given")

            output = self.run_round(root, dataset, "--round", "1", "--selection", str(selection), step=no_models)
            changes = {row["image_id"]: row for row in R.read_csv(output / "model_changes.csv")}
            self.assertEqual(changes["pool_a.jpg"]["changed"], "0")
            self.assertEqual((changes["pool_b.jpg"]["class_changed"], changes["pool_b.jpg"]["new_model_dropped"],
                              changes["pool_b.jpg"]["new_model_added"]), ("1", "1", "1"))
            qc = R.read_csv(output / "qc_candidates.csv")
            issues = {(row["image_id"], row["issue"]) for row in qc}
            self.assertTrue({("pool_b.jpg", "class_changed"), ("pool_b.jpg", "new_model_dropped"),
                             ("pool_b.jpg", "new_model_added")} <= issues)
            self.assertFalse(any(image == "pool_a.jpg" and issue.startswith(("class_changed", "new_model"))
                                 for image, issue in issues))
            summary = json.loads((output / "prelabel_run.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["model_changes"], {"images_changed": 1, "images_unchanged": 1})
            self.assertTrue(summary["source"].startswith("kaggle_round_predictions"))
            self.assertTrue((output / "labels" / "pool_a.txt").read_text(encoding="utf-8").startswith("0 "))

    def test_round0_uses_kaggle_predictions_without_old_model(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = self.make_dataset(root)
            names = ["seed_a.jpg", "seed_b.jpg", "seed_c.jpg"]
            folder = root / "artifacts" / "predictions" / "round_0"  # beside artifacts/prelabel/
            folder.mkdir(parents=True)
            box = [dict(cls=0, conf=0.9, x1=10.0, y1=10.0, x2=40.0, y2=30.0)]
            for key in ("main", "aux"):
                images = {n: dict(w=64, h=48, boxes=box, aux=[]) for n in names}
                (folder / R.GIVEN_PREDICTIONS[key]).write_text(json.dumps({"model": f"{key}.pt", "images": images}),
                                                               encoding="utf-8")

            def no_models(command, log):
                raise AssertionError("prelabel.py must not run when Kaggle predictions are given")

            output = self.run_round(root, dataset, "--round", "0", step=no_models)
            summary = json.loads((output / "prelabel_run.json").read_text(encoding="utf-8"))
            self.assertEqual((summary["images"], summary["predictions"]), (3, "kaggle"))
            self.assertNotIn("model_changes", summary)
            self.assertFalse((output / "model_changes.csv").exists())
            self.assertTrue((output / "labels" / "seed_b.txt").read_text(encoding="utf-8").startswith("0 "))

    def test_incomplete_kaggle_predictions_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = self.make_dataset(root, rounds_released=1)
            selection = self.write_kaggle_round(root / "hard" / "round_1", ["pool_a.jpg", "pool_b.jpg"], {},
                                                skip="old")
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                self.run_round(root, dataset, "--round", "1", "--selection", str(selection))
            # --run-models ignores them and runs the TV2 models as before
            output = self.run_round(root, dataset, "--round", "1", "--selection", str(selection), "--run-models")
            self.assertFalse((output / "model_changes.csv").exists())

    def test_wrong_image_bytes_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = self.make_dataset(root)
            Image.new("RGB", (64, 48), (1, 2, 3)).save(dataset / "train_seed" / "images" / "seed_a.jpg", "JPEG")
            with self.assertRaisesRegex(R.RoundError, "differs from TV1"):
                self.run_round(root, dataset, "--round", "0")
            self.assertFalse((root / "artifacts" / "prelabel" / "round_X").exists())


if __name__ == "__main__":
    unittest.main()
