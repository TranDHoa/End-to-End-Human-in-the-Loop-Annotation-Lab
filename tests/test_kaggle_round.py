"""Local side of the Kaggle round (pipeline/kaggle_round.py); nothing is sent to Kaggle."""
from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from pipeline import hard_cases as H  # noqa: E402
from pipeline import kaggle_round as R  # noqa: E402
from TV4_Training.scripts.run_kaggle_round import CODE_FILES  # noqa: E402
from TV4_Training.scripts.run_round import HANDOFF_FILES  # noqa: E402

MANIFEST_FIELDS = ["image_id", "group_id", "active_split", "label_status", "image_path",
                   "timeofday", "weather", "scene"]


def write_manifest(path: Path, n: int, labeled: set[int] = frozenset()) -> None:
    rows = [{"image_id": f"{i:04d}.jpg", "group_id": f"g{i}", "active_split": "train" if i in labeled else "pool",
             "label_status": "reviewed" if i in labeled else "unlabeled", "image_path": f"pool/images/{i:04d}.jpg",
             "timeofday": "daytime", "weather": "clear", "scene": "highway"} for i in range(n)]
    H.write_csv(path, rows, MANIFEST_FIELDS)


class KaggleRoundTest(unittest.TestCase):
    def test_kernel_config_round_zero_uses_pretrained_and_coco_old_model(self) -> None:
        cfg = R.load_config()
        k = R.kernel_config(0, cfg, has_previous=False)
        self.assertEqual(k["weights"], {"main": "yolo26n.pt", "aux": "rtdetr-l.pt", "old": "yolo26n.pt"})
        self.assertTrue(k["old_model"]["coco"])
        self.assertEqual(k["epochs"], cfg["training"]["epochs_first"])
        self.assertEqual(k["selection"]["budget"], 1000)
        later = R.kernel_config(3, cfg, has_previous=True)
        self.assertEqual(later["weights"]["old"], later["weights"]["main"])
        self.assertFalse(later["old_model"]["coco"])
        self.assertEqual(later["epochs"], cfg["training"]["epochs_next"])
        self.assertLess(later["batch"]["rtdetr_l"], later["batch"]["yolo26n"])

    def test_shards_are_frozen_after_the_first_round(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cfg = {"pool": {"shard_size": 10, "seed": 1}}
            write_manifest(tmp / "m.csv", 40)
            first = R.ensure_shards(tmp / "m.csv", cfg, tmp / "shards.csv")
            write_manifest(tmp / "m.csv", 40, labeled=set(range(15)))  # later: images left the pool
            again = R.ensure_shards(tmp / "m.csv", cfg, tmp / "shards.csv")
            self.assertEqual(first, again)
            self.assertEqual([R.next_shard(n, first) for n in range(6)], [0, 1, 2, 3, 0, 1])
            open_rows = H.shard_candidates(tmp / "shards.csv", 0, tmp / "m.csv")
            self.assertTrue(all(int(r["image_id"][:4]) >= 15 for r in open_rows))

    def test_missing_pool_images_ask_for_dvc_pull(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write_manifest(tmp / "m.csv", 3)
            (tmp / "root" / "pool" / "images").mkdir(parents=True)
            (tmp / "root" / "pool" / "images" / "0000.jpg").write_bytes(b"x")
            cands = [{"image_id": f"{i:04d}.jpg"} for i in range(3)]
            with self.assertRaisesRegex(FileNotFoundError, "dvc pull"):
                R.add_shard(tmp / "stage", tmp / "root", tmp / "m.csv", cands)

    def test_previous_round_needs_both_models(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp)
            self.assertIsNone(R.previous_models(0, models))
            for name in ("round_1", "round_1_aux"):
                (models / name).mkdir()
                for f in ("best.pt", "metrics.json"):
                    (models / name / f).write_text("x")
            self.assertEqual(R.previous_models(2, models), (models / "round_1", models / "round_1_aux"))
            (models / "round_1_aux" / "best.pt").unlink()
            with self.assertRaises(FileNotFoundError):
                R.previous_models(2, models)

    def test_uploaded_code_imports_on_its_own(self) -> None:
        """Every module the kernel imports is in training_code/ (TV4's files + the pipeline's)."""
        with tempfile.TemporaryDirectory() as tmp:
            code = Path(tmp) / "training_code"
            for relative in CODE_FILES:
                (code / relative).parent.mkdir(parents=True, exist_ok=True)
                (code / relative).write_bytes((PROJECT / relative).read_bytes())
            R.add_code(Path(tmp))
            probe = ("import sys; sys.path[:0] = [sys.argv[1], sys.argv[1] + '/TV2_Prelabel/scripts']; "
                     "from pipeline import kernel_round; import prelabel; "
                     "import TV4_Training.scripts.run_round as r; "
                     "assert r.__file__.startswith(sys.argv[1]), r.__file__; print('ok')")
            result = subprocess.run([sys.executable, "-c", probe, str(code)], cwd=tmp,
                                    capture_output=True, text=True)
            self.assertEqual(result.stdout.strip(), "ok", result.stderr)

    def test_kernel_stub_is_valid_python(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            R.build_kernel(Path(tmp), "me/data", "me/kern", 2, "NvidiaTeslaT4")
            source = (Path(tmp) / "kernel_round_stub.py").read_text(encoding="utf-8")
            ast.parse(source)
            self.assertIn("ultralytics==", source)
            meta = (Path(tmp) / "kernel-metadata.json").read_text(encoding="utf-8")
            self.assertIn('"enable_internet": "true"', meta)
            self.assertIn('"dataset_sources": [\n    "me/data"', meta)

    def test_round_zero_prelabel_upload_has_seed_images_and_tv2_settings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            rows = [{"image_id": f"s{i}.jpg", "group_id": f"g{i}", "active_split": "train_seed",
                     "label_status": "unlabeled", "image_path": f"train_seed/images/s{i}.jpg",
                     "timeofday": "daytime", "weather": "clear", "scene": "highway"} for i in range(3)]
            rows.append({**rows[0], "image_id": "p.jpg", "active_split": "pool", "image_path": "pool/images/p.jpg"})
            H.write_csv(tmp / "m.csv", rows, MANIFEST_FIELDS)
            (tmp / "root" / "train_seed" / "images").mkdir(parents=True)
            for i in range(3):
                (tmp / "root" / "train_seed" / "images" / f"s{i}.jpg").write_bytes(b"jpg")
            kcfg = R.build_prelabel_upload(tmp / "up", "me/data", tmp / "root", tmp / "m.csv")
            self.assertEqual(sorted(p.name for p in (tmp / "up" / "images").iterdir()), ["s0.jpg", "s1.jpg", "s2.jpg"])
            tv2 = R.yaml.safe_load(R.TV2_CONFIG.read_text(encoding="utf-8"))
            self.assertEqual((kcfg["mode"], kcfg["images"], kcfg["models"], kcfg["imgsz"], kcfg["conf_raw"]),
                             ("prelabel", 3, tv2["models"], tv2["imgsz"], tv2["conf_raw"]))
            self.assertTrue((tmp / "up" / "training_code" / "TV2_Prelabel" / "scripts" / "prelabel.py").is_file())

            out = tmp / "download" / "artifacts" / "predictions" / "round_0"
            out.mkdir(parents=True)
            for f in ("predictions_main.json", "predictions_aux.json", "kernel_round.json"):
                (out / f).write_text("{}")
            R.install_predictions(tmp / "download", tmp / "project" / "round_0")
            self.assertTrue((tmp / "project" / "round_0" / "predictions_aux.json").is_file())

    def test_prelabel_mode_is_round_zero_only(self) -> None:
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            R.parse_args(["--round", "1", "--prelabel-round0", "--kaggle-dataset", "a/b", "--kaggle-kernel", "a/c"])

    def test_final_test_upload_has_test_split_model_and_metric_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data, model, stage = tmp / "dataset", tmp / "models" / "round_2", tmp / "stage"
            for sub, ext in (("images", "jpg"), ("labels", "txt")):
                (data / "test" / sub).mkdir(parents=True)
                for i in range(3):
                    (data / "test" / sub / f"t{i}.{ext}").write_text("x")
            model.mkdir(parents=True)
            (model / "best.pt").write_bytes(b"w")
            (model / "metrics.json").write_text('{"map50_95": 0.3}')
            stage.mkdir()
            cfg = R.load_config()
            kcfg = R.build_final_test_upload(stage, "me/data", data, PROJECT / "config" / "classes.json", model, 2, cfg)
            self.assertEqual((kcfg["mode"], kcfg["round"], kcfg["images"], kcfg["val_map50_95"]),
                             ("final_test", 2, 3, 0.3))
            self.assertEqual(len(kcfg["names"]), 6)
            self.assertTrue((stage / "weights" / "main.pt").is_file())
            self.assertEqual(len(list((stage / "test" / "labels").iterdir())), 3)
            for relative in R.FINAL_TEST_CODE + R.PIPELINE_CODE:
                self.assertTrue((stage / "training_code" / relative).is_file(), relative)
            self.assertFalse((stage / "pool_shard").exists())

            (data / "test" / "labels" / "t1.txt").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "no label file"):
                R.build_final_test_upload(tmp / "stage2", "me/data", data, PROJECT / "config" / "classes.json",
                                          model, 2, cfg)

    @staticmethod
    def packages(models: Path, maps: dict[int, float], aux_maps: dict[int, float] | None = None) -> None:
        for suffix, values in (("", maps), ("_aux", aux_maps or maps)):
            for r, value in values.items():
                (models / f"round_{r}{suffix}").mkdir(parents=True)
                (models / f"round_{r}{suffix}" / "best.pt").write_text(f"{r}{suffix}")
                (models / f"round_{r}{suffix}" / "metrics.json").write_text(json.dumps({"map50_95": value}))

    def test_next_round_starts_from_the_best_val_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp)
            self.packages(models, {0: 0.1, 1: 0.3, 2: 0.25, 3: 0.27}, {0: 0.1, 1: 0.2, 2: 0.2, 3: 0.4})
            cfg = {"training": {"init_from": "best"}}
            self.assertEqual(R.start_weights(4, models, cfg), {"main": 1, "aux": 3})  # each model its own best
            self.assertEqual(R.start_weights(3, models, cfg), {"main": 1, "aux": 2})  # tie -> later round
            self.assertEqual(R.start_weights(4, models, {"training": {"init_from": "previous"}}),
                             {"main": 3, "aux": 3})
            with self.assertRaisesRegex(ValueError, "init_from"):
                R.start_weights(4, models, {"training": {"init_from": "last"}})
            stage = models / "stage"
            stage.mkdir()
            R.add_start_weights(stage, 4, models, cfg)
            self.assertEqual((stage / "weights" / "main.pt").read_text(), "1")
            self.assertEqual((stage / "weights" / "aux.pt").read_text(), "3_aux")

    def test_mine_only_uploads_the_trained_round_and_the_next_shard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            manifest = tmp / "dataset" / "metadata" / "data_manifest.csv"
            manifest.parent.mkdir(parents=True)
            write_manifest(manifest, 40)
            (tmp / "dataset" / "pool" / "images").mkdir(parents=True)
            for i in range(40):
                (tmp / "dataset" / "pool" / "images" / f"{i:04d}.jpg").write_bytes(b"")
            models = tmp / "models"
            self.packages(models, {0: 0.2, 1: 0.1, 2: 0.15})
            cfg = R.load_config()
            cfg["pool"]["shard_size"] = 20
            stage = tmp / "stage"
            stage.mkdir()
            kcfg = R.build_mine_upload(stage, 2, "me/data", tmp / "dataset", manifest, cfg, models,
                                       tmp / "shards.csv")
            self.assertTrue(kcfg["trained"] and kcfg["mine"])
            self.assertEqual((stage / "trained" / "main" / "best.pt").read_text(), "2")
            self.assertEqual((stage / "weights" / "main.pt").read_text(), "0")  # what round 2 started from
            self.assertEqual(kcfg["start_from_round"], {"main": 0, "aux": 0})
            self.assertEqual(len(list((stage / "pool_shard" / "images").iterdir())), 20)
            self.assertFalse((stage / "round_0").exists())  # no training data: nothing is trained

    def test_last_round_installs_no_hardcases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            out = tmp / "download" / "artifacts"
            for name in ("round_4", "round_4_aux"):
                (out / "models" / name).mkdir(parents=True)
                for f in HANDOFF_FILES:
                    (out / "models" / name / f).write_text(name)
            installed = R.install_outputs(tmp / "download", 4, tmp / "project", mine=False)
            self.assertEqual(set(installed), {"main", "aux"})
            self.assertFalse((tmp / "project" / "artifacts" / "hardcases").exists())

    def test_outputs_install_through_staging(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            out = tmp / "download" / "artifacts"
            for name in ("round_1", "round_1_aux"):
                for f in HANDOFF_FILES:
                    (out / "models" / name).mkdir(parents=True, exist_ok=True)
                    (out / "models" / name / f).write_text(name)
            hard = out / "hardcases" / "round_2"
            hard.mkdir(parents=True)
            for f in ("selected_images.csv", "mining_report.json", "predictions_old.json"):
                (hard / f).write_text("x")
            (out / "kernel_round.json").write_text("{}")
            project = tmp / "project"
            installed = R.install_outputs(tmp / "download", 1, project)
            self.assertEqual((installed["aux"] / "best.pt").read_text(), "round_1_aux")
            self.assertTrue((installed["hardcases"] / "kernel_round.json").is_file())
            with self.assertRaises(FileExistsError):
                R.install_hardcases(tmp / "download", installed["hardcases"])


if __name__ == "__main__":
    unittest.main()
