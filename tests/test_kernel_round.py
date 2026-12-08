"""The Kaggle round (pipeline/kernel_round.py) with training and prediction faked, so it runs on CPU."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from pipeline import hard_cases as H  # noqa: E402
from pipeline import kernel_round as K  # noqa: E402


def make_input(root: Path, n: int = 60, round_number: int = 0) -> dict:
    rows = [{"image_id": f"{i:05d}.jpg", "group_id": f"g{i}", "shard": "0",
             "timeofday": ["daytime", "night"][i % 2], "weather": "clear", "scene": "city street"}
            for i in range(n)]
    H.write_csv(root / "pool_shard" / "candidates.csv", rows, list(rows[0]))
    (root / "pool_shard" / "images").mkdir(parents=True)
    for r in rows:
        (root / "pool_shard" / "images" / r["image_id"]).write_bytes(b"")
    weights = {"main": "yolo26n.pt", "aux": "rtdetr-l.pt", "old": "yolo26n.pt"}
    if round_number:
        (root / "weights").mkdir()
        for key in ("main", "aux", "old"):
            (root / "weights" / f"{key}.pt").write_bytes(b"w")
            weights[key] = f"weights/{key}.pt"
    return {"round": round_number, "main_model": "yolo26n", "aux_model": "rtdetr_l", "epochs": 1,
            "imgsz": 64, "batch": {"yolo26n": 2, "rtdetr_l": 2}, "device": "cpu", "weights": weights,
            "old_model": {"coco": round_number == 0},
            "selection": {**H.DEFAULTS, "budget": 20}}


class Fakes:
    def __init__(self) -> None:
        self.trained: list[tuple] = []
        self.predicted: list[tuple] = []

    def train(self, input_root, output, n, model, weights, previous, cfg):
        self.trained.append((model, weights, previous))
        output.mkdir(parents=True)
        (output / "best.pt").write_bytes(model.encode())
        (output / "metrics.json").write_text("{}", encoding="utf-8")
        return {}

    def predict(self, weights, kind, files, imgsz, device, coco):
        self.predicted.append((Path(weights).name if weights.endswith(".pt") else weights, kind, len(files), coco))
        images = {}
        for p in files:
            h = int(hashlib.md5((p.name + kind).encode()).hexdigest(), 16)
            boxes = [{"cls": h % 6, "conf": 0.3 + (h % 60) / 100, "x1": 10.0, "y1": 10.0, "x2": 50.0, "y2": 50.0}]
            if h % 3 == 0:
                boxes.append({"cls": 1, "conf": 0.9, "x1": 100.0, "y1": 100.0, "x2": 140.0, "y2": 160.0})
            images[p.name] = {"w": 1280, "h": 720, "boxes": boxes, "aux": []}
        return {"model": weights, "images": images}


class KernelRoundTest(unittest.TestCase):
    def test_round_zero_trains_both_mines_and_runs_pretrained_old_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            inp, out = Path(tmp) / "in", Path(tmp) / "out"
            cfg = make_input(inp)
            fakes = Fakes()
            receipt = K.run_round(inp, out, cfg, fakes.train, fakes.predict)

            self.assertEqual([t[:2] for t in fakes.trained], [("yolo26n", "yolo26n.pt"), ("rtdetr_l", "rtdetr-l.pt")])
            self.assertEqual(fakes.predicted, [("best.pt", "yolo", 60, False), ("best.pt", "rtdetr", 60, False),
                                               ("yolo26n.pt", "yolo", 20, True)])
            hard = out / "artifacts" / "hardcases" / "round_1"
            selected = H.read_csv(hard / "selected_images.csv")
            self.assertEqual(len(selected), 20)
            chosen = {r["image_id"] for r in selected}
            for name in ("predictions_main.json", "predictions_aux.json", "predictions_old.json"):
                images = json.loads((hard / name).read_text(encoding="utf-8"))["images"]
                self.assertEqual(set(images), chosen, name)
            self.assertEqual(receipt["mining"]["control_random"], 2)
            self.assertTrue((out / "artifacts" / "kernel_round.json").is_file())
            self.assertFalse(any(p.name.endswith(".building") for p in hard.parent.iterdir()))

    def test_later_round_continues_from_uploaded_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            inp, out = Path(tmp) / "in", Path(tmp) / "out"
            cfg = make_input(inp, round_number=2)
            (inp / "previous_metrics.json").write_text("{}", encoding="utf-8")
            fakes = Fakes()
            K.run_round(inp, out, cfg, fakes.train, fakes.predict)
            main, aux = fakes.trained
            self.assertEqual(Path(main[1]).name, "main.pt")
            self.assertEqual(Path(aux[1]).name, "aux.pt")
            self.assertEqual(main[2], inp / "previous_metrics.json")
            self.assertIsNone(aux[2])  # no aux metrics uploaded: TV4 then skips the comparison
            self.assertEqual(fakes.predicted[-1], ("old.pt", "yolo", 20, False))
            self.assertTrue((out / "artifacts" / "models" / "round_2_aux" / "best.pt").is_file())
            self.assertTrue((out / "artifacts" / "hardcases" / "round_3" / "selected_images.csv").is_file())

    def test_drafts_are_drawn_again_at_tv2s_size_for_the_chosen_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            inp, out = Path(tmp) / "in", Path(tmp) / "out"
            cfg = {**make_input(inp), "draft_imgsz": 128}
            fakes = Fakes()
            K.run_round(inp, out, cfg, fakes.train, fakes.predict)
            self.assertEqual([(p[1], p[2]) for p in fakes.predicted],
                             [("yolo", 60), ("rtdetr", 60), ("yolo", 20), ("rtdetr", 20), ("yolo", 20)])

    def test_last_round_trains_both_and_mines_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            inp, out = Path(tmp) / "in", Path(tmp) / "out"
            cfg = {**make_input(inp, round_number=4), "mine": False}
            fakes = Fakes()
            K.run_round(inp, out, cfg, fakes.train, fakes.predict)
            self.assertEqual((len(fakes.trained), fakes.predicted), (2, []))
            self.assertFalse((out / "artifacts" / "hardcases").exists())
            self.assertTrue((out / "artifacts" / "kernel_round.json").is_file())

    def test_continued_round_uses_the_uploaded_packages_and_only_mines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            inp, out = Path(tmp) / "in", Path(tmp) / "out"
            cfg = {**make_input(inp, round_number=4), "trained": True}
            for key in ("main", "aux"):
                (inp / "trained" / key).mkdir(parents=True)
                (inp / "trained" / key / "best.pt").write_bytes(key.encode())
                (inp / "trained" / key / "metrics.json").write_text("{}", encoding="utf-8")
            fakes = Fakes()
            K.run_round(inp, out, cfg, fakes.train, fakes.predict)
            self.assertEqual(fakes.trained, [])
            self.assertEqual([p[1] for p in fakes.predicted], ["yolo", "rtdetr", "yolo"])
            self.assertTrue((out / "artifacts" / "hardcases" / "round_5" / "selected_images.csv").is_file())

    def test_final_test_scores_the_uploaded_model_on_the_test_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            inp, out = Path(tmp) / "in", Path(tmp) / "out"
            (inp / "test" / "images").mkdir(parents=True)
            for i in range(3):
                (inp / "test" / "images" / f"t{i}.jpg").write_bytes(b"")
            cfg = {"mode": "final_test", "round": 2, "main_model": "yolo26n", "images": 3, "names": ["car"],
                   "imgsz": 64, "batch": 2, "device": "cpu", "val_map50_95": 0.3}
            seen = []

            def fake_test(weights, images, names, imgsz, batch, device, work):
                seen.append((Path(weights).as_posix().split("/")[-2:], images.name, names))
                return {"map50": 0.5, "map50_95": 0.28}

            receipt = K.run_final_test(inp, out, cfg, fake_test)
            self.assertEqual(seen, [(["weights", "main.pt"], "images", ["car"])])
            saved = json.loads((out / "artifacts" / "final_test" / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual((saved["split"], saved["round"], saved["map50_95"], saved["val_map50_95"]),
                             ("test", 2, 0.28, 0.3))
            self.assertEqual(receipt["images"], 3)
            with self.assertRaisesRegex(FileNotFoundError, "expects 4"):
                K.run_final_test(inp, Path(tmp) / "out2", {**cfg, "images": 4}, fake_test)

    def test_resume_skips_finished_steps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            inp, out = Path(tmp) / "in", Path(tmp) / "out"
            cfg = make_input(inp)
            K.run_round(inp, out, cfg, Fakes().train, Fakes().predict)
            again = Fakes()
            K.run_round(inp, out, cfg, again.train, again.predict)
            self.assertEqual((again.trained, again.predicted), ([], []))

    def test_missing_shard_image_fails_before_prediction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            inp, out = Path(tmp) / "in", Path(tmp) / "out"
            cfg = make_input(inp)
            (inp / "pool_shard" / "images" / "00003.jpg").unlink()
            fakes = Fakes()
            with self.assertRaises(FileNotFoundError):
                K.run_round(inp, out, cfg, fakes.train, fakes.predict)
            self.assertEqual(fakes.predicted, [])

    def test_round_zero_prelabel_runs_tv2_models_on_the_seed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            inp, out = Path(tmp) / "in", Path(tmp) / "out"
            (inp / "images").mkdir(parents=True)
            for i in range(5):
                (inp / "images" / f"s{i}.jpg").write_bytes(b"")
            cfg = {"mode": "prelabel", "round": 0, "images": 5, "models": ["yolo26n.pt", "rtdetr-l.pt"],
                   "imgsz": 1280, "conf_raw": 0.05, "device": "0"}
            calls = []

            def fake_model(weights, files, out_json, imgsz, conf_raw, device):
                calls.append((weights, len(files), imgsz, conf_raw))
                out_json.write_text(json.dumps({"model": weights, "imgsz": imgsz, "conf_raw": conf_raw, "images": {
                    p.name: {"w": 1280, "h": 720, "boxes": [], "aux": []} for p in files}}), encoding="utf-8")

            K.run_prelabel(inp, out, cfg, fake_model)
            self.assertEqual(calls, [("yolo26n.pt", 5, 1280, 0.05), ("rtdetr-l.pt", 5, 1280, 0.05)])
            target = out / "artifacts" / "predictions" / "round_0"
            self.assertTrue((target / "predictions_main.json").is_file())
            self.assertTrue((target / "predictions_aux.json").is_file())
            self.assertFalse(target.with_name("round_0.building").exists())

            (inp / "images" / "s0.jpg").unlink()  # upload incomplete: refuse instead of a partial round
            with self.assertRaises(FileNotFoundError):
                K.run_prelabel(inp, Path(tmp) / "out2", cfg, fake_model)

    def test_trained_boxes_keep_project_ids_and_pretrained_are_mapped(self) -> None:
        dets = [(2, 0.9, -5.0, 10.0, 50.0, 60.0), (0, 0.5, 10.0, 10.0, 10.5, 30.0)]
        boxes, _ = K.to_project_boxes(dets, 100, 100, coco=False)
        self.assertEqual([(b["cls"], b["x1"]) for b in boxes], [(2, 0.0)])  # clipped; sub-pixel box dropped
        boxes, _ = K.to_project_boxes([(2, 0.9, 0.0, 0.0, 50.0, 50.0), (9, 0.8, 0.0, 0.0, 20.0, 20.0)], 100, 100, coco=True)
        self.assertEqual([b["cls"] for b in boxes], [0, 4])  # COCO car -> 0, traffic light -> 4


if __name__ == "__main__":
    unittest.main()
