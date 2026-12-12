"""The demo: draft vs QC box matching (pipeline/demo/labels.py) and the read-only server (server.py)."""
from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "TV3_CVAT_QC" / "scripts"))

import auto_import_prelabel as tv3  # noqa: E402
from pipeline.demo import labels as L  # noqa: E402
from pipeline.demo.server import Run  # noqa: E402


class MatchTest(unittest.TestCase):
    def test_every_kind(self) -> None:
        draft = [(0, 0.20, 0.20, 0.10, 0.10),   # unchanged
                 (0, 0.50, 0.50, 0.20, 0.20),   # adjusted (moved a little)
                 (0, 0.80, 0.80, 0.10, 0.10),   # class_changed: car -> bus
                 (3, 0.10, 0.90, 0.05, 0.05)]   # removed
        final = [(0, 0.20, 0.20, 0.10, 0.10),
                 (0, 0.52, 0.51, 0.20, 0.20),
                 (1, 0.80, 0.80, 0.10, 0.10),
                 (5, 0.60, 0.20, 0.05, 0.15)]   # added
        matches = L.match_boxes(draft, final)
        self.assertEqual(L.count_kinds(matches),
                         {"unchanged": 1, "adjusted": 1, "class_changed": 1, "removed": 1, "added": 1})
        self.assertEqual(L.changed(L.count_kinds(matches)), 4)
        by_kind = {m["kind"]: m for m in matches}
        self.assertEqual((by_kind["removed"]["draft"], by_kind["removed"]["final"]), (3, None))
        self.assertEqual((by_kind["added"]["draft"], by_kind["added"]["final"]), (None, 3))
        self.assertEqual(by_kind["class_changed"]["cls"], 0)  # keyed by the draft class, as in the export

    def test_same_counts_as_the_tv3_export(self) -> None:
        rng = random.Random(7)

        def boxes(k: int) -> list:
            return [(rng.randrange(6), rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9),
                     rng.uniform(0.02, 0.3), rng.uniform(0.02, 0.3)) for _ in range(k)]

        for _ in range(200):
            draft = boxes(rng.randrange(0, 12))
            final = [(b[0] if rng.random() < 0.8 else rng.randrange(6), b[1] + rng.uniform(-0.02, 0.02), b[2],
                      b[3], b[4]) for b in draft if rng.random() < 0.8] + boxes(rng.randrange(0, 3))
            ours = L.count_kinds(L.match_boxes(draft, final))
            theirs = {k: 0 for k in tv3.EDIT_KINDS}
            for kind, _ in tv3.compare_boxes(draft, final):
                theirs[kind] += 1
            self.assertEqual(ours, theirs)

    def test_read_yolo_skips_blank_lines_and_missing_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.txt"
            path.write_text("0 0.5 0.5 0.1 0.2\n\n4 0.1 0.1 0.01 0.02\n", encoding="utf-8")
            self.assertEqual(L.read_yolo(path), [(0, 0.5, 0.5, 0.1, 0.2), (4, 0.1, 0.1, 0.01, 0.02)])
            self.assertEqual(L.read_yolo(Path(tmp) / "missing.txt"), [])

    def test_yolo_to_pixels(self) -> None:
        self.assertEqual(L.yolo_to_xyxy((0, 0.5, 0.5, 0.5, 0.5), 200, 100), (50.0, 25.0, 150.0, 75.0))


class ServerTest(unittest.TestCase):
    def make_run(self, tmp: str) -> Run:
        from PIL import Image

        root = Path(tmp)
        for folder in ("dataset/round_1/images", "dataset/test/images", "dataset/val/images",
                       "artifacts/prelabel/round_1/labels", "artifacts/qc/round_1/labels", "artifacts/hardcases/round_1"):
            (root / folder).mkdir(parents=True)
        Image.new("RGB", (200, 100)).save(root / "dataset/round_1/images/a.jpg")
        Image.new("RGB", (200, 100)).save(root / "dataset/test/images/secret.jpg")
        (root / "artifacts/prelabel/round_1/labels/a.txt").write_text("0 0.5 0.5 0.5 0.5\n3 0.1 0.1 0.05 0.05\n", encoding="utf-8")
        (root / "artifacts/qc/round_1/labels/a.txt").write_text("1 0.5 0.5 0.5 0.5\n", encoding="utf-8")
        (root / "artifacts/qc/round_1/qc_diff_by_image.csv").write_text(
            "image_id,flagged_by_machine_qc,draft_boxes,final_boxes,unchanged,adjusted,class_changed,removed,added,edited\n"
            "b.jpg,False,3,3,3,0,0,0,0,False\na.jpg,True,2,1,0,0,1,1,0,True\n", encoding="utf-8")
        (root / "artifacts/hardcases/round_1/predictions_main.json").write_text(json.dumps({"images": {"a.jpg": {
            "w": 200, "h": 100, "boxes": [{"cls": 0, "conf": 0.9, "x1": 1, "y1": 2, "x2": 11, "y2": 22},
                                          {"cls": 0, "conf": 0.1, "x1": 1, "y1": 2, "x2": 11, "y2": 22}]}}}),
            encoding="utf-8")
        return Run(root)

    def test_test_split_images_are_never_served(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = self.make_run(tmp)
            self.assertIsNotNone(run.image("a.jpg"))
            self.assertIsNone(run.image("secret.jpg"))
            self.assertIsNone(run.image("../test/images/secret.jpg"))

    def test_edit_gives_pixel_boxes_with_their_kind(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = self.make_run(tmp)
            self.assertEqual(run.edit_rounds(), [1])
            self.assertEqual([i["id"] for i in run.edits(1)["images"]], ["a.jpg", "b.jpg"])  # most edited first
            d = run.edit(1, "a.jpg")
            self.assertEqual((d["w"], d["h"]), (200, 100))
            self.assertEqual(sorted(b["kind"] for b in d["draft"]), ["class_changed", "removed"])
            self.assertEqual([(b["kind"], b["x"], b["y"], b["w"], b["h"]) for b in d["final"]],
                             [("class_changed", 50.0, 25.0, 100.0, 50.0)])

    def test_hard_boxes_drop_low_confidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = self.make_run(tmp).hard_boxes(1, "a.jpg")
            self.assertEqual(len(d["main"]), 1)
            self.assertEqual(d["aux"], [])
            self.assertEqual(d["main"][0]["w"], 10)


if __name__ == "__main__":
    unittest.main()
