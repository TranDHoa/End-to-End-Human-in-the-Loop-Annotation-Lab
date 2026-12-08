"""TV3 QC export: accepted CVAT labels -> artifacts/qc/round_N for TV1's release (04_update_al_round.py)."""
from __future__ import annotations

import csv
import importlib.util
import json
import logging
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "TV3_CVAT_QC" / "scripts"))
sys.path.insert(0, str(PROJECT / "scripts"))

import auto_import_prelabel as A  # noqa: E402
from common import validate_yolo  # noqa: E402  (TV1's release check)

HAS_CVAT_SDK = importlib.util.find_spec("cvat_sdk") is not None
LOGGER = logging.getLogger("test_tv3_export")
LOGGER.addHandler(logging.NullHandler())
LOGGER.propagate = False
CLASSES = ["car", "bus"]


class Enum:
    def __init__(self, value: str) -> None:
        self.value = value


def write_export(path: Path, labels: dict[str, str], names: list[str] = CLASSES) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("data.yaml", "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
        archive.writestr("train.txt", "")
        for stem, text in labels.items():
            archive.writestr(f"labels/train/{stem}.txt", text)


class ParseAndCompareTest(unittest.TestCase):
    def test_parse_follows_tv1_release_rules(self) -> None:
        self.assertEqual(A.parse_yolo("1 0.5 0.5 0.2 0.2\n\n", 2, "x"), [(1, 0.5, 0.5, 0.2, 0.2)])
        for text, message in (("0 0.5 0.5 0.2", "expected"), ("2 0.5 0.5 0.2 0.2", "outside"),
                              ("0 0.95 0.5 0.2 0.2", "outside"), ("0 a 0.5 0.2 0.2", "invalid number"),
                              ("0 0.5 0.5 0.2 0.2\n0 0.5 0.5 0.2 0.2", "duplicate")):
            with self.assertRaisesRegex(A.ImporterError, message):
                A.parse_yolo(text, 2, "x")

    def test_compare_counts_what_people_changed(self) -> None:
        draft = [(0, 0.2, 0.2, 0.1, 0.1), (0, 0.5, 0.5, 0.2, 0.2), (0, 0.8, 0.8, 0.1, 0.1), (1, 0.2, 0.8, 0.1, 0.1)]
        final = [(0, 0.2, 0.2, 0.1, 0.1),          # unchanged
                 (0, 0.52, 0.5, 0.2, 0.2),         # moved a little: adjusted
                 (1, 0.8, 0.8, 0.1, 0.1),          # car -> bus: class_changed (draft class)
                 (1, 0.5, 0.1, 0.05, 0.05)]        # new box: added; draft bus at 0.2,0.8 removed
        events = sorted(A.compare_boxes(draft, final))
        self.assertEqual(events, sorted([("unchanged", 0), ("adjusted", 0), ("class_changed", 0),
                                         ("removed", 1), ("added", 1)]))
        self.assertEqual(A.compare_boxes([], []), [])


class BuildOutputTest(unittest.TestCase):
    def setUp(self) -> None:
        self.paths = [f"images/train/{n}.jpg" for n in ("a", "b", "c")]
        self.draft = {"a": "0 0.5 0.5 0.2 0.2\n", "b": "0 0.3 0.3 0.1 0.1\n", "c": ""}
        self.final = {"a": "0 0.5 0.5 0.2 0.2\n", "b": "1 0.3 0.3 0.1 0.1\r\n0 0.7 0.7 0.1 0.1\n"}  # c: no file

    def build(self, stage: Path, final: dict[str, str] | None = None, expected: int | None = 3) -> dict:
        return A.build_qc_output(stage, self.paths, CLASSES, self.draft, final or self.final, {"b.jpg"}, expected)

    def test_one_label_per_image_and_edit_statistics(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            stage = Path(temporary) / "round_0.building"
            summary = self.build(stage)
            labels = sorted(p.name for p in (stage / "labels").iterdir())
            self.assertEqual(labels, ["a.txt", "b.txt", "c.txt"])
            self.assertEqual((stage / "labels" / "c.txt").read_text(encoding="utf-8"), "")  # reviewed negative
            self.assertEqual((stage / "labels" / "b.txt").read_bytes(), b"1 0.3 0.3 0.1 0.1\n0 0.7 0.7 0.1 0.1\n")
            for label in (stage / "labels").iterdir():
                validate_yolo(label, num_classes=len(CLASSES))  # TV1 will accept every file
            with (stage / "selected.csv").open(newline="", encoding="utf-8") as stream:
                self.assertEqual([r["image_id"] for r in csv.DictReader(stream)], ["a.jpg", "b.jpg", "c.jpg"])
            with (stage / "qc_diff_by_image.csv").open(newline="", encoding="utf-8") as stream:
                rows = {r["image_id"]: r for r in csv.DictReader(stream)}
        self.assertEqual(summary["empty_images"], 1)
        self.assertEqual(summary["final_boxes_by_class"], {"car": 2, "bus": 1})
        self.assertEqual(summary["edits"], {"unchanged": 1, "adjusted": 0, "class_changed": 1,
                                            "removed": 0, "added": 1})
        self.assertEqual(summary["edits_by_class"]["car"]["class_changed"], 1)
        self.assertEqual(summary["machine_qc"]["flagged"], {"images": 1, "edited_images": 1, "edit_rate": 1.0})
        self.assertEqual(summary["machine_qc"]["unflagged"], {"images": 2, "edited_images": 0, "edit_rate": 0.0})
        self.assertEqual(rows["b.jpg"]["edited"], "True")
        self.assertEqual(rows["b.jpg"]["flagged_by_machine_qc"], "True")

    def test_refuses_what_tv1_would_reject_or_what_looks_lost(self) -> None:
        cases = (
            ({**self.final, "z": ""}, 3, "not in the round"),
            ({**self.final, "a": "0 0.99 0.5 0.2 0.2\n"}, 3, "outside the image"),
            (self.final, 4, "a label file may be missing"),
        )
        for final, expected, message in cases:
            with self.subTest(message=message), tempfile.TemporaryDirectory() as temporary:
                with self.assertRaisesRegex(A.ImporterError, message):
                    self.build(Path(temporary) / "stage", final, expected)

    def test_reads_cvat_export_zip(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            export = Path(temporary) / "export.zip"
            write_export(export, {"a": "0 0.5 0.5 0.2 0.2\n"})
            names, texts = A.read_export_labels(export)
        self.assertEqual((names, texts), (CLASSES, {"a": "0 0.5 0.5 0.2 0.2\n"}))


@unittest.skipUnless(HAS_CVAT_SDK, "cvat-sdk not installed")
class ExportRoundTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name) / "repo"
        prelabel = self.root / "artifacts" / "prelabel"
        (prelabel / "round_0").mkdir(parents=True)
        (prelabel / "round_0.dvc").write_text(f"outs:\n- md5: {'a' * 32}.dir\n  path: round_0\n", encoding="utf-8")
        with zipfile.ZipFile(prelabel / "round_0" / "prelabeled_dataset.zip", "w") as archive:
            archive.writestr("data.yaml", "names:\n  0: car\n  1: bus\n")
            archive.writestr("train.txt", "images/train/a.jpg\nimages/train/b.jpg\n")
            for name, text in (("a", "0 0.5 0.5 0.2 0.2\n"), ("b", "")):
                archive.writestr(f"images/train/{name}.jpg", b"jpg")
                archive.writestr(f"labels/train/{name}.txt", text)
        (prelabel / "round_0" / "qc_candidates.csv").write_text(
            "image_id,issue,severity,class,x1,y1,x2,y2,detail\na.jpg,issue,high,car,0,0,1,1,\n", encoding="utf-8")
        labels = self.root / A.LABELS
        labels.parent.mkdir(parents=True)
        labels.write_text(json.dumps([{"name": n, "color": "#000000"} for n in CLASSES]), encoding="utf-8")
        self.env = patch.dict(os.environ, {"LOCALAPPDATA": str(Path(self.temporary.name) / "appdata")})
        self.env.start()
        A.write_state({"version": 2, "rounds": {"0": {"hash": "a" * 32, "task_id": 5, "jobs": {}}}})

        self.client = MagicMock()
        self.client.get_server_version.return_value = "2.40.0"
        self.task = self.client.tasks.retrieve.return_value
        self.task.get_jobs.return_value = [SimpleNamespace(id=1, stage=Enum("acceptance"), state=Enum("completed"),
                                                           start_frame=0, stop_frame=1, assignee=None)]
        self.task.get_annotations.return_value = SimpleNamespace(
            tracks=[], shapes=[SimpleNamespace(type=Enum("rectangle"))] * 2)
        self.task.export_dataset.side_effect = lambda fmt, path, include_images: write_export(
            Path(path), {"a": "0 0.5 0.5 0.2 0.2\n", "b": "1 0.4 0.4 0.1 0.1\n"})

    def tearDown(self) -> None:
        self.env.stop()
        self.temporary.cleanup()

    def export(self, **kwargs) -> Path:
        with patch("cvat_sdk.make_client") as make_client, patch.object(A, "get_access_token", return_value="t"), \
                patch.dict(os.environ, {"CVAT_URL": "http://localhost:8080"}):
            make_client.return_value.__enter__.return_value = self.client
            return A.export_round(self.root, 0, kwargs.get("replace", False), False, LOGGER)

    def test_accepted_round_is_published_for_tv1(self) -> None:
        target = self.export()
        self.assertEqual(target, self.root / "artifacts" / "qc" / "round_0")
        self.assertEqual(sorted(p.name for p in (target / "labels").iterdir()), ["a.txt", "b.txt"])
        self.task.export_dataset.assert_called_once()
        self.assertFalse(self.task.export_dataset.call_args.kwargs["include_images"])
        report = json.loads((target / "qc_report.json").read_text(encoding="utf-8"))
        self.assertEqual((report["cvat_server_version"], report["prelabel_dvc_hash"]), ("2.40.0", "a" * 32))
        self.assertEqual(report["edits"]["added"], 1)
        self.assertEqual(report["machine_qc"]["unflagged"]["edited_images"], 1)  # b.jpg: machine missed it
        self.assertEqual(A.read_state()["rounds"]["0"]["exported"]["path"], "artifacts/qc/round_0")

        with self.assertRaisesRegex(A.ImporterError, "already exists"):
            self.export()
        self.export(replace=True)
        previous = [p.name for p in target.parent.iterdir() if p.name.startswith("round_0.previous-")]
        self.assertEqual(len(previous), 1)  # the old version is kept, not deleted

    def test_open_jobs_block_the_export(self) -> None:
        self.task.get_jobs.return_value = [SimpleNamespace(id=9, stage=Enum("validation"), state=Enum("new"),
                                                           start_frame=0, stop_frame=1, assignee=None)]
        with self.assertRaisesRegex(A.ImporterError, r"jobs still open: \[9\]"):
            self.export()
        self.assertFalse((self.root / "artifacts" / "qc").exists() and any((self.root / "artifacts" / "qc").iterdir()))
        self.task.export_dataset.assert_not_called()

    def test_rotated_boxes_block_the_export_and_are_named(self) -> None:
        """CVAT's YOLO export drops rotated boxes without a word (seen in the 10-image trial)."""
        self.task.get_annotations.return_value = SimpleNamespace(tracks=[], shapes=[
            SimpleNamespace(type=Enum("rectangle"), rotation=0.0, frame=0),
            SimpleNamespace(type=Enum("rectangle"), rotation=358.4, frame=1)])
        self.task.get_meta.return_value = SimpleNamespace(frames=[SimpleNamespace(name="b.jpg"),
                                                                  SimpleNamespace(name="a.jpg")])
        with self.assertRaisesRegex(A.ImporterError, r"1 rotated box.*a\.jpg \(job #1\)"):
            self.export()
        self.task.export_dataset.assert_not_called()

    def test_stale_task_is_not_exported(self) -> None:
        (self.root / "artifacts" / "prelabel" / "round_0.dvc").write_text(
            f"outs:\n- md5: {'b' * 32}.dir\n  path: round_0\n", encoding="utf-8")
        with self.assertRaisesRegex(A.ImporterError, "stale"):
            self.export()


if __name__ == "__main__":
    unittest.main()
