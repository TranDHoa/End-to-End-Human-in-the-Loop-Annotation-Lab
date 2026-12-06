from __future__ import annotations

from pathlib import Path
import os
import sys
import tempfile
import unittest
import zipfile
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "TV3_CVAT_QC" / "scripts"))

from auto_import_prelabel import (  # noqa: E402
    ImporterError,
    cvat_host,
    parse_dvc_hash,
    validate_dataset_package,
)


class AutoImportPrelabelTest(unittest.TestCase):
    def test_parse_dvc_directory_hash(self) -> None:
        pointer = "outs:\n- md5: 7cbfe9af6584698f7b86b70bdfe82be0.dir\n  path: round_0\n"
        self.assertEqual(parse_dvc_hash(pointer), "7cbfe9af6584698f7b86b70bdfe82be0")

    def test_cvat_defaults_to_localhost(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(cvat_host(), "http://localhost:8080")

    def test_cvat_rejects_non_local_hosts(self) -> None:
        with patch.dict(os.environ, {"CVAT_URL": "https://app.cvat.ai"}):
            with self.assertRaises(ImporterError):
                cvat_host()

    def test_validate_dataset_and_class_order(self) -> None:
        labels = [{"name": "car", "color": "#2ecc40", "type": "rectangle", "attributes": []}]
        with tempfile.TemporaryDirectory() as temp_dir:
            package = Path(temp_dir) / "dataset.zip"
            with zipfile.ZipFile(package, "w") as archive:
                archive.writestr("data.yaml", "path: .\ntrain: train.txt\nnames:\n  0: car\n")
                archive.writestr("train.txt", "images/train/car.jpg\n")
                archive.writestr("images/train/car.jpg", b"fake image bytes")
                archive.writestr("labels/train/car.txt", "")
            paths, classes = validate_dataset_package(package, labels)
        self.assertEqual(paths, ["images/train/car.jpg"])
        self.assertEqual(classes, ["car"])

    def test_reject_unsafe_training_path(self) -> None:
        labels = [{"name": "car", "color": "#2ecc40", "type": "rectangle", "attributes": []}]
        with tempfile.TemporaryDirectory() as temp_dir:
            package = Path(temp_dir) / "dataset.zip"
            with zipfile.ZipFile(package, "w") as archive:
                archive.writestr("data.yaml", "path: .\ntrain: train.txt\nnames:\n  0: car\n")
                archive.writestr("train.txt", "../car.jpg\n")
            with self.assertRaises(ImporterError):
                validate_dataset_package(package, labels)


if __name__ == "__main__":
    unittest.main()
