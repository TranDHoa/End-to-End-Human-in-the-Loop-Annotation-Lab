from __future__ import annotations

from pathlib import Path
import os
import sys
import tempfile
import unittest
import zipfile
from unittest.mock import Mock, patch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "TV3_CVAT_QC" / "scripts"))

from auto_import_prelabel import (  # noqa: E402
    ImporterError,
    cvat_host,
    parse_dvc_hash,
    upload_task_data,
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

    def test_cvat_accepts_a_host_name_that_resolves_only_to_loopback(self) -> None:
        answers = {"cvat.local": ["127.0.0.1", "::1"], "mixed.local": ["127.0.0.1", "192.168.1.5"]}
        fake = lambda host, port: [(None, None, None, "", (a, 0)) for a in answers[host]]
        with patch("socket.getaddrinfo", side_effect=fake):
            with patch.dict(os.environ, {"CVAT_URL": "http://cvat.local:5000"}):
                self.assertEqual(cvat_host(), "http://cvat.local:5000")
            with patch.dict(os.environ, {"CVAT_URL": "http://mixed.local:5000"}):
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

    def test_upload_task_data_uses_small_batches_and_waits_for_processing(self) -> None:
        client = Mock()
        client.config.status_check_period = 5
        client.api_map.make_endpoint_url.return_value = "http://localhost:8080/api/tasks/42/data/"
        task = Mock()
        task.id = 42
        task.api.create_data_endpoint.path = "/api/tasks/{id}/data"
        image_files = [Path("one.jpg"), Path("two.jpg")]
        uploader = Mock()
        uploader.upload_files.return_value.data = b'{"rq_id":"rq-42"}'

        with patch(
            "cvat_sdk.core.uploading.DataUploader", return_value=uploader
        ) as uploader_type:
            upload_task_data(client, task, image_files)

        uploader_type.assert_called_once_with(
            client, max_request_size=4 * 1024 * 1024
        )
        uploader.upload_files.assert_called_once_with(
            "http://localhost:8080/api/tasks/42/data/",
            image_files,
            image_quality=95,
            sorting_method="predefined",
        )
        client.wait_for_completion.assert_called_once_with(
            "rq-42",
            status_check_period=5,
            log_prefix="Task 42 creation",
        )
        task.fetch.assert_called_once_with()

    def test_upload_task_data_requires_cvat_request_id(self) -> None:
        client = Mock()
        task = Mock()
        task.id = 42
        task.api.create_data_endpoint.path = "/api/tasks/{id}/data"
        uploader = Mock()
        uploader.upload_files.return_value.data = b"{}"

        with patch("cvat_sdk.core.uploading.DataUploader", return_value=uploader):
            with self.assertRaises(ImporterError):
                upload_task_data(client, task, [Path("one.jpg")])

        client.wait_for_completion.assert_not_called()


if __name__ == "__main__":
    unittest.main()
