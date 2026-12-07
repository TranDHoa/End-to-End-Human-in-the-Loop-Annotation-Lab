#!/usr/bin/env python3
"""Watch main for a new TV2 DVC pointer and import its YOLO package into CVAT."""
from __future__ import annotations

import argparse
import getpass
import json
import logging
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit
import zipfile
from typing import Any


POINTER = Path("artifacts/prelabel/round_0.dvc")
PACKAGE = Path("artifacts/prelabel/round_0/prelabeled_dataset.zip")
LABELS = Path("TV2_Prelabel/configs/cvat_labels.json")
REMOTE = "team_storage"
BRANCH = "main"
FORMAT_NAME = "Ultralytics YOLO Detection 1.0"
MAX_CVAT_UPLOAD_REQUEST_SIZE = 4 * 1024 * 1024
KEYRING_SERVICE = "TV3-CVAT-Prelabel-Importer"
KEYRING_USERNAME = "access-token"
TASK_NAME_PREFIX = "TV2 prelabel round_0"
DEFAULT_CVAT_URL = "http://localhost:8080"
LOCAL_CVAT_HOSTS = {"localhost", "127.0.0.1", "::1"}


class ImporterError(RuntimeError):
    pass


def cvat_host() -> str:
    value = os.environ.get("CVAT_URL", DEFAULT_CVAT_URL).strip()
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.hostname is None
        or parsed.hostname.lower() not in LOCAL_CVAT_HOSTS
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ImporterError(
            "Local-only mode requires CVAT_URL to use localhost, 127.0.0.1, or ::1."
        )
    return value.rstrip("/")


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def state_directory() -> Path:
    root = os.environ.get("LOCALAPPDATA")
    if root:
        return Path(root) / "TV3CvatImporter"
    return Path.home() / ".tv3-cvat-importer"


def configure_logging() -> logging.Logger:
    log_dir = state_directory()
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("tv3_cvat_importer")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        file_handler = logging.FileHandler(log_dir / "watcher.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        logger.addHandler(logging.StreamHandler())
    return logger


def run_command(args: list[str], cwd: Path) -> str:
    result = subprocess.run(
        args,
        cwd=cwd,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        raise ImporterError(
            f"Command failed ({result.returncode}): {subprocess.list2cmdline(args)}"
            + (f"\n{detail[-4000:]}" if detail else "")
        )
    return result.stdout.strip()


def parse_dvc_hash(pointer_text: str) -> str:
    match = re.search(
        r"(?m)^\s*-\s*md5:\s*([0-9a-f]{32})(?:\.dir)?\s*$",
        pointer_text,
    )
    if not match:
        raise ImporterError(f"Could not find a DVC md5 in {POINTER.as_posix()}")
    return match.group(1)


def synchronize_main(root: Path) -> str:
    branch = run_command(["git", "branch", "--show-current"], root)
    if branch != BRANCH:
        raise ImporterError(
            f"Watcher requires the repository on '{BRANCH}', currently on '{branch}'."
        )
    dirty = run_command(["git", "status", "--porcelain"], root)
    if dirty:
        raise ImporterError(
            "Repository has uncommitted changes; watcher skipped git pull to protect them."
        )

    run_command(["git", "fetch", "--quiet", "origin", BRANCH], root)
    run_command(["git", "pull", "--ff-only", "origin", BRANCH], root)
    pointer_path = root / POINTER
    if not pointer_path.is_file():
        raise ImporterError(f"Missing DVC pointer: {pointer_path}")
    return parse_dvc_hash(pointer_path.read_text(encoding="utf-8"))


def load_labels(path: Path) -> list[dict[str, Any]]:
    try:
        labels = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ImporterError(f"Could not read CVAT labels file {path}: {exc}") from exc
    if not isinstance(labels, list) or not labels:
        raise ImporterError(f"Expected a non-empty label list in {path}")
    if any(not isinstance(item, dict) or not item.get("name") for item in labels):
        raise ImporterError(f"Invalid label entry in {path}")
    return labels


def _safe_zip_path(value: str) -> PurePosixPath:
    normalized = value.replace("\\", "/")
    path = PurePosixPath(normalized)
    if (
        path.is_absolute()
        or re.match(r"^[a-zA-Z]:", normalized)
        or ".." in path.parts
        or not path.parts
    ):
        raise ImporterError(f"Unsafe path in dataset ZIP: {value}")
    return path


def validate_dataset_package(
    package_path: Path, label_config: list[dict[str, Any]]
) -> tuple[list[str], list[str]]:
    try:
        archive = zipfile.ZipFile(package_path)
    except (OSError, zipfile.BadZipFile) as exc:
        raise ImporterError(f"Could not open dataset ZIP {package_path}: {exc}") from exc

    with archive:
        members = set(archive.namelist())
        for member in members:
            if member.endswith("/"):
                continue
            _safe_zip_path(member)

        required = {"data.yaml", "train.txt"}
        missing = required - members
        if missing:
            raise ImporterError(f"Dataset ZIP is missing: {', '.join(sorted(missing))}")

        try:
            import yaml
        except ImportError as exc:
            raise ImporterError("PyYAML is required to validate data.yaml.") from exc
        try:
            data_config = yaml.safe_load(archive.read("data.yaml"))
        except yaml.YAMLError as exc:
            raise ImporterError(f"Could not parse data.yaml: {exc}") from exc

        names = data_config.get("names") if isinstance(data_config, dict) else None
        if isinstance(names, dict):
            try:
                class_names = [str(names[key]) for key in sorted(names, key=lambda x: int(x))]
            except (TypeError, ValueError) as exc:
                raise ImporterError("data.yaml names must use integer class IDs.") from exc
        elif isinstance(names, list):
            class_names = [str(name) for name in names]
        else:
            raise ImporterError("data.yaml must define class names as a list or ID mapping.")

        configured_names = [str(item["name"]) for item in label_config]
        if class_names != configured_names:
            raise ImporterError(
                "CVAT label order does not match data.yaml: "
                f"{configured_names!r} != {class_names!r}"
            )

        train_text = archive.read("train.txt").decode("utf-8")
        image_paths = [line.strip() for line in train_text.splitlines() if line.strip()]
        if not image_paths or len(image_paths) != len(set(image_paths)):
            raise ImporterError("train.txt must contain unique image paths.")

        for image_path in image_paths:
            safe_path = _safe_zip_path(image_path)
            if not image_path.startswith("images/train/") or image_path not in members:
                raise ImporterError(f"Image listed in train.txt is missing: {image_path}")
            label_path = f"labels/train/{safe_path.stem}.txt"
            if label_path not in members:
                raise ImporterError(f"Missing YOLO label for image: {image_path}")

    return image_paths, class_names


def extract_images(package_path: Path, image_paths: list[str], output_dir: Path) -> list[Path]:
    extracted: list[Path] = []
    with zipfile.ZipFile(package_path) as archive:
        for image_path in image_paths:
            safe_path = _safe_zip_path(image_path)
            destination = output_dir.joinpath(*safe_path.parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(image_path) as source, destination.open("wb") as target:
                shutil.copyfileobj(source, target)
            extracted.append(destination)
    return extracted


def get_access_token() -> str:
    try:
        import keyring
    except ImportError as exc:
        raise ImporterError(
            "Missing keyring dependency. Install project requirements first."
        ) from exc
    token = keyring.get_password(KEYRING_SERVICE, KEYRING_USERNAME)
    if not token:
        raise ImporterError(
            "CVAT token is not stored. Run this script with the 'configure-token' command."
        )
    return token


def configure_token() -> None:
    import keyring

    token = getpass.getpass("Paste your CVAT access token (input is hidden): ").strip()
    if not token:
        raise ImporterError("Token cannot be empty.")
    keyring.set_password(KEYRING_SERVICE, KEYRING_USERNAME, token)
    print("CVAT token saved in the OS credential store.")


def state_path() -> Path:
    return state_directory() / "state.json"


def read_last_hash() -> str | None:
    path = state_path()
    if not path.exists():
        return None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
        return state.get("last_uploaded_hash")
    except (OSError, json.JSONDecodeError) as exc:
        raise ImporterError(f"Cannot read watcher state {path}: {exc}") from exc


def write_last_hash(value: str) -> None:
    path = state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps({"last_uploaded_hash": value}, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def upload_task_data(client: Any, task: Any, image_files: list[Path]) -> None:
    try:
        from cvat_sdk.core.uploading import DataUploader
    except ImportError as exc:
        raise ImporterError(
            "Missing CVAT SDK upload support. Install project requirements first."
        ) from exc

    upload_url = client.api_map.make_endpoint_url(
        task.api.create_data_endpoint.path,
        kwsub={"id": task.id},
    )
    response = DataUploader(
        client,
        max_request_size=MAX_CVAT_UPLOAD_REQUEST_SIZE,
    ).upload_files(
        upload_url,
        image_files,
        image_quality=70,
        sorting_method="predefined",
    )
    try:
        result = json.loads(response.data)
    except (TypeError, ValueError) as exc:
        raise ImporterError("CVAT returned an invalid data-upload response.") from exc
    if not isinstance(result, dict) or not result.get("rq_id"):
        raise ImporterError("CVAT did not return a request ID for data processing.")

    client.wait_for_completion(
        result["rq_id"],
        status_check_period=client.config.status_check_period,
        log_prefix=f"Task {task.id} creation",
    )
    task.fetch()


def upload_to_cvat(
    package_path: Path,
    labels: list[dict[str, Any]],
    image_paths: list[str],
    class_names: list[str],
    dvc_hash: str,
    token: str,
    logger: logging.Logger,
) -> int:
    try:
        from cvat_sdk import make_client
        from cvat_sdk.api_client import models
    except ImportError as exc:
        raise ImporterError(
            "Missing CVAT SDK. Install project requirements first."
        ) from exc

    host = cvat_host()
    project_id_text = os.environ.get("CVAT_PROJECT_ID", "").strip()
    project_id = int(project_id_text) if project_id_text else None
    task_name = f"{TASK_NAME_PREFIX} {dvc_hash}"

    with tempfile.TemporaryDirectory(prefix="tv3-cvat-") as temp_name:
        image_files = extract_images(package_path, image_paths, Path(temp_name))
        with make_client(host, access_token=token) as client:
            existing = [
                task
                for task in client.tasks.list(search=task_name)
                if task.name == task_name
            ]
            if existing:
                raise ImporterError(
                    f"CVAT task '{task_name}' already exists (ID {existing[0].id}); "
                    "not creating a duplicate. Check that task before retrying."
                )

            if project_id is None:
                task_labels = [
                    models.PatchedLabelRequest(
                        name=label["name"],
                        color=label["color"],
                        type=label.get("type", "rectangle"),
                        attributes=label.get("attributes", []),
                    )
                    for label in labels
                ]
                spec = models.TaskWriteRequest(name=task_name, labels=task_labels)
            else:
                spec = models.TaskWriteRequest(name=task_name, project_id=project_id)
                project_labels = client.projects.retrieve(project_id).get_labels()
                project_names = [label.name for label in project_labels]
                if project_names != class_names:
                    raise ImporterError(
                        f"CVAT project #{project_id} label order {project_names!r} "
                        f"does not match the dataset {class_names!r}."
                    )

            task = client.tasks.create(spec=spec)
            upload_task_data(client, task, image_files)
            task.import_annotations(FORMAT_NAME, package_path)
    logger.info("Imported DVC package %s as CVAT task #%s.", dvc_hash[:8], task.id)
    return int(task.id)


def process_latest(root: Path, logger: logging.Logger) -> bool:
    cvat_host()
    token = get_access_token()
    dvc_hash = synchronize_main(root)
    last_hash = read_last_hash()
    package_path = root / PACKAGE
    if last_hash == dvc_hash and package_path.is_file():
        logger.info("No new TV2 pre-label package.")
        return False

    run_command(
        [
            sys.executable,
            "-m",
            "dvc",
            "pull",
            "-r",
            REMOTE,
            str(POINTER),
            "-j",
            "2",
        ],
        root,
    )
    if last_hash == dvc_hash:
        logger.info("Restored the local copy of the already-imported package.")
        return False

    labels = load_labels(root / LABELS)
    image_paths, class_names = validate_dataset_package(package_path, labels)
    logger.info("Validated %s images in %s.", len(image_paths), package_path)
    upload_to_cvat(
        package_path,
        labels,
        image_paths,
        class_names,
        dvc_hash,
        token,
        logger,
    )
    write_last_hash(dvc_hash)
    return True


def watch(interval: int, logger: logging.Logger) -> None:
    if interval < 15:
        raise ImporterError("Polling interval must be at least 15 seconds.")
    logger.info("Watching origin/%s for updates to %s.", BRANCH, POINTER)
    while True:
        try:
            process_latest(repo_root(), logger)
        except Exception:
            logger.exception("Pre-label import failed; will retry after the next poll.")
        time.sleep(interval)


def install_scheduled_task(logger: logging.Logger) -> None:
    if os.name != "nt":
        raise ImporterError("The scheduled watcher setup is supported on Windows only.")
    cvat_host()
    get_access_token()
    command = subprocess.list2cmdline(
        [sys.executable, str(Path(__file__).resolve()), "watch", "--interval", "60"]
    )
    result = subprocess.run(
        [
            "schtasks.exe",
            "/Create",
            "/SC",
            "ONLOGON",
            "/TN",
            "TV3 CVAT Prelabel Importer",
            "/TR",
            command,
            "/RL",
            "LIMITED",
            "/F",
        ],
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        raise ImporterError(f"Could not register Scheduled Task: {detail}")
    start_result = subprocess.run(
        ["schtasks.exe", "/Run", "/TN", "TV3 CVAT Prelabel Importer"],
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )
    if start_result.returncode:
        detail = (start_result.stderr or start_result.stdout).strip()
        raise ImporterError(
            "Scheduled Task was registered but could not be started now: "
            f"{detail}"
        )
    logger.info("Watcher started now and will also start when you sign in to Windows.")
    if result.stdout.strip():
        logger.info(result.stdout.strip())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("configure-token", help="Save a CVAT token in Windows Credential Manager.")
    once_parser = subparsers.add_parser("run-once", help="Pull and import the latest published package.")
    watch_parser = subparsers.add_parser("watch", help="Poll main and import each new DVC package.")
    watch_parser.add_argument("--interval", type=int, default=60, help="Poll interval in seconds.")
    subparsers.add_parser("install-task", help="Start the watcher at Windows sign-in.")

    args = parser.parse_args()
    logger = configure_logging()
    try:
        if args.command == "configure-token":
            configure_token()
        elif args.command == "run-once":
            process_latest(repo_root(), logger)
        elif args.command == "watch":
            watch(args.interval, logger)
        elif args.command == "install-task":
            install_scheduled_task(logger)
        return 0
    except Exception as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
