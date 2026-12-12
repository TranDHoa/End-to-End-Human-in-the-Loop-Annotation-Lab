#!/usr/bin/env python3
"""Watch main for TV2 pre-label rounds, import each into CVAT, and route QC work.

For every artifacts/prelabel/round_N.dvc on main whose hash has not been imported yet:
  1. dvc pull the round and validate its YOLO package;
  2. order images by TV2's qc_candidates.csv (high, then medium, then low severity first),
     so the first jobs hold the images most likely to need fixes;
  3. create one CVAT task split into jobs of `segment_size` images, put every auto-QC
     finding on its image as a CVAT issue (so the reviewer sees where to look), and give
     each job a reviewer (fixes the draft) and a different QC person (checks the fix).

Flow per job (moved along on every poll):
  machine QC (TV2 auto_qc) -> REVIEW: fix the draft (CVAT stage annotation)
  -> QC: check (stage validation) -> OK: acceptance
                                  -> not OK: back to the same reviewer, then QC again.
`status` writes per-job and per-person statistics for each round.
`export --round N` (run by the lead once every job is accepted) writes artifacts/qc/round_N:
labels/ (one .txt per image, empty = reviewed negative), selected.csv, qc_report.json and
qc_diff_by_image.csv (draft vs. accepted labels), ready for TV1's 04_update_al_round.py.

Team, job size and image quality: TV3_CVAT_QC/configs/qc_team.yaml.
"""
from __future__ import annotations

import argparse
import csv
import getpass
import ipaddress
import json
import logging
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit
import zipfile
from typing import Any, Callable


PRELABEL_DIR = Path("artifacts/prelabel")
POINTER_PATTERN = re.compile(r"^round_(\d+)\.dvc$")
PACKAGE_NAME = "prelabeled_dataset.zip"
QC_CANDIDATES_NAME = "qc_candidates.csv"
LABELS = Path("TV2_Prelabel/configs/cvat_labels.json")
TEAM_CONFIG = Path("TV3_CVAT_QC/configs/qc_team.yaml")
REMOTE = "team_storage"
BRANCH = "main"
FORMAT_NAME = "Ultralytics YOLO Detection 1.0"
MAX_CVAT_UPLOAD_REQUEST_SIZE = 4 * 1024 * 1024
DEFAULT_IMAGE_QUALITY = 95  # small signs/lights must stay legible for QC
DEFAULT_SEGMENT_SIZE = 50
KEYRING_SERVICE = "TV3-CVAT-Prelabel-Importer"
KEYRING_USERNAME = "access-token"
TASK_NAME_PREFIX = "TV2 prelabel"
DEFAULT_CVAT_URL = "http://localhost:8080"
LOCAL_CVAT_HOSTS = {"localhost", "127.0.0.1", "::1"}
SEVERITY_RANK = {"high": 0, "medium": 1, "low": 2}
NO_ISSUE_RANK = len(SEVERITY_RANK)
AUTO_QC_PREFIX = "[auto-QC"
# Machine check on reviewed boxes (guideline v2, TV3_CVAT_QC/guideline/huong_dan_review_qc_v2.md).
# Only objective mistakes, so a job never comes back for a judgement call:
# A stray click is small on BOTH sides (or a sliver): thin real objects such as a 4x12 px far
# traffic light or a 10x4 px distant car must pass (jobs 52/54 bounced on them, 11/12/2026).
STRAY_MAX_SIDE_PX = 6.0    # both sides below this -> a dot, not an object
STRAY_MIN_SIDE_PX = 2.0    # any side below this -> a sliver
DUPLICATE_IOU = 0.9        # same class, almost the same box: rule B4
VEHICLE_OVERLAP_IOU = 0.7  # car/bus/truck on one vehicle: rule B4
VEHICLES = {"car", "bus", "truck"}
QC_DIR = Path("artifacts/qc")
EXPORT_NAME = "cvat_export.zip"
IOU_MATCH = 0.5        # a draft box and a final box are the same object
IOU_UNCHANGED = 0.9    # ... and the reviewer did not move it
YOLO_EPS = 2e-6        # same tolerance as scripts/common.py validate_yolo (TV1 release)
EDIT_KINDS = ("unchanged", "adjusted", "class_changed", "removed", "added")


class ImporterError(RuntimeError):
    pass


# ---------------------------------------------------------------- environment
def is_loopback_host(host: str) -> bool:
    """localhost/127.0.0.1/::1, or a name (e.g. cvat.local in the hosts file, which the
    CVAT Traefik router needs) that resolves only to loopback addresses."""
    if host.lower() in LOCAL_CVAT_HOSTS:
        return True
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(host, None)}
    except (socket.gaierror, UnicodeError):
        return False
    try:
        return bool(addresses) and all(
            ipaddress.ip_address(address.split("%")[0]).is_loopback for address in addresses)
    except ValueError:
        return False


def cvat_host() -> str:
    value = os.environ.get("CVAT_URL", DEFAULT_CVAT_URL).strip()
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.hostname is None
        or not is_loopback_host(parsed.hostname)
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ImporterError(
            "Local-only mode requires CVAT_URL to use localhost, 127.0.0.1, ::1, or a host "
            "name that resolves only to loopback (e.g. cvat.local in the hosts file)."
        )
    return value.rstrip("/")


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def state_directory() -> Path:
    if os.environ.get("TV3_STATE_DIR"):  # set by pipeline/run_pipeline.py for a separate (trial) state
        return Path(os.environ["TV3_STATE_DIR"])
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
        raise ImporterError("Could not find a DVC md5 in the pre-label pointer")
    return match.group(1)


def synchronize_main(root: Path) -> None:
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


def published_rounds(root: Path) -> dict[int, str]:
    """Round number -> DVC hash for every TV2 pre-label pointer on the current checkout."""
    rounds: dict[int, str] = {}
    directory = root / PRELABEL_DIR
    if not directory.is_dir():
        return rounds
    for path in directory.iterdir():
        match = POINTER_PATTERN.match(path.name)
        if match and path.is_file():
            rounds[int(match.group(1))] = parse_dvc_hash(path.read_text(encoding="utf-8"))
    return dict(sorted(rounds.items()))


def round_paths(round_number: int) -> tuple[Path, Path, Path]:
    """(pointer, package zip, qc_candidates.csv) relative to the repository root."""
    folder = PRELABEL_DIR / f"round_{round_number}"
    return (
        PRELABEL_DIR / f"round_{round_number}.dvc",
        folder / PACKAGE_NAME,
        folder / QC_CANDIDATES_NAME,
    )


def task_name(round_number: int, dvc_hash: str) -> str:
    return f"{TASK_NAME_PREFIX} round_{round_number} {dvc_hash}"


# ---------------------------------------------------------------- team config
def load_team_config(path: Path) -> dict[str, Any]:
    """Validate qc_team.yaml: `review` fixes the draft, `qc` checks the fix.
    Empty lists create the jobs without assigning anyone."""
    try:
        import yaml
    except ImportError as exc:
        raise ImporterError("PyYAML is required to read the QC team config.") from exc
    data: dict[str, Any] = {}
    if path.is_file():
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ImporterError(f"{path} must be a mapping")
    old_keys = sorted({"annotators", "reviewers", "review_mode"} & set(data))
    if old_keys:
        raise ImporterError(
            f"{path}: {old_keys} were replaced; list people under 'review' (fix the draft) "
            "and 'qc' (check the fix)"
        )

    def names(key: str) -> list[str]:
        value = data.get(key) or []
        if not isinstance(value, list) or any(not isinstance(v, str) or not v.strip() for v in value):
            raise ImporterError(f"{path}: '{key}' must be a list of CVAT usernames")
        cleaned = [v.strip() for v in value]
        if len(cleaned) != len(set(cleaned)):
            raise ImporterError(f"{path}: duplicate usernames in '{key}'")
        return cleaned

    config = {
        "segment_size": int(data.get("segment_size", DEFAULT_SEGMENT_SIZE)),
        "image_quality": int(data.get("image_quality", DEFAULT_IMAGE_QUALITY)),
        "review": names("review"),
        "qc": names("qc"),
        "allow_self_review": bool(data.get("allow_self_review", False)),
    }
    if config["segment_size"] < 1:
        raise ImporterError(f"{path}: segment_size must be positive")
    if not 1 <= config["image_quality"] <= 100:
        raise ImporterError(f"{path}: image_quality must be 1..100")
    if bool(config["review"]) != bool(config["qc"]):
        raise ImporterError(f"{path}: fill both 'review' and 'qc', or leave both empty")
    if (
        config["review"]
        and not config["allow_self_review"]
        and len(set(config["review"]) | set(config["qc"])) < 2
    ):
        raise ImporterError(
            f"{path}: QC must be someone other than the reviewer; add another person or set "
            "allow_self_review: true (one-person trial only)"
        )
    return config


# ---------------------------------------------------------------- package checks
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


def yaml_class_names(data_config: Any) -> list[str]:
    names = data_config.get("names") if isinstance(data_config, dict) else None
    if isinstance(names, dict):
        try:
            return [str(names[key]) for key in sorted(names, key=lambda x: int(x))]
        except (TypeError, ValueError) as exc:
            raise ImporterError("data.yaml names must use integer class IDs.") from exc
    if isinstance(names, list):
        return [str(name) for name in names]
    raise ImporterError("data.yaml must define class names as a list or ID mapping.")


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

        class_names = yaml_class_names(data_config)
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


# ---------------------------------------------------------------- QC priority
def priority_order(
    image_paths: list[str], candidates_csv: Path | None
) -> tuple[list[str], dict[str, dict[str, int]]]:
    """Sort images so those TV2's auto-QC flagged most severely come first.

    Returns the ordered paths and, per image name, counts of high/medium/low candidates.
    Images without candidates keep name order at the end.
    """
    counts: dict[str, dict[str, int]] = {}
    if candidates_csv is not None and candidates_csv.is_file():
        with candidates_csv.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                severity = (row.get("severity") or "").strip().lower()
                name = (row.get("image_id") or "").strip()
                if severity in SEVERITY_RANK and name:
                    per_image = counts.setdefault(name, {key: 0 for key in SEVERITY_RANK})
                    per_image[severity] += 1

    def key(path: str) -> tuple[Any, ...]:
        image = counts.get(PurePosixPath(path).name)
        if not image:
            return (NO_ISSUE_RANK, 0, 0, 0, path)
        worst = min(SEVERITY_RANK[s] for s, n in image.items() if n)
        return (worst, -image["high"], -image["medium"], -image["low"], path)

    return sorted(image_paths, key=key), counts


def plan_jobs(
    ordered_paths: list[str],
    counts: dict[str, dict[str, int]],
    segment_size: int,
) -> list[dict[str, Any]]:
    """Contiguous chunks, matching how CVAT splits a task with `segment_size`."""
    jobs = []
    for start in range(0, len(ordered_paths), segment_size):
        chunk = ordered_paths[start:start + segment_size]
        summary = {key: 0 for key in SEVERITY_RANK}
        flagged = 0
        for path in chunk:
            image = counts.get(PurePosixPath(path).name)
            if image:
                flagged += 1
                for severity, number in image.items():
                    summary[severity] += number
        jobs.append({
            "start_frame": start,
            "stop_frame": start + len(chunk) - 1,
            "frames": len(chunk),
            "flagged_images": flagged,
            "candidates": summary,
        })
    return jobs


def assign_people(
    jobs: list[dict[str, Any]],
    review: list[str],
    qc: list[str],
    current_load: dict[str, int],
    allow_self_review: bool,
) -> None:
    """Greedy balance by open frames: each job (highest priority first) goes to the
    least-loaded reviewer; its QC person is the least-loaded QC person who is not that
    reviewer (unless self-review is explicitly allowed for a one-person trial)."""
    load = {name: current_load.get(name, 0) for name in set(review) | set(qc)}
    order: dict[str, int] = {}
    for name in review + qc:  # tie-break by first appearance in the config
        order.setdefault(name, len(order))
    pick = lambda pool: min(pool, key=lambda name: (load[name], order[name]))
    for job in jobs:
        reviewer = pick(review)
        load[reviewer] += job["frames"]
        candidates = [name for name in qc if name != reviewer] or (qc if allow_self_review else [])
        if not candidates:
            raise ImporterError(f"No QC person different from reviewer {reviewer}")
        checker = pick(candidates)
        load[checker] += job["frames"]
        job["reviewer"], job["qc"] = reviewer, checker


# ---------------------------------------------------------------- auto-QC issues
def candidate_rows(candidates_csv: Path | None) -> list[dict[str, str]]:
    if candidates_csv is None or not candidates_csv.is_file():
        return []
    with candidates_csv.open(newline="", encoding="utf-8") as stream:
        return [row for row in csv.DictReader(stream)
                if (row.get("severity") or "").strip().lower() in SEVERITY_RANK and row.get("image_id")]


def issue_message(row: dict[str, str]) -> str:
    text = f"{AUTO_QC_PREFIX} {row['severity'].strip().lower()}] {row.get('issue', '').strip()}"
    if (row.get("class") or "").strip():
        text += f" ({row['class'].strip()})"
    if (row.get("detail") or "").strip():
        text += f": {row['detail'].strip()}"
    return text


def issue_position(row: dict[str, str], image_size: Callable[[str], tuple[int, int]]) -> list[float]:
    """The flagged box, or the whole image for image-level findings (size read only then)."""
    try:
        x1, y1, x2, y2 = (float(row[key]) for key in ("x1", "y1", "x2", "y2"))
        if x2 > x1 and y2 > y1:
            return [x1, y1, x2, y2]
    except (KeyError, TypeError, ValueError):
        pass
    width, height = image_size(row["image_id"].strip())
    return [0.0, 0.0, float(width - 1), float(height - 1)]


def plan_issues(
    ordered_paths: list[str],
    jobs: list[dict[str, Any]],
    rows: list[dict[str, str]],
    image_size: Callable[[str], tuple[int, int]],
) -> list[dict[str, Any]]:
    """One CVAT issue per auto-QC finding, on the frame (task-wide number) of its image."""
    frame_of = {PurePosixPath(path).name: index for index, path in enumerate(ordered_paths)}
    issues = []
    for row in rows:
        name = row["image_id"].strip()
        frame = frame_of.get(name)
        if frame is None:
            continue
        job_index = next(i for i, job in enumerate(jobs) if job["start_frame"] <= frame <= job["stop_frame"])
        issues.append({"job_index": job_index, "frame": frame, "message": issue_message(row),
                       "position": issue_position(row, image_size)})
    return issues


# ---------------------------------------------------------------- state
def state_path() -> Path:
    return state_directory() / "state.json"


def read_state() -> dict[str, Any]:
    path = state_path()
    if not path.exists():
        return {"version": 2, "rounds": {}}
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ImporterError(f"Cannot read watcher state {path}: {exc}") from exc
    if "rounds" not in state:
        # Version 1 tracked only round 0 with a single hash.
        legacy = state.get("last_uploaded_hash")
        state = {"version": 2, "rounds": {}}
        if legacy:
            state["rounds"]["0"] = {"hash": legacy, "task_id": None, "jobs": {}, "legacy": True}
    return state


def write_state(state: dict[str, Any]) -> None:
    path = state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


# ---------------------------------------------------------------- CVAT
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


def upload_task_data(
    client: Any,
    task: Any,
    image_files: list[Path],
    image_quality: int = DEFAULT_IMAGE_QUALITY,
) -> None:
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
    # "predefined" keeps this list order as the frame order (priority images first).
    response = DataUploader(
        client,
        max_request_size=MAX_CVAT_UPLOAD_REQUEST_SIZE,
    ).upload_files(
        upload_url,
        image_files,
        image_quality=image_quality,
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


def enum_value(value: Any) -> str:
    """CVAT SDK enums (JobStage, OperationStatus) do not compare equal to plain strings."""
    return str(getattr(value, "value", value))


def user_ids(client: Any, usernames: set[str]) -> dict[str, int]:
    found = {user.username: int(user.id) for user in client.users.list()}
    missing = sorted(usernames - set(found))
    if missing:
        raise ImporterError(f"CVAT users not found (check qc_team.yaml): {missing}")
    return {name: found[name] for name in usernames}


def open_frames_by_user(client: Any) -> dict[str, int]:
    """Frames each user still has to do across all CVAT jobs (not yet accepted)."""
    load: dict[str, int] = {}
    for job in client.jobs.list():
        assignee = getattr(job, "assignee", None)
        if assignee is None or enum_value(job.stage) == "acceptance":
            continue
        load[assignee.username] = load.get(assignee.username, 0) + int(job.stop_frame - job.start_frame + 1)
    return load


def assign_job(job: Any, user_id: int, stage: str | None = None, state: str | None = None) -> None:
    from cvat_sdk.api_client import models

    fields: dict[str, Any] = {"assignee": user_id}
    if stage:
        fields["stage"] = stage
    if state:
        fields["state"] = state
    job.update(models.PatchedJobWriteRequest(**fields))


def image_size_reader(image_files: list[Path]) -> Callable[[str], tuple[int, int]]:
    """Lazy width/height lookup by image name (only image-level findings need it)."""
    by_name = {path.name: path for path in image_files}

    def size(name: str) -> tuple[int, int]:
        from PIL import Image

        with Image.open(by_name[name]) as image:
            return image.size
    return size


def rotation_off(shape: Any) -> float:
    """Degrees a box is turned away from upright (0..180)."""
    angle = float(getattr(shape, "rotation", 0) or 0) % 360
    return min(angle, 360 - angle)


def rotated_boxes(shapes: list[Any]) -> list[Any]:
    """Rectangles someone turned with CVAT's rotation handle. The YOLO detection export drops
    them without a word (found in the 10-image trial), so they must be fixed before export."""
    return [s for s in shapes if enum_value(s.type) == "rectangle" and rotation_off(s) > 1e-6]


def rotated_box_issue(shape: Any) -> dict[str, Any]:
    return {"frame": int(shape.frame), "position": [float(p) for p in list(shape.points)[:4]],
            "message": f"{AUTO_QC_PREFIX} high] rotated_box: this box is rotated {rotation_off(shape):.1f} deg; "
                       "the YOLO export drops rotated boxes. Set its rotation back to 0 (or redraw it), "
                       "then finish the job again"}


def rect_iou(a: list[float], b: list[float]) -> float:
    """IoU of two CVAT rectangles given as [x1, y1, x2, y2] pixels."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def job_label_names(job: Any) -> dict[int, str]:
    """label id -> name for a job (empty when the job cannot tell, e.g. in tests)."""
    getter = getattr(job, "get_labels", None)
    try:
        return {int(label.id): str(label.name) for label in getter()} if getter else {}
    except Exception:  # noqa: BLE001 - a missing label list only skips the vehicle check
        return {}


def guideline_issues(shapes: list[Any], names: dict[int, str]) -> list[dict[str, Any]]:
    """CVAT issues for upright boxes that break the guideline's objective rules: a stray tiny box,
    two boxes on one object of the same class, one vehicle labelled with two classes."""
    boxes = [s for s in shapes if enum_value(s.type) == "rectangle" and rotation_off(s) <= 1e-6]
    issues: list[dict[str, Any]] = []

    def issue(shape: Any, kind: str, text: str) -> None:
        issues.append({"frame": int(shape.frame), "position": [float(p) for p in list(shape.points)[:4]],
                       "message": f"{AUTO_QC_PREFIX} high] {kind}: {text}, then finish the job again"})

    by_frame: dict[int, list[Any]] = {}
    for shape in boxes:
        x1, y1, x2, y2 = (float(p) for p in list(shape.points)[:4])
        w, h = abs(x2 - x1), abs(y2 - y1)
        if max(w, h) < STRAY_MAX_SIDE_PX or min(w, h) < STRAY_MIN_SIDE_PX:
            issue(shape, "tiny_box", f"{w:.1f}x{h:.1f} px looks like a stray click; delete it if there is "
                                     "no object (guideline 4)")
        else:
            by_frame.setdefault(int(shape.frame), []).append(shape)
    for frame_boxes in by_frame.values():
        for i, a in enumerate(frame_boxes):
            for b in frame_boxes[i + 1:]:
                pa, pb = [float(p) for p in list(a.points)[:4]], [float(p) for p in list(b.points)[:4]]
                iou = rect_iou(pa, pb)
                la, lb = getattr(a, "label_id", None), getattr(b, "label_id", None)
                if la == lb and iou >= DUPLICATE_IOU:
                    issue(b, "duplicate_box", f"two {names.get(la, 'same-class')} boxes on one object "
                                              f"(IoU {iou:.2f}); keep one (guideline B4)")
                elif la != lb and {names.get(la), names.get(lb)} <= VEHICLES and iou >= VEHICLE_OVERLAP_IOU:
                    issue(b, "one_vehicle_two_classes", f"{names[la]} and {names[lb]} on one vehicle "
                                                        f"(IoU {iou:.2f}); keep the right class (guideline 5)")
    return issues


def create_issue(client: Any, job_id: int, issue: dict[str, Any]) -> None:
    from cvat_sdk.api_client import models

    client.api_client.issues_api.create(models.IssueWriteRequest(
        frame=issue["frame"], position=issue["position"], job=job_id, message=issue["message"],
    ))


def upload_to_cvat(
    package_path: Path,
    labels: list[dict[str, Any]],
    image_paths: list[str],
    class_names: list[str],
    round_number: int,
    dvc_hash: str,
    token: str,
    team: dict[str, Any],
    candidates_csv: Path | None,
    logger: logging.Logger,
) -> dict[str, Any]:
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
    name = task_name(round_number, dvc_hash)
    ordered, counts = priority_order(image_paths, candidates_csv)
    if candidates_csv is None or not candidates_csv.is_file():
        logger.warning("No %s for round %s; images keep name order.", QC_CANDIDATES_NAME, round_number)
    planned = plan_jobs(ordered, counts, team["segment_size"])

    with tempfile.TemporaryDirectory(prefix="tv3-cvat-") as temp_name:
        image_files = extract_images(package_path, ordered, Path(temp_name))
        issues = plan_issues(ordered, planned, candidate_rows(candidates_csv), image_size_reader(image_files))
        with make_client(host, access_token=token) as client:
            existing = [task for task in client.tasks.list(search=name) if task.name == name]
            if existing:
                raise ImporterError(
                    f"CVAT task '{name}' already exists (ID {existing[0].id}); "
                    "not creating a duplicate. Check that task before retrying."
                )
            ids: dict[str, int] = {}
            if team["review"]:
                ids = user_ids(client, set(team["review"]) | set(team["qc"]))
                assign_people(planned, team["review"], team["qc"],
                              open_frames_by_user(client), team["allow_self_review"])

            common = {"name": name, "segment_size": team["segment_size"]}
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
                spec = models.TaskWriteRequest(labels=task_labels, **common)
            else:
                spec = models.TaskWriteRequest(project_id=project_id, **common)
                project_labels = client.projects.retrieve(project_id).get_labels()
                project_names = [label.name for label in project_labels]
                if project_names != class_names:
                    raise ImporterError(
                        f"CVAT project #{project_id} label order {project_names!r} "
                        f"does not match the dataset {class_names!r}."
                    )

            task = client.tasks.create(spec=spec)
            try:
                upload_task_data(client, task, image_files, team["image_quality"])
                task.import_annotations(FORMAT_NAME, package_path)
                cvat_jobs = sorted(task.get_jobs(), key=lambda job: job.start_frame)
                if [(j.start_frame, j.stop_frame) for j in cvat_jobs] != [
                    (j["start_frame"], j["stop_frame"]) for j in planned
                ]:
                    raise ImporterError("CVAT split the task differently from the job plan")
                for job, plan in zip(cvat_jobs, planned):
                    plan["job_id"] = int(job.id)
                    plan["auto_qc_issues"] = 0
                    if plan.get("reviewer"):
                        assign_job(job, ids[plan["reviewer"]])
                # Machine-QC findings appear on the image in CVAT, where the reviewer works.
                for issue in issues:
                    plan = planned[issue["job_index"]]
                    create_issue(client, plan["job_id"], issue)
                    plan["auto_qc_issues"] += 1
            except BaseException:
                # Leave no half-built task behind; the next poll retries cleanly.
                try:
                    task.remove()
                    logger.error("Removed incomplete CVAT task #%s after a failure.", task.id)
                except Exception:  # pragma: no cover - best effort
                    logger.exception("Could not remove incomplete CVAT task #%s; delete it by hand.", task.id)
                raise
    logger.info("Imported round %s (%s) as CVAT task #%s with %s jobs and %s auto-QC issues.",
                round_number, dvc_hash[:8], task.id, len(planned), len(issues))
    return {
        "hash": dvc_hash,
        "task_id": int(task.id),
        "task_name": name,
        "imported_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "images": len(ordered),
        "jobs": {
            str(plan["job_id"]): {key: plan.get(key) for key in (
                "start_frame", "stop_frame", "frames", "flagged_images", "candidates",
                "auto_qc_issues", "reviewer", "qc")} | {"returned_by_qc": 0}
            for plan in planned
        },
    }


def reconcile_jobs(client: Any, round_state: dict[str, Any], logger: logging.Logger) -> bool:
    """Move jobs between people at stage changes. Returns True if the state changed.

    review done   (annotation + completed)        -> validation, assigned to the QC person
    QC rejects    (validation + rejected, or the
                   QC person set it back to annotation + rejected)
                                                  -> annotation, back to the same reviewer
                                                     (counted in returned_by_qc)
    QC accepts    (validation + completed)        -> acceptance
    unassigned job                                -> its planned person for the current stage
    Manual reassignments in CVAT are otherwise left alone.

    Machine check at both hand-offs (review done, QC accepts): a job with rotated boxes (the YOLO
    export would silently drop them) or with boxes breaking the guideline's objective rules
    (guideline_issues: stray tiny box, duplicate, one vehicle with two classes) goes straight back
    to its reviewer with one CVAT issue per box (counted in returned_by_machine).
    """
    plans = round_state.get("jobs") or {}
    if not round_state.get("task_id") or not plans:
        return False
    names = {p.get("reviewer") for p in plans.values()} | {p.get("qc") for p in plans.values()}
    names.discard(None)
    if not names:
        return False
    ids = user_ids(client, names)
    changed = False
    for job in client.tasks.retrieve(round_state["task_id"]).get_jobs():
        plan = plans.get(str(job.id))
        if not plan or not plan.get("reviewer"):
            continue
        reviewer, checker = plan["reviewer"], plan["qc"]
        assignee = job.assignee.username if job.assignee is not None else None
        stage, status = enum_value(job.stage), enum_value(job.state)
        handing_off = (stage, status) in (("annotation", "completed"), ("validation", "completed"))
        found: list[dict[str, Any]] = []
        if handing_off:
            shapes = job.get_annotations().shapes
            found = [rotated_box_issue(s) for s in rotated_boxes(shapes)]
            found += guideline_issues(shapes, job_label_names(job))
        if found:
            for item in found:
                create_issue(client, job.id, item)
            assign_job(job, ids[reviewer], stage="annotation", state="rejected")
            plan["returned_by_machine"] = int(plan.get("returned_by_machine", 0)) + 1
            changed = True
            logger.info("Job #%s has %s box(es) breaking the rules -> back to reviewer %s.",
                        job.id, len(found), reviewer)
        elif stage == "annotation" and status == "completed":
            assign_job(job, ids[checker], stage="validation", state="new")
            logger.info("Job #%s reviewed by %s -> QC by %s.", job.id, reviewer, checker)
        elif (stage == "validation" and status == "rejected") or (
            stage == "annotation" and status == "rejected" and assignee == checker and checker != reviewer
        ):
            assign_job(job, ids[reviewer], stage="annotation", state="rejected")
            plan["returned_by_qc"] = int(plan.get("returned_by_qc", 0)) + 1
            changed = True
            logger.info("Job #%s returned by QC %s -> back to reviewer %s.", job.id, checker, reviewer)
        elif stage == "validation" and status == "completed":
            assign_job(job, ids[checker], stage="acceptance", state="completed")
            logger.info("Job #%s accepted by QC %s.", job.id, checker)
        elif assignee is None and stage in ("annotation", "validation"):
            assign_job(job, ids[reviewer if stage == "annotation" else checker])
    return changed


# ---------------------------------------------------------------- statistics
def collect_status(client: Any, state: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Per-job rows and per-(round, person) rows for every imported round."""
    job_rows: list[dict[str, Any]] = []
    people: dict[tuple[str, str], dict[str, Any]] = {}
    for round_key, round_state in sorted(state["rounds"].items(), key=lambda kv: int(kv[0])):
        if not round_state.get("task_id"):
            continue
        plans = round_state.get("jobs") or {}
        for job in sorted(client.tasks.retrieve(round_state["task_id"]).get_jobs(), key=lambda j: j.start_frame):
            plan = plans.get(str(job.id), {})
            frames = int(job.stop_frame - job.start_frame + 1)
            assignee = job.assignee.username if job.assignee is not None else ""
            stage, status = enum_value(job.stage), enum_value(job.state)
            accepted = stage == "acceptance"
            job_rows.append({
                "round": int(round_key), "task_id": round_state["task_id"], "job_id": job.id,
                "frames": frames, "stage": stage, "state": status, "assignee": assignee,
                "reviewer": plan.get("reviewer") or "", "qc": plan.get("qc") or "",
                "flagged_images": plan.get("flagged_images", ""),
                "auto_qc_issues": plan.get("auto_qc_issues", ""),
                "high_candidates": (plan.get("candidates") or {}).get("high", ""),
                "returned_by_qc": plan.get("returned_by_qc", 0),
                "returned_by_machine": plan.get("returned_by_machine", 0), "accepted": accepted,
            })
            for role, working_stage in (("reviewer", "annotation"), ("qc", "validation")):
                person = plan.get(role)
                if not person:
                    continue
                row = people.setdefault((round_key, person), {
                    "round": int(round_key), "person": person, "review_jobs": 0, "review_frames": 0,
                    "qc_jobs": 0, "qc_frames": 0, "frames_accepted_as_reviewer": 0,
                    "frames_accepted_as_qc": 0, "waiting_on_person": 0, "returned_by_qc": 0,
                })
                prefix = "review" if role == "reviewer" else "qc"
                row[f"{prefix}_jobs"] += 1
                row[f"{prefix}_frames"] += frames
                if role == "reviewer":
                    row["returned_by_qc"] += int(plan.get("returned_by_qc", 0))
                if accepted:
                    row[f"frames_accepted_as_{role}"] += frames
                if assignee == person and not accepted and stage == working_stage:
                    row["waiting_on_person"] += frames
    return job_rows, sorted(people.values(), key=lambda r: (r["round"], r["person"]))


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def round_summary(job_rows: list[dict[str, Any]]) -> list[str]:
    lines = []
    for round_number in sorted({row["round"] for row in job_rows}):
        rows = [row for row in job_rows if row["round"] == round_number]
        total = sum(row["frames"] for row in rows)
        accepted = sum(row["frames"] for row in rows if row["accepted"])
        by_stage = {stage: sum(r["frames"] for r in rows if r["stage"] == stage)
                    for stage in ("annotation", "validation", "acceptance")}
        ready = all(row["accepted"] for row in rows)
        lines.append(
            f"round {round_number}: {accepted}/{total} images accepted "
            f"({100 * accepted / total:.1f}%), in_review={by_stage['annotation']}, "
            f"in_qc={by_stage['validation']}, returned_by_qc={sum(int(r['returned_by_qc']) for r in rows)}, "
            f"ready_for_export={ready}"
        )
    return lines


def show_status(logger: logging.Logger) -> None:
    from cvat_sdk import make_client

    state = read_state()
    with make_client(cvat_host(), access_token=get_access_token()) as client:
        job_rows, person_rows = collect_status(client, state)
    stats_dir = state_directory() / "stats"
    write_rows(stats_dir / "jobs.csv", job_rows)
    write_rows(stats_dir / "people.csv", person_rows)
    for line in round_summary(job_rows) or ["No imported rounds with CVAT tasks yet."]:
        logger.info(line)
    logger.info("Statistics written to %s", stats_dir)


# ---------------------------------------------------------------- QC export
Box = tuple[int, float, float, float, float]


def parse_yolo(text: str, num_classes: int, where: str) -> list[Box]:
    """Same rules as TV1's release check (scripts/common.py validate_yolo), so a package
    that passes here is not rejected later by 04_update_al_round.py."""
    boxes: list[Box] = []
    seen: set[Box] = set()
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        cols = line.split()
        if len(cols) != 5:
            raise ImporterError(f"{where}:{number}: expected 'class x_center y_center width height'")
        try:
            cls = int(cols[0])
            x, y, w, h = (float(v) for v in cols[1:])
        except ValueError as exc:
            raise ImporterError(f"{where}:{number}: invalid number") from exc
        if not (0 <= cls < num_classes and all(math.isfinite(v) for v in (x, y, w, h))
                and 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1
                and x - w / 2 >= -YOLO_EPS and y - h / 2 >= -YOLO_EPS
                and x + w / 2 <= 1 + YOLO_EPS and y + h / 2 <= 1 + YOLO_EPS):
            raise ImporterError(f"{where}:{number}: class id or box outside the image")
        box = (cls, x, y, w, h)
        if box in seen:
            raise ImporterError(f"{where}:{number}: duplicate box")
        seen.add(box)
        boxes.append(box)
    return boxes


def read_export_labels(export_zip: Path) -> tuple[list[str], dict[str, str]]:
    """(class names, label text by image stem) from a CVAT YOLO export without images."""
    import yaml

    try:
        archive = zipfile.ZipFile(export_zip)
    except (OSError, zipfile.BadZipFile) as exc:
        raise ImporterError(f"Could not open CVAT export {export_zip}: {exc}") from exc
    texts: dict[str, str] = {}
    with archive:
        members = [m for m in archive.namelist() if not m.endswith("/")]
        for member in members:
            _safe_zip_path(member)
        yaml_members = [m for m in members if PurePosixPath(m).name == "data.yaml"]
        if len(yaml_members) != 1:
            raise ImporterError(f"CVAT export must contain one data.yaml, found {len(yaml_members)}")
        class_names = yaml_class_names(yaml.safe_load(archive.read(yaml_members[0])))
        for member in members:
            path = PurePosixPath(member)
            if path.suffix == ".txt" and "labels" in path.parts:
                if path.stem in texts:
                    raise ImporterError(f"CVAT export has two label files for {path.stem}")
                texts[path.stem] = archive.read(member).decode("utf-8-sig")
    return class_names, texts


def box_iou(a: Box, b: Box) -> float:
    """IoU in normalized coordinates (equal to pixel IoU: both axes scale uniformly)."""
    ax1, ay1, ax2, ay2 = a[1] - a[3] / 2, a[2] - a[4] / 2, a[1] + a[3] / 2, a[2] + a[4] / 2
    bx1, by1, bx2, by2 = b[1] - b[3] / 2, b[2] - b[4] / 2, b[1] + b[3] / 2, b[2] + b[4] / 2
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    union = a[3] * a[4] + b[3] * b[4] - inter
    return inter / union if union > 0 else 0.0


def compare_boxes(draft: list[Box], final: list[Box]) -> list[tuple[str, int]]:
    """What the people changed on one image, as (kind, class id) events.

    Greedy one-to-one matching by IoU >= IOU_MATCH regardless of class, so a relabelled
    box counts as class_changed (keyed by the draft class), not as removed + added.
    """
    pairs = sorted(((box_iou(d, f), i, j) for i, d in enumerate(draft) for j, f in enumerate(final)),
                   reverse=True)
    used_draft: set[int] = set()
    used_final: set[int] = set()
    events: list[tuple[str, int]] = []
    for iou, i, j in pairs:
        if iou < IOU_MATCH:
            break
        if i in used_draft or j in used_final:
            continue
        used_draft.add(i)
        used_final.add(j)
        if draft[i][0] != final[j][0]:
            events.append(("class_changed", draft[i][0]))
        else:
            events.append(("unchanged" if iou >= IOU_UNCHANGED else "adjusted", draft[i][0]))
    events += [("removed", box[0]) for i, box in enumerate(draft) if i not in used_draft]
    events += [("added", box[0]) for j, box in enumerate(final) if j not in used_final]
    return events


def build_qc_output(
    stage: Path,
    image_paths: list[str],
    class_names: list[str],
    draft_texts: dict[str, str],
    final_texts: dict[str, str],
    flagged: set[str],
    expected_boxes: int | None,
) -> dict[str, Any]:
    """Write labels/, selected.csv and qc_diff_by_image.csv into `stage`; return the summary.

    Every image gets exactly one .txt; an image CVAT exported no file for is a reviewed
    negative (empty file), which is only accepted when the box total matches CVAT's own
    annotation count, so a lost label file cannot pass as an empty image.
    """
    stems = {PurePosixPath(path).stem for path in image_paths}
    extra = sorted(set(final_texts) - stems)
    if extra:
        raise ImporterError(f"CVAT export has labels for images not in the round: {extra[:10]}")
    problems: list[str] = []
    labels_dir = stage / "labels"
    labels_dir.mkdir(parents=True)
    by_kind = {kind: 0 for kind in EDIT_KINDS}
    by_class = {name: {kind: 0 for kind in EDIT_KINDS} for name in class_names}
    final_by_class = {name: 0 for name in class_names}
    groups = {group: {"images": 0, "edited_images": 0} for group in ("flagged", "unflagged")}
    rows: list[dict[str, Any]] = []
    empty_images = 0
    total_final = 0
    for path in image_paths:
        name = PurePosixPath(path).name
        stem = PurePosixPath(path).stem
        text = final_texts.get(stem, "")
        try:
            final = parse_yolo(text, len(class_names), f"{stem}.txt")
        except ImporterError as exc:
            problems.append(str(exc))
            continue
        draft = parse_yolo(draft_texts.get(stem, ""), len(class_names), f"draft {stem}.txt")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        # bytes, so the file (and its DVC md5) is identical on Windows and Linux
        (labels_dir / f"{stem}.txt").write_bytes("".join(f"{line}\n" for line in lines).encode("utf-8"))
        events = compare_boxes(draft, final)
        counts = {kind: 0 for kind in EDIT_KINDS}
        for kind, cls in events:
            counts[kind] += 1
            by_kind[kind] += 1
            by_class[class_names[cls]][kind] += 1
        for box in final:
            final_by_class[class_names[box[0]]] += 1
        total_final += len(final)
        empty_images += not final
        edited = any(counts[kind] for kind in EDIT_KINDS if kind != "unchanged")
        group = groups["flagged" if name in flagged else "unflagged"]
        group["images"] += 1
        group["edited_images"] += edited
        rows.append({"image_id": name, "flagged_by_machine_qc": name in flagged,
                     "draft_boxes": len(draft), "final_boxes": len(final), **counts, "edited": edited})
    if problems:
        raise ImporterError(f"{len(problems)} exported label problem(s); fix them in CVAT and export again: "
                            + "; ".join(problems[:20]))
    if expected_boxes is not None and expected_boxes != total_final:
        raise ImporterError(f"CVAT export has {total_final} boxes but the task has {expected_boxes}; "
                            "a label file may be missing from the export")
    for group in groups.values():
        group["edit_rate"] = round(group["edited_images"] / group["images"], 4) if group["images"] else None
    write_rows(stage / "qc_diff_by_image.csv", rows)
    with (stage / "selected.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id"])
        writer.writerows([PurePosixPath(path).name] for path in image_paths)
    return {
        "images": len(image_paths),
        "empty_images": empty_images,
        "final_boxes_by_class": final_by_class,
        "edits": by_kind,
        "edits_by_class": by_class,
        "machine_qc": groups,
    }


def round_is_accepted(jobs: list[Any]) -> list[int]:
    """Job ids that are not yet in acceptance (empty list = the round may be exported)."""
    return [int(job.id) for job in jobs if enum_value(job.stage) != "acceptance"]


def count_task_boxes(task: Any) -> int:
    annotations = task.get_annotations()
    if getattr(annotations, "tracks", None):
        raise ImporterError("Task has tracks; this pipeline expects image boxes (shapes) only")
    return sum(1 for shape in annotations.shapes if enum_value(shape.type) == "rectangle")


def qc_paths(root: Path, round_number: int) -> tuple[Path, Path]:
    target = root / QC_DIR / f"round_{round_number}"
    return target, target.with_name(f"round_{round_number}.building")


def export_round(
    root: Path, round_number: int, replace: bool, dvc_push: bool, logger: logging.Logger
) -> Path:
    """Export a fully accepted round from CVAT into artifacts/qc/round_N for TV1's release."""
    from cvat_sdk import make_client

    state = read_state()
    round_state = state["rounds"].get(str(round_number))
    if not round_state or not round_state.get("task_id"):
        raise ImporterError(f"Round {round_number} has no CVAT task in the watcher state")
    published = published_rounds(root).get(round_number)
    if published != round_state["hash"]:
        raise ImporterError(
            f"Round {round_number} on main is {str(published)[:8]} but CVAT task #{round_state['task_id']} "
            f"was made from {round_state['hash'][:8]}; the task is stale, not exporting it"
        )
    _, package, candidates = round_paths(round_number)
    if not (root / package).is_file():
        raise ImporterError(f"{package} is missing; run dvc pull for round {round_number} first")
    image_paths, class_names = validate_dataset_package(root / package, load_labels(root / LABELS))
    target, stage = qc_paths(root, round_number)
    if target.exists() and not replace:
        raise ImporterError(f"{target} already exists; pass --replace to publish a new version")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    if stage.exists():
        stage.rename(stage.with_name(f"round_{round_number}.failed-{stamp}"))
    stage.mkdir(parents=True)

    with make_client(cvat_host(), access_token=get_access_token()) as client:
        task = client.tasks.retrieve(round_state["task_id"])
        jobs = task.get_jobs()
        pending = round_is_accepted(jobs)
        if pending:
            stage.rmdir()
            raise ImporterError(f"Round {round_number} is not fully accepted; jobs still open: {pending}")
        rotated = rotated_boxes(task.get_annotations().shapes)
        if rotated:  # the export would drop them silently
            stage.rmdir()
            frames = task.get_meta().frames  # task frame order is the priority order, not the package's
            where = sorted({(PurePosixPath(frames[int(s.frame)].name).name,
                             next((j.id for j in jobs if j.start_frame <= s.frame <= j.stop_frame), None))
                            for s in rotated})
            raise ImporterError(
                f"Round {round_number} has {len(rotated)} rotated box(es), which the YOLO export would drop: "
                + ", ".join(f"{name} (job #{job})" for name, job in where[:10])
                + ". Set their rotation back to 0 in CVAT, then export again")
        server_version = str(client.get_server_version())
        expected_boxes = count_task_boxes(task)
        job_rows, person_rows = collect_status(client, {"rounds": {str(round_number): round_state}})
        task.export_dataset(FORMAT_NAME, stage / EXPORT_NAME, include_images=False)

    export_names, final_texts = read_export_labels(stage / EXPORT_NAME)
    if export_names != class_names:
        raise ImporterError(f"CVAT export class order {export_names!r} != round package {class_names!r}")
    with zipfile.ZipFile(root / package) as archive:
        draft_texts = {PurePosixPath(m).stem: archive.read(m).decode("utf-8-sig")
                       for m in archive.namelist() if m.startswith("labels/train/") and m.endswith(".txt")}
    flagged = {row["image_id"].strip() for row in candidate_rows(root / candidates)}
    summary = build_qc_output(stage, image_paths, class_names, draft_texts, final_texts, flagged, expected_boxes)
    report = {
        "round": round_number,
        "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "cvat_server_version": server_version,
        "cvat_task_id": round_state["task_id"],
        "prelabel_dvc_hash": round_state["hash"],
        "class_names": class_names,
        "match_rules": {"same_object_iou": IOU_MATCH, "unchanged_iou": IOU_UNCHANGED},
        **summary,
        "jobs": job_rows,
        "people": person_rows,
    }
    (stage / "qc_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                          encoding="utf-8")

    if target.exists():
        target.rename(target.with_name(f"round_{round_number}.previous-{stamp}"))
    stage.rename(target)
    round_state["exported"] = {"at": report["exported_at"], "path": target.relative_to(root).as_posix(),
                               "cvat_server_version": server_version}
    write_state(state)
    machine = summary["machine_qc"]
    logger.info(
        "Exported round %s: %s images (%s empty), edits %s; edited flagged %s/%s, unflagged %s/%s -> %s",
        round_number, summary["images"], summary["empty_images"], summary["edits"],
        machine["flagged"]["edited_images"], machine["flagged"]["images"],
        machine["unflagged"]["edited_images"], machine["unflagged"]["images"], target,
    )
    relative = target.relative_to(root).as_posix()
    if dvc_push:
        run_command([sys.executable, "-m", "dvc", "add", relative], root)
        run_command([sys.executable, "-m", "dvc", "push", "-r", REMOTE, f"{relative}.dvc"], root)
        logger.info("DVC pushed %s. Commit the pointer so TV1 can release it:\n"
                    "  git add %s.dvc %s/.gitignore\n  git commit -m \"qc: round %s\"",
                    relative, relative, QC_DIR.as_posix(), round_number)
    logger.info("TV1 release: python scripts/04_update_al_round.py --round %s "
                "--selected %s/selected.csv --labels %s/labels", round_number, relative, relative)
    return target


# ---------------------------------------------------------------- main loop
def import_round(
    root: Path, round_number: int, dvc_hash: str, token: str, team: dict[str, Any], logger: logging.Logger
) -> dict[str, Any]:
    pointer, package, candidates = round_paths(round_number)
    run_command([sys.executable, "-m", "dvc", "pull", "-r", REMOTE, str(pointer), "-j", "2"], root)
    labels = load_labels(root / LABELS)
    image_paths, class_names = validate_dataset_package(root / package, labels)
    logger.info("Validated %s images for round %s.", len(image_paths), round_number)
    return upload_to_cvat(root / package, labels, image_paths, class_names, round_number,
                          dvc_hash, token, team, root / candidates, logger)


def process_latest(root: Path, logger: logging.Logger) -> bool:
    cvat_host()
    token = get_access_token()
    synchronize_main(root)
    team = load_team_config(root / TEAM_CONFIG)  # after the sync, so a team change on main applies now
    state = read_state()
    imported = False
    for round_number, dvc_hash in published_rounds(root).items():
        known = state["rounds"].get(str(round_number))
        if known and known.get("hash") == dvc_hash:
            continue
        if known:
            logger.info("Round %s changed (%s -> %s); importing the new version as a new task.",
                        round_number, known.get("hash", "")[:8], dvc_hash[:8])
        state["rounds"][str(round_number)] = import_round(root, round_number, dvc_hash, token, team, logger)
        write_state(state)
        imported = True
    if not imported:
        logger.info("No new TV2 pre-label round.")

    from cvat_sdk import make_client

    with make_client(cvat_host(), access_token=token) as client:
        for round_state in state["rounds"].values():
            if reconcile_jobs(client, round_state, logger):
                write_state(state)
    return imported


def watch(interval: int, logger: logging.Logger) -> None:
    if interval < 15:
        raise ImporterError("Polling interval must be at least 15 seconds.")
    logger.info("Watching origin/%s for updates under %s.", BRANCH, PRELABEL_DIR)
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
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("configure-token", help="Save a CVAT token in Windows Credential Manager.")
    subparsers.add_parser("run-once", help="Import new rounds and route jobs once.")
    watch_parser = subparsers.add_parser("watch", help="Poll main, import new rounds, route jobs.")
    watch_parser.add_argument("--interval", type=int, default=60, help="Poll interval in seconds.")
    subparsers.add_parser("install-task", help="Start the watcher at Windows sign-in.")
    subparsers.add_parser("status", help="Write per-job and per-person QC statistics.")
    export_parser = subparsers.add_parser(
        "export", help="Export a fully accepted round to artifacts/qc/round_N for TV1's release.")
    export_parser.add_argument("--round", type=int, required=True, dest="round_number")
    export_parser.add_argument("--replace", action="store_true",
                               help="Publish a new version; the old one is kept as round_N.previous-<time>.")
    export_parser.add_argument("--dvc-push", action="store_true",
                               help="dvc add + dvc push -r team_storage (Git commit stays manual).")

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
        elif args.command == "status":
            show_status(logger)
        elif args.command == "export":
            export_round(repo_root(), args.round_number, args.replace, args.dvc_push, logger)
        return 0
    except Exception as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
