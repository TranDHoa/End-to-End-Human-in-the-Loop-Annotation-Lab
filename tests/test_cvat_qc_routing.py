"""TV3 watcher: per-round discovery, machine-QC order and issues, job split, review -> QC routing, stats."""
from __future__ import annotations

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

import auto_import_prelabel as A  # noqa: E402

HAS_CVAT_SDK = importlib.util.find_spec("cvat_sdk") is not None
LOGGER = logging.getLogger("test_tv3")
LOGGER.addHandler(logging.NullHandler())
LOGGER.propagate = False


class Enum:  # mimics cvat_sdk enums: not equal to plain strings, value in .value
    def __init__(self, value: str) -> None:
        self.value = value


def box(rotation: float = 0.0, frame: int = 0) -> SimpleNamespace:
    return SimpleNamespace(type=Enum("rectangle"), rotation=rotation, frame=frame, points=[1.0, 2.0, 30.0, 40.0])


def fake_job(job_id: int, start: int, stop: int, stage: str, state: str, assignee: str | None,
             shapes: list | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        id=job_id, start_frame=start, stop_frame=stop, stage=Enum(stage), state=Enum(state),
        assignee=SimpleNamespace(username=assignee) if assignee else None,
        get_annotations=lambda: SimpleNamespace(shapes=shapes or [box()]),
    )


def write_candidates(path: Path, rows: list[tuple]) -> None:
    """rows: (name, severity) for a box finding at 0,0,1,1, or (name, severity, None) for image-level."""
    lines = ["image_id,issue,severity,class,x1,y1,x2,y2,detail"]
    for row in rows:
        if len(row) == 3:
            lines.append(f"{row[0]},empty_but_model_sees,{row[1]},,,,,,2 boxes")
        else:
            lines.append(f"{row[0]},issue,{row[1]},car,0,0,1,1,")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class RoundDiscoveryTest(unittest.TestCase):
    def test_every_round_pointer_is_found(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "artifacts" / "prelabel"
            folder.mkdir(parents=True)
            for number, digest in ((0, "a" * 32), (2, "c" * 32), (1, "b" * 32)):
                (folder / f"round_{number}.dvc").write_text(
                    f"outs:\n- md5: {digest}.dir\n  path: round_{number}\n", encoding="utf-8")
            (folder / "notes.dvc").write_text("x", encoding="utf-8")
            self.assertEqual(A.published_rounds(root), {0: "a" * 32, 1: "b" * 32, 2: "c" * 32})
        pointer, package, candidates = A.round_paths(3)
        self.assertEqual(pointer.as_posix(), "artifacts/prelabel/round_3.dvc")
        self.assertEqual(package.as_posix(), "artifacts/prelabel/round_3/prelabeled_dataset.zip")
        self.assertEqual(candidates.name, "qc_candidates.csv")
        self.assertIn("round_3", A.task_name(3, "f" * 32))

    def test_version1_state_migrates_to_round_0(self) -> None:
        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, {"LOCALAPPDATA": temporary}):
            A.state_directory().mkdir(parents=True)
            A.state_path().write_text(json.dumps({"last_uploaded_hash": "d" * 32}), encoding="utf-8")
            state = A.read_state()
            self.assertEqual(state["rounds"]["0"]["hash"], "d" * 32)
            A.write_state(state)
            self.assertEqual(A.read_state()["rounds"]["0"]["hash"], "d" * 32)


class MachineQcTest(unittest.TestCase):
    def test_flagged_images_come_first_by_severity(self) -> None:
        paths = [f"images/train/{name}.jpg" for name in ("a", "b", "c", "d", "e")]
        with tempfile.TemporaryDirectory() as temporary:
            csv_path = Path(temporary) / "qc_candidates.csv"
            write_candidates(csv_path, [("d.jpg", "low"), ("c.jpg", "medium"), ("e.jpg", "high"),
                                        ("c.jpg", "medium"), ("b.jpg", "medium")])
            ordered, counts = A.priority_order(paths, csv_path)
        self.assertEqual([Path(p).stem for p in ordered], ["e", "c", "b", "d", "a"])
        self.assertEqual(counts["c.jpg"]["medium"], 2)

        missing_ordered, _ = A.priority_order(paths, None)
        self.assertEqual(missing_ordered, paths)

        jobs = A.plan_jobs(ordered, counts, 2)
        self.assertEqual([(j["start_frame"], j["stop_frame"]) for j in jobs], [(0, 1), (2, 3), (4, 4)])
        self.assertEqual(jobs[0]["candidates"], {"high": 1, "medium": 2, "low": 0})
        self.assertEqual(jobs[2]["flagged_images"], 0)

    def test_findings_become_issues_on_the_right_frame_and_job(self) -> None:
        paths = [f"images/train/{name}.jpg" for name in ("e", "c", "b")]  # already in priority order
        jobs = A.plan_jobs(paths, {}, 2)
        with tempfile.TemporaryDirectory() as temporary:
            csv_path = Path(temporary) / "qc_candidates.csv"
            write_candidates(csv_path, [("b.jpg", "medium"), ("e.jpg", "high", None), ("gone.jpg", "high")])
            rows = A.candidate_rows(csv_path)
        sizes = []
        issues = A.plan_issues(paths, jobs, rows, lambda name: sizes.append(name) or (1280, 720))
        self.assertEqual(len(issues), 2)  # an image not in the task is skipped
        box, image_level = issues
        self.assertEqual((box["frame"], box["job_index"], box["position"]), (2, 1, [0.0, 0.0, 1.0, 1.0]))
        self.assertTrue(box["message"].startswith("[auto-QC medium] issue (car)"))
        self.assertEqual((image_level["frame"], image_level["job_index"]), (0, 0))
        self.assertEqual(image_level["position"], [0.0, 0.0, 1279.0, 719.0])
        self.assertIn("empty_but_model_sees: 2 boxes", image_level["message"])
        self.assertEqual(sizes, ["e.jpg"])  # image size is read only for image-level findings
        self.assertEqual(A.candidate_rows(None), [])


class TeamTest(unittest.TestCase):
    def test_assignment_balances_load_and_qc_differs_from_reviewer(self) -> None:
        jobs = [{"frames": 50} for _ in range(4)] + [{"frames": 10}]
        A.assign_people(jobs, ["an", "binh"], ["lead", "an"], {"an": 100}, allow_self_review=False)
        self.assertEqual([j["reviewer"] for j in jobs[:3]], ["binh", "binh", "an"])
        for job in jobs:
            self.assertNotEqual(job["reviewer"], job["qc"])

        solo = [{"frames": 5}]
        with self.assertRaisesRegex(A.ImporterError, "No QC person"):
            A.assign_people(solo, ["an"], ["an"], {}, allow_self_review=False)
        A.assign_people(solo, ["an"], ["an"], {}, allow_self_review=True)
        self.assertEqual((solo[0]["reviewer"], solo[0]["qc"]), ("an", "an"))

    def test_team_config_rules(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "qc_team.yaml"
            self.assertEqual(A.load_team_config(path)["review"], [])  # missing file -> no assignment
            path.write_text("review: [an]\nqc: [an]\n", encoding="utf-8")
            with self.assertRaisesRegex(A.ImporterError, "allow_self_review"):
                A.load_team_config(path)
            path.write_text("review: [an]\n", encoding="utf-8")
            with self.assertRaisesRegex(A.ImporterError, "fill both"):
                A.load_team_config(path)
            path.write_text("annotators: [an]\nreviewers: [lead]\n", encoding="utf-8")
            with self.assertRaisesRegex(A.ImporterError, "were replaced"):
                A.load_team_config(path)
            path.write_text("segment_size: 20\nreview: [an, binh]\nqc: [lead]\n", encoding="utf-8")
            config = A.load_team_config(path)
            self.assertEqual((config["segment_size"], config["image_quality"], config["qc"]), (20, 95, ["lead"]))
        shipped = A.load_team_config(PROJECT / "TV3_CVAT_QC" / "configs" / "qc_team.yaml")
        # the team for the real run: both lists filled, and it passed the rules above when loaded
        self.assertEqual(shipped["image_quality"], 95)
        self.assertTrue(shipped["review"] and shipped["qc"])


class RoutingAndStatusTest(unittest.TestCase):
    def setUp(self) -> None:
        plan = lambda reviewer, frames=50, returned=0: {
            "reviewer": reviewer, "qc": "lead", "frames": frames, "returned_by_qc": returned,
            "flagged_images": 0, "auto_qc_issues": 0, "candidates": {"high": 0}}
        self.round_state = {"task_id": 7, "jobs": {
            "1": plan("an"), "2": plan("binh"), "3": plan("an", returned=1), "4": plan("binh", 10),
            "5": plan("an"), "6": plan("binh"),
        }}
        self.jobs = [
            fake_job(1, 0, 49, "annotation", "completed", "an"),      # review done -> QC
            fake_job(2, 50, 99, "validation", "rejected", "lead"),    # QC rejects -> back to binh
            fake_job(3, 100, 149, "acceptance", "completed", "lead"),  # done
            fake_job(4, 150, 159, "validation", "new", None),         # unassigned -> QC person
            fake_job(5, 160, 209, "validation", "completed", "lead"),  # QC accepts -> acceptance
            fake_job(6, 210, 259, "annotation", "rejected", "binh"),  # already back with reviewer
        ]
        self.client = MagicMock()
        self.client.tasks.retrieve.return_value.get_jobs.return_value = self.jobs
        self.client.users.list.return_value = [
            SimpleNamespace(username=name, id=index) for index, name in enumerate(["an", "binh", "lead"], 1)
        ]

    def test_review_qc_loop(self) -> None:
        with patch.object(A, "assign_job") as assign:
            changed = A.reconcile_jobs(self.client, self.round_state, LOGGER)
        self.assertTrue(changed)
        calls = {call.args[0].id: (call.args[1], call.kwargs) for call in assign.call_args_list}
        self.assertEqual(calls, {
            1: (3, {"stage": "validation", "state": "new"}),
            2: (2, {"stage": "annotation", "state": "rejected"}),
            4: (3, {}),
            5: (3, {"stage": "acceptance", "state": "completed"}),
        })
        self.assertEqual(self.round_state["jobs"]["2"]["returned_by_qc"], 1)
        self.assertEqual(self.round_state["jobs"]["6"]["returned_by_qc"], 0)  # not counted twice

    def test_qc_moving_job_back_to_annotation_is_also_a_return(self) -> None:
        self.client.tasks.retrieve.return_value.get_jobs.return_value = [
            fake_job(2, 50, 99, "annotation", "rejected", "lead")]
        with patch.object(A, "assign_job") as assign:
            A.reconcile_jobs(self.client, self.round_state, LOGGER)
        self.assertEqual(assign.call_args.args[1], 2)
        self.assertEqual(self.round_state["jobs"]["2"]["returned_by_qc"], 1)

    def test_rotated_boxes_send_the_job_back_to_the_reviewer_with_issues(self) -> None:
        self.assertEqual([A.rotation_off(box(r)) for r in (0, 360, 358.4, 8.9)], [0, 0, 1.6000000000000227, 8.9])
        for stage in ("annotation", "validation"):  # review done, or QC accepting
            with self.subTest(stage=stage):
                self.round_state["jobs"]["1"]["returned_by_machine"] = 0
                self.client.tasks.retrieve.return_value.get_jobs.return_value = [
                    fake_job(1, 0, 49, stage, "completed", "an" if stage == "annotation" else "lead",
                             shapes=[box(), box(358.4, frame=3), box(8.9, frame=7)])]
                with patch.object(A, "assign_job") as assign, patch.object(A, "create_issue") as issue:
                    self.assertTrue(A.reconcile_jobs(self.client, self.round_state, LOGGER))
                self.assertEqual((assign.call_args.args[1], assign.call_args.kwargs),
                                 (1, {"stage": "annotation", "state": "rejected"}))  # an, not QC
                self.assertEqual([c.args[2]["frame"] for c in issue.call_args_list], [3, 7])
                self.assertIn("rotated_box", issue.call_args.args[2]["message"])
                self.assertTrue(issue.call_args.args[2]["message"].startswith(A.AUTO_QC_PREFIX))
                self.assertEqual(self.round_state["jobs"]["1"]["returned_by_machine"], 1)
                self.assertEqual(self.round_state["jobs"]["1"]["returned_by_qc"], 0)

    def test_guideline_breaks_send_the_job_back_to_the_reviewer(self) -> None:
        def rect(x1, y1, x2, y2, label, frame=0):
            return SimpleNamespace(type=Enum("rectangle"), rotation=0.0, frame=frame,
                                   points=[x1, y1, x2, y2], label_id=label)
        names = {1: "car", 2: "truck", 3: "pedestrian"}
        shapes = [
            rect(10, 10, 60, 40, 1), rect(11, 10, 60, 40, 1),        # duplicate car
            rect(100, 100, 200, 160, 1), rect(102, 101, 200, 160, 2),  # one vehicle, car + truck
            rect(300, 50, 304, 54, 3),                                 # 4x4 px dot: stray click
            rect(500, 50, 503.7, 62.5, 3), rect(600, 50, 610, 53.8, 1),  # thin real objects (job 52)
            rect(400, 100, 430, 160, 3), rect(410, 100, 440, 160, 3, frame=1),  # fine
        ]
        kinds = [i["message"].split("] ")[1].split(":")[0] for i in A.guideline_issues(shapes, names)]
        self.assertEqual(sorted(kinds), ["duplicate_box", "one_vehicle_two_classes", "tiny_box"])
        self.assertEqual(A.guideline_issues([rect(10, 10, 60, 40, 1), rect(70, 10, 120, 40, 1)], names), [])
        # without label names (labels unknown), car + truck is not judged, the rest still is
        self.assertEqual(len(A.guideline_issues(shapes, {})), 2)

        job = fake_job(1, 0, 49, "annotation", "completed", "an", shapes=shapes)
        job.get_labels = lambda: [SimpleNamespace(id=k, name=v) for k, v in names.items()]
        self.client.tasks.retrieve.return_value.get_jobs.return_value = [job]
        self.round_state["jobs"]["1"]["returned_by_machine"] = 0
        with patch.object(A, "assign_job") as assign, patch.object(A, "create_issue") as issue:
            self.assertTrue(A.reconcile_jobs(self.client, self.round_state, LOGGER))
        self.assertEqual((assign.call_args.args[1], assign.call_args.kwargs),
                         (1, {"stage": "annotation", "state": "rejected"}))
        self.assertEqual(len(issue.call_args_list), 3)
        self.assertEqual(self.round_state["jobs"]["1"]["returned_by_machine"], 1)

    def test_status_counts_per_job_and_person(self) -> None:
        job_rows, people = A.collect_status(self.client, {"rounds": {"0": self.round_state}})
        self.assertEqual([r["job_id"] for r in job_rows], [1, 2, 3, 4, 5, 6])
        lead = next(p for p in people if p["person"] == "lead")
        self.assertEqual((lead["qc_jobs"], lead["qc_frames"], lead["waiting_on_person"]), (6, 260, 100))
        an = next(p for p in people if p["person"] == "an")
        self.assertEqual((an["review_jobs"], an["frames_accepted_as_reviewer"], an["returned_by_qc"]), (3, 50, 1))
        binh = next(p for p in people if p["person"] == "binh")
        self.assertEqual(binh["waiting_on_person"], 50)  # job 6 is back on binh's desk
        summary = A.round_summary(job_rows)[0]
        self.assertIn("50/260 images accepted", summary)
        self.assertIn("returned_by_qc=1", summary)
        self.assertIn("ready_for_export=False", summary)


@unittest.skipUnless(HAS_CVAT_SDK, "cvat-sdk not installed")
class UploadToCvatTest(unittest.TestCase):
    def make_package(self, folder: Path, names: list[str]) -> Path:
        package = folder / "prelabeled_dataset.zip"
        with zipfile.ZipFile(package, "w") as archive:
            archive.writestr("data.yaml", "names:\n  0: car\n")
            archive.writestr("train.txt", "".join(f"images/train/{n}\n" for n in names))
            for name in names:
                archive.writestr(f"images/train/{name}", b"jpg")
                archive.writestr(f"labels/train/{Path(name).stem}.txt", "")
        return package

    def run_upload(self, folder: Path, client: MagicMock, team: dict) -> dict:
        names = ["a.jpg", "b.jpg", "c.jpg"]
        package = self.make_package(folder, names)
        write_candidates(folder / "qc_candidates.csv", [("c.jpg", "high"), ("b.jpg", "low")])
        labels = [{"name": "car", "color": "#000000"}]
        with patch("cvat_sdk.make_client") as make_client, patch.dict(os.environ, {}, clear=True):
            make_client.return_value.__enter__.return_value = client
            return A.upload_to_cvat(package, labels, [f"images/train/{n}" for n in names], ["car"], 2,
                                    "e" * 32, "token", team, folder / "qc_candidates.csv", LOGGER)

    def test_task_is_split_ordered_assigned_and_annotated_with_issues(self) -> None:
        client = MagicMock()
        client.tasks.list.return_value = []
        client.jobs.list.return_value = []
        client.users.list.return_value = [SimpleNamespace(username="an", id=11), SimpleNamespace(username="lead", id=12)]
        task = client.tasks.create.return_value
        task.id = 99
        task.get_jobs.return_value = [SimpleNamespace(id=501, start_frame=0, stop_frame=1),
                                      SimpleNamespace(id=502, start_frame=2, stop_frame=2)]
        team = {"segment_size": 2, "image_quality": 95, "review": ["an"], "qc": ["lead"],
                "allow_self_review": False}
        with tempfile.TemporaryDirectory() as temporary, \
                patch.object(A, "upload_task_data") as upload, patch.object(A, "assign_job") as assign:
            result = self.run_upload(Path(temporary), client, team)
            uploaded = [p.name for p in upload.call_args.args[2]]
        self.assertEqual(uploaded, ["c.jpg", "b.jpg", "a.jpg"])  # high, low, then unflagged
        self.assertEqual(upload.call_args.args[3], 95)
        spec = client.tasks.create.call_args.kwargs["spec"]
        self.assertEqual(spec.segment_size, 2)
        self.assertIn("round_2", spec.name)
        self.assertEqual([call.args[1] for call in assign.call_args_list], [11, 11])  # reviewer first
        self.assertEqual((result["jobs"]["501"]["reviewer"], result["jobs"]["501"]["qc"]), ("an", "lead"))
        self.assertEqual(result["jobs"]["501"]["candidates"]["high"], 1)
        created = [call.args[0] for call in client.api_client.issues_api.create.call_args_list]
        self.assertEqual([(i.frame, i.job) for i in created], [(0, 501), (1, 501)])
        self.assertTrue(created[0].message.startswith("[auto-QC high]"))
        self.assertEqual(result["jobs"]["501"]["auto_qc_issues"], 2)
        self.assertEqual(result["jobs"]["502"]["auto_qc_issues"], 0)

    def test_failed_import_removes_the_half_built_task(self) -> None:
        client = MagicMock()
        client.tasks.list.return_value = []
        task = client.tasks.create.return_value
        task.id = 100
        task.import_annotations.side_effect = RuntimeError("bad annotations")
        team = {"segment_size": 50, "image_quality": 95, "review": [], "qc": [], "allow_self_review": False}
        with tempfile.TemporaryDirectory() as temporary, patch.object(A, "upload_task_data"):
            with self.assertRaisesRegex(RuntimeError, "bad annotations"):
                self.run_upload(Path(temporary), client, team)
        task.remove.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
