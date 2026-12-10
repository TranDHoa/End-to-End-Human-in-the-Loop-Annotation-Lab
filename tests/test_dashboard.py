"""The dashboard's read-only view of the loop (pipeline/dashboard/data.py, charts.py)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from pipeline.dashboard import charts, data as D  # noqa: E402

CVAT_REASON = "round 1 in CVAT: 4/10 images accepted, 5 in review, 1 in QC, returned by QC 2 times"


def history() -> list[dict]:
    return [
        {"round": 0, "stage": "prelabel", "at": "2026-12-09T10:00:00", "images": 10},
        {"round": 0, "stage": "cvat_import", "at": "2026-12-09T10:01:00", "cvat_task_id": 6},
        {"round": 0, "stage": "review_qc", "at": "2026-12-09T11:01:00", "images_accepted": 10, "returned_by_qc": 0},
        {"round": 0, "stage": "export", "at": "2026-12-09T11:02:00", "images": 10,
         "edits": {"unchanged": 6, "adjusted": 1, "class_changed": 1, "removed": 2, "added": 3}},
        {"round": 0, "stage": "release", "at": "2026-12-09T11:03:00", "tag": "al-round-00"},
        {"round": 0, "stage": "kaggle", "at": "2026-12-09T11:23:00", "map50_95": 0.10},
        {"round": 1, "stage": "kaggle", "at": "2026-12-10T11:23:00", "map50_95": 0.103},
        {"round": 2, "stage": "kaggle", "at": "2026-12-11T11:23:00", "map50_95": 0.104},
    ]


class ReadTest(unittest.TestCase):
    def test_cvat_counts_come_from_the_waiting_message(self) -> None:
        self.assertEqual(D.cvat_progress(CVAT_REASON),
                         {"accepted": 4, "total": 10, "in_review": 5, "in_qc": 1, "returned": 2})
        self.assertIsNone(D.cvat_progress("waiting for approve"))
        self.assertIsNone(D.cvat_progress(None))

    def test_round_progress_counts_accepted_images_inside_review(self) -> None:
        cvat = D.cvat_progress(CVAT_REASON)
        self.assertAlmostEqual(D.round_progress({"stage": "review_qc"}, cvat), (2 + 0.4) / 6)
        self.assertEqual(D.round_progress({"stage": "prelabel"}, None), 0)
        self.assertEqual(D.round_progress({"stage": "finished"}, None), 1.0)

    def test_each_step_lasts_from_the_step_before(self) -> None:
        rows = D.history_rows(history())
        self.assertIsNone(rows[0]["minutes"])
        self.assertEqual(rows[2]["minutes"], 60.0)
        self.assertEqual(rows[5]["minutes"], 20.0)
        self.assertNotIn("at", rows[2]["details"])

    def test_plateau_streak_uses_the_stop_rule_settings(self) -> None:
        status = D.stop_status({"history": history()}, {"stop": {"min_gain": 0.005, "patience": 2},
                                                        "selection": {"budget": 10}}, 500)
        self.assertEqual(status["rounds_trained"], 3)
        self.assertEqual(status["plateau_streak"], 2)  # +0.003 and +0.001
        self.assertEqual(status["best_round"], 2)

    def test_node_status(self) -> None:
        snap = {"state": {"round": 1, "stage": "review_qc", "waiting": {"reason": CVAT_REASON}}, "running_pid": None}
        self.assertEqual([D.node_status(snap, s) for s in D.STAGES],
                         ["done", "done", "human", "pending", "pending", "pending"])
        snap["state"] = {"round": 1, "stage": "kaggle", "waiting": None,
                         "last_error": {"stage": "kaggle", "error": "x", "at": "t"}}
        self.assertEqual(D.node_status(snap, "kaggle"), "error")
        snap["state"]["last_error"] = None
        self.assertEqual(D.node_status(snap, "kaggle"), "idle")
        snap["running_pid"] = 42
        self.assertEqual(D.node_status(snap, "kaggle"), "running")
        snap["state"]["stage"] = "final_test"
        self.assertEqual(D.node_status(snap, "kaggle"), "done")
        self.assertEqual(D.node_status(snap, "finished"), "pending")


class VietnameseTest(unittest.TestCase):
    def test_pipeline_messages(self) -> None:
        self.assertEqual(D.message_vi("max: 5 rounds trained (stop.max_rounds = 5)"),
                         "Đã train đủ 5 round (stop.max_rounds = 5)")
        self.assertIn("chững lại: chỉ tăng +0.0030, +0.0010 trong 2 round",
                      D.message_vi("plateau: val mAP50-95 gained +0.0030, +0.0010 in the last 2 rounds (< 0.005)"))
        self.assertEqual(D.message_vi(CVAT_REASON), "Round 1 trong CVAT: 4/10 ảnh QC đã chấp nhận, 5 ảnh đang review, "
                                                    "1 ảnh đang QC, QC trả lại 2 lần")
        self.assertIn("bước Review + QC", D.message_vi(
            "approve --round 0 refused: the loop is at round 1 review_qc; only the current round can be approved, "
            "during review_qc or export"))
        self.assertEqual(D.message_vi("something new"), "something new")

    def test_names(self) -> None:
        self.assertEqual(D.class_vi("traffic light"), "đèn giao thông")
        self.assertEqual(D.context_vi("night/clear"), "ban đêm, trời quang")
        self.assertEqual(D.context_vi("dawn/dusk/overcast"), "bình minh/hoàng hôn, nhiều mây")
        self.assertEqual(D.step_summary("review_qc", {"images_accepted": 10, "returned_by_qc": 1}),
                         "10 ảnh được QC chấp nhận, QC trả lại 1 lần")
        self.assertIn("chọn 10 ảnh cho round sau", D.step_summary("kaggle", {"map50_95": 0.1, "next_round_images": 10}))


class SnapshotTest(unittest.TestCase):
    def test_a_project_with_one_trained_round(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "pipeline").mkdir()
            (root / "pipeline" / "config.yaml").write_text("selection: {budget: 10}\nstop: {max_rounds: 2}\n",
                                                           encoding="utf-8")
            state_dir = root / "artifacts" / "pipeline"
            state_dir.mkdir(parents=True)
            state = {"version": 1, "round": 1, "stage": "review_qc", "approved_exports": [0], "history": history()[:6]}
            (state_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")
            (state_dir / ".runtime.json").write_text(json.dumps({"waiting": {"reason": CVAT_REASON}}), encoding="utf-8")
            model = root / "artifacts" / "models" / "round_0"
            model.mkdir(parents=True)
            (model / "metrics.json").write_text(json.dumps({"map50_95": 0.1, "map50": 0.2, "per_class": {}}),
                                                encoding="utf-8")
            (model / "results.csv").write_text("epoch,metrics/mAP50-95(B)\n1,0.05\n2,0.1\n", encoding="utf-8")
            meta = root / "dataset" / "metadata"
            meta.mkdir(parents=True)
            (meta / "data_manifest.csv").write_text(
                "image_id,active_split,label_status\na,pool,unlabeled\nb,pool,reviewed\nc,val,reviewed\n",
                encoding="utf-8")
            (meta / "split.json").write_text(json.dumps({"rounds": [{"round": 0, "images": 10}]}), encoding="utf-8")

            snap = D.load_snapshot(root)

        self.assertEqual(snap["pool"], {"pool_total": 2, "unlabeled": 1, "manifest_rows": 3})
        self.assertEqual(snap["cvat"]["accepted"], 4)
        self.assertEqual(snap["rounds"][0]["main"]["epoch_curve"], [{"epoch": 1, "map50_95": 0.05},
                                                                    {"epoch": 2, "map50_95": 0.1}])
        self.assertIsNone(snap["rounds"][1]["main"])
        self.assertEqual(snap["stop"]["rounds_trained"], 1)
        # every chart builds from it
        self.assertEqual(len([n for n in charts.loop_graph(snap)["series"][0]["data"] if n["name"] != "center"]), 9)
        self.assertIsNotNone(charts.timeline(snap))
        flow = charts.round_sankey(snap["rounds"][0])["series"][0]["links"]
        self.assertEqual(flow[-1]["target"], "Tập train (al-round-00)")
        self.assertEqual(charts.edits_frame(snap["rounds"]).iloc[0]["Giữ nguyên"], 6)


if __name__ == "__main__":
    unittest.main()
