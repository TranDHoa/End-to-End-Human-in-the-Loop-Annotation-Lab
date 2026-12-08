"""The loop driver (pipeline/run_pipeline.py) with every member's tool faked."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from pipeline import run_pipeline as P  # noqa: E402


class FakeSteps:
    def __init__(self, qc_ready_after: int = 0, fail: str = "") -> None:
        self.calls: list[tuple[str, int]] = []
        self.saved: list[tuple[list[str], str, str | None]] = []
        self.qc_polls = 0
        self.qc_ready_after = qc_ready_after
        self.fail = fail

    def _step(self, name: str, n: int, **info):
        self.calls.append((name, n))
        if self.fail == name:
            self.fail = ""
            raise RuntimeError(f"{name} broke")
        return {"outputs": [f"{name}_{n}.dvc"], **info}

    def prelabel(self, n): return self._step("prelabel", n, images=10)
    def cvat_import(self, n): return self._step("cvat_import", n, cvat_task_id=7)

    def review_qc(self, n):
        self.qc_polls += 1
        if self.qc_polls <= self.qc_ready_after:
            raise P.Waiting(f"round {n}: 3/10 accepted")
        return self._step("review_qc", n)

    def export(self, n): return self._step("export", n)
    def release(self, n): return self._step("release", n, tag=f"al-round-{n:02d}")
    def kaggle(self, n): return self._step("kaggle", n)

    def save(self, outputs, extra, message, tag=None):
        self.saved.append((outputs, message, tag))


class LoopTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "pipeline"
        self.cfg = {"automation": {"auto_export": False}}
        self.quiet = patch("builtins.print")
        self.quiet.start()

    def tearDown(self) -> None:
        self.quiet.stop()
        self.tmp.cleanup()

    def test_stops_for_people_then_for_the_lead_then_finishes_the_round(self) -> None:
        steps = FakeSteps(qc_ready_after=1)
        state = P.advance(P.new_state(), steps, self.cfg, self.dir)
        self.assertEqual((state["stage"], steps.calls), ("review_qc", [("prelabel", 0), ("cvat_import", 0)]))
        self.assertIn("3/10 accepted", state["waiting"]["reason"])

        state = P.advance(P.read_state(self.dir), steps, self.cfg, self.dir)  # QC is now done
        self.assertEqual(state["stage"], "export")
        self.assertIn("approve --round 0", state["waiting"]["reason"])
        self.assertNotIn(("export", 0), steps.calls)  # never exported without approval

        state["approved_exports"].append(0)
        state = P.advance(state, steps, self.cfg, self.dir)
        self.assertEqual(steps.calls[3:], [("export", 0), ("release", 0), ("kaggle", 0), ("prelabel", 1),
                                           ("cvat_import", 1), ("review_qc", 1)])
        self.assertEqual((state["round"], state["stage"]), (1, "export"))  # round 1 needs its own approval
        self.assertEqual([m for _, m, _ in steps.saved][:3],
                         ["pipeline: round 0 prelabel", "pipeline: round 0 cvat_import", "pipeline: round 0 review_qc"])
        self.assertIn(([f"release_0.dvc"], "pipeline: round 0 release", "al-round-00"), steps.saved)

    def test_auto_export_skips_the_approval(self) -> None:
        steps = FakeSteps()
        review = steps.review_qc
        steps.review_qc = lambda n: review(n) if n == 0 else (_ for _ in ()).throw(P.Waiting("people"))
        state = P.advance(P.new_state(), steps, {"automation": {"auto_export": True}}, self.dir)
        self.assertIn(("export", 0), steps.calls)
        self.assertEqual((state["round"], state["stage"]), (1, "review_qc"))

    def test_a_loop_that_never_waits_is_stopped(self) -> None:
        with self.assertRaisesRegex(P.PipelineError, "without waiting"):
            P.advance(P.new_state(), FakeSteps(), {"automation": {"auto_export": True}}, self.dir, max_steps=20)

    def test_failed_step_is_recorded_and_retried_without_redoing_earlier_work(self) -> None:
        steps = FakeSteps(fail="cvat_import")
        with self.assertRaisesRegex(RuntimeError, "cvat_import broke"):
            P.advance(P.new_state(), steps, self.cfg, self.dir)
        state = P.read_state(self.dir)
        self.assertEqual(state["stage"], "cvat_import")
        self.assertIn("broke", state["last_error"]["error"])
        state = P.advance(state, steps, self.cfg, self.dir)
        self.assertEqual([c for c in steps.calls if c[0] == "prelabel"], [("prelabel", 0)])
        self.assertIsNone(state["last_error"])

    def test_poll_status_is_not_in_the_committed_state(self) -> None:
        P.advance(P.new_state(), FakeSteps(qc_ready_after=5), self.cfg, self.dir)
        committed = json.loads((self.dir / "state.json").read_text(encoding="utf-8"))
        self.assertNotIn("waiting", committed)
        self.assertIn("waiting", P.read_state(self.dir))

    def test_second_process_is_refused(self) -> None:
        with P.Lock(self.dir):
            with self.assertRaisesRegex(P.PipelineError, "Another pipeline run"):
                with P.Lock(self.dir):
                    pass
        with P.Lock(self.dir):  # released again
            pass


class SaveTest(unittest.TestCase):
    def test_commits_only_the_step_files_and_tags_releases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch("builtins.print"):
            root = Path(tmp)
            git = lambda *a: subprocess.run(["git", *a], cwd=root, check=True, capture_output=True, text=True).stdout
            git("init", "-q")
            git("config", "user.email", "t@example.invalid")
            git("config", "user.name", "t")
            (root / "other.txt").write_text("not mine")
            git("add", "other.txt")  # something else already staged must stay out of the commit
            (root / "round_0.dvc").write_text("outs: []")
            state = P.write_state(root / "artifacts" / "pipeline", P.new_state())
            steps = P.Steps({"automation": {"git_commit": True}}, root=root)
            steps.save(["round_0.dvc"], [state], "pipeline: round 0 release", "al-round-00")
            files = git("show", "--name-only", "--format=", "HEAD").split()
            self.assertEqual(sorted(files), ["artifacts/pipeline/state.json", "round_0.dvc"])
            self.assertEqual(git("tag").split(), ["al-round-00"])
            self.assertNotIn("Co-Authored-By", git("log", "-1", "--format=%B"))
            steps.save(["round_0.dvc"], [state], "pipeline: nothing new")  # unchanged: no empty commit
            self.assertEqual(len(git("log", "--format=%h").split()), 1)


class PrelabelStepTest(unittest.TestCase):
    def test_existing_partial_round_needs_an_explicit_choice(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "artifacts" / "prelabel" / "round_0"
            out.mkdir(parents=True)
            (out / "prelabel_run.json").write_text(json.dumps({"images": 500, "qc_candidates": 3}))
            steps = P.Steps({"automation": {}}, root=root)
            with patch.object(P.Steps, "expected_images", return_value=set(map(str, range(2000)))):
                with self.assertRaisesRegex(P.Waiting, "500 images, this round needs 2000.*--replace-prelabel"):
                    steps.prelabel(0)
                steps.prelabel_mode = "use-existing"  # a partial round is never kept
                with self.assertRaises(P.Waiting):
                    steps.prelabel(0)

    def test_round_zero_goes_to_kaggle_only_when_configured(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            steps = P.Steps({"automation": {}}, root=Path(tmp))
            with patch.object(P.Steps, "python", side_effect=AssertionError("nothing may run")):
                with self.assertRaisesRegex(P.Waiting, "kaggle_dataset"):
                    steps.prelabel(0)
                steps.auto = {"kaggle_dataset": "me/data", "kaggle_kernel": "me/kern"}
                with self.assertRaisesRegex(P.Waiting, "kaggle_upload_confirmed.*--prelabel-round0"):
                    steps.prelabel(0)
            steps.auto["kaggle_upload_confirmed"] = True
            with patch.object(P.Steps, "python", side_effect=RuntimeError("stop")) as python:
                with self.assertRaisesRegex(RuntimeError, "stop"):
                    steps.prelabel(0)
            self.assertEqual(python.call_args.args[:4], ("-m", "pipeline.kaggle_round", "--round", "0"))
            self.assertIn("--prelabel-round0", python.call_args.args)


if __name__ == "__main__":
    unittest.main()
