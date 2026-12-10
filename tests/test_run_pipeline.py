"""The loop driver (pipeline/run_pipeline.py) with every member's tool faked."""
from __future__ import annotations

import json
import os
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
    def __init__(self, qc_ready_after: int = 0, fail: str = "", maps: list[float] | None = None,
                 pool: int = 10**6) -> None:
        self.calls: list[tuple[str, int]] = []
        self.saved: list[tuple[list[str], str, str | None]] = []
        self.qc_polls = 0
        self.qc_ready_after = qc_ready_after
        self.fail = fail
        self.maps = maps or [0.1 * (i + 1) for i in range(100)]  # keeps improving
        self.pool = pool
        self.final_flags: list[bool] = []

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
    def kaggle(self, n, final=False):
        self.final_flags.append(final)
        return self._step("kaggle", n, map50_95=self.maps[n])

    def final_test(self, best, run=1):
        return self._step("final_test", best, test_map50_95=0.42 + run / 100, tag=f"al-final-{run}")

    def mine_only(self, n): return self._step("mine_only", n)
    def pool_left(self): return self.pool

    def mined(self, n):  # a round was picked unless its kaggle stage ran with final=True
        kaggle_rounds = [c[1] for c in self.calls if c[0] == "kaggle"]
        return n - 1 in kaggle_rounds and not self.final_flags[kaggle_rounds.index(n - 1)]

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
            P.advance(P.new_state(), FakeSteps(), {"automation": {"auto_export": True}, "stop": {"max_rounds": 99}},
                      self.dir, max_steps=20)

    def auto(self, **stop) -> dict:
        return {"automation": {"auto_export": True}, "selection": {"budget": 100}, "stop": stop}

    def test_max_rounds_ends_the_loop_with_one_test_run_on_the_best_round(self) -> None:
        steps = FakeSteps(maps=[0.10, 0.30, 0.25])
        state = P.advance(P.new_state(), steps, self.auto(max_rounds=3), self.dir)
        self.assertEqual(steps.final_flags, [False, False, True])  # round 2 picks no round 3
        self.assertEqual([c for c in steps.calls if c[0] == "final_test"], [("final_test", 1)])  # best val
        self.assertNotIn(("prelabel", 3), steps.calls)
        self.assertEqual(state["stage"], "finished")
        self.assertIn("max: 3 rounds", state["waiting"]["reason"])
        self.assertEqual((state["stop"]["best_round"], state["stop"]["test_map50_95"]), (1, 0.43))
        self.assertIn((["final_test_1.dvc"], "pipeline: round 2 final_test", "al-final-1"), steps.saved)
        self.assertEqual([r["run"] for r in state["test_runs"]], [1])

        again = P.advance(P.read_state(self.dir), steps, self.auto(max_rounds=3), self.dir)  # stays finished
        self.assertEqual((again["stage"], len(steps.calls)), ("finished", 19))

    def test_plateau_stops_after_patience_rounds_without_gain(self) -> None:
        steps = FakeSteps(maps=[0.10, 0.20, 0.203, 0.204, 0.5])
        state = P.advance(P.new_state(), steps, self.auto(max_rounds=10, patience=2, min_gain=0.005), self.dir)
        self.assertEqual(state["stop"]["round"], 3)
        self.assertIn("plateau", state["stop"]["reason"])
        self.assertEqual(state["stop"]["best_round"], 3)
        self.assertEqual(steps.final_flags, [False] * 4)  # only known after training

    def test_continue_after_max_rounds_picks_the_next_round_then_tests_again(self) -> None:
        steps = FakeSteps(maps=[0.10, 0.30, 0.25, 0.28, 0.35])
        state = P.advance(P.new_state(), steps, self.auto(max_rounds=3), self.dir)
        with self.assertRaisesRegex(P.PipelineError, "raise stop.max_rounds"):
            P.reopen(state, steps, self.auto(max_rounds=3))

        state = P.reopen(state, steps, self.auto(max_rounds=5))
        self.assertEqual((state["round"], state["stage"]), (2, "mine_more"))  # round 2 picked nothing
        state = P.advance(state, steps, self.auto(max_rounds=5), self.dir)
        after = steps.calls[steps.calls.index(("final_test", 1)) + 1:]
        self.assertEqual(after[:2], [("mine_only", 2), ("prelabel", 3)])
        self.assertEqual(after[-1], ("final_test", 4))  # the best val round of all five
        self.assertEqual(state["stage"], "finished")
        self.assertEqual([(r["run"], r["best_round"]) for r in state["test_runs"]], [(1, 1), (2, 4)])
        self.assertEqual([s["round"] for s in state["stops"]], [2])
        with self.assertRaisesRegex(P.PipelineError, "finished loop"):
            P.reopen({**state, "stage": "review_qc"}, steps, self.auto(max_rounds=9))

    def test_continue_after_a_plateau_goes_straight_to_the_picked_round(self) -> None:
        steps = FakeSteps(maps=[0.10, 0.20, 0.201, 0.202, 0.4])
        cfg = self.auto(max_rounds=10, patience=2)
        state = P.advance(P.new_state(), steps, cfg, self.dir)
        self.assertIn("plateau", state["stop"]["reason"])
        state = P.reopen(state, steps, cfg)  # the lead overrules a plateau
        self.assertEqual((state["round"], state["stage"]), (4, "prelabel"))

    def test_a_pool_too_small_for_a_round_is_the_last_round(self) -> None:
        steps = FakeSteps(pool=99)
        state = P.advance(P.new_state(), steps, self.auto(max_rounds=10), self.dir)
        self.assertEqual((state["stop"]["round"], steps.final_flags), (0, [True]))
        self.assertIn("pool: 99", state["stop"]["reason"])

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


class OperationsTest(unittest.TestCase):
    """Running it day to day: requests while watch runs, failures, a lost commit, a stale lock."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "pipeline"
        self.cfg = {"automation": {"auto_export": False}}
        self.quiet = patch("builtins.print")
        self.quiet.start()

    def tearDown(self) -> None:
        self.quiet.stop()
        self.tmp.cleanup()

    def at_export(self) -> tuple[dict, FakeSteps]:
        steps = FakeSteps()
        state = P.advance(P.new_state(), steps, self.cfg, self.dir)
        self.assertEqual(state["stage"], "export")
        return state, steps

    def test_a_queued_approval_is_applied_by_the_running_process(self) -> None:
        state, steps = self.at_export()
        P.queue_request(self.dir, "approve", round=0)  # what `approve` does while watch holds the lock
        state = P.advance(P.read_state(self.dir), steps, self.cfg, self.dir, force=False)
        self.assertIn(("export", 0), steps.calls)
        self.assertIn("pipeline: export of round 0 approved", [m for _, m, _ in steps.saved])
        self.assertEqual(list((self.dir / "requests").glob("*.json")), [])

    def test_approval_of_another_round_is_refused(self) -> None:
        state, steps = self.at_export()
        with self.assertRaisesRegex(P.PipelineError, "only the current round"):
            P.check_approval(state, 3)
        P.queue_request(self.dir, "approve", round=3)
        state = P.advance(P.read_state(self.dir), steps, self.cfg, self.dir)
        self.assertNotIn(("export", 0), steps.calls)
        self.assertIn("only the current round", state["request_errors"][0]["error"])

    def test_watch_backs_off_and_gives_up_on_a_failing_kaggle_stage(self) -> None:
        steps = FakeSteps()
        steps.kaggle = lambda n, final=False: (_ for _ in ()).throw(RuntimeError("quota"))
        cfg = {"automation": {"auto_export": True}}
        with self.assertRaisesRegex(RuntimeError, "quota"):
            P.advance(P.new_state(), steps, cfg, self.dir, force=False)
        state = P.advance(P.read_state(self.dir), steps, cfg, self.dir, force=False)  # too soon: waits
        self.assertIn("next try at", state["waiting"]["reason"])
        for _ in range(2):
            state["retry"]["next_at"] = 0
            P.write_state(self.dir, state)
            with self.assertRaises(RuntimeError):
                P.advance(P.read_state(self.dir), steps, cfg, self.dir, force=False)
            state = P.read_state(self.dir)
        state["retry"]["next_at"] = 0
        state = P.advance(state, steps, cfg, self.dir, force=False)
        self.assertIn("failed 3 times", state["waiting"]["reason"])  # no fourth upload by itself
        with self.assertRaises(RuntimeError):  # a manual `run` tries again
            P.advance(state, steps, cfg, self.dir, force=True)
        self.assertEqual(P.backoff_seconds(1), 60)
        self.assertEqual(P.backoff_seconds(30), 3600)

    def test_a_failed_commit_leaves_the_stage_to_be_done_again(self) -> None:
        steps = FakeSteps()
        real_save = steps.save

        def save(outputs, extra, message, tag=None):
            if message == "pipeline: round 0 cvat_import" and not getattr(save, "failed", False):
                save.failed = True
                raise RuntimeError("index.lock exists")
            real_save(outputs, extra, message, tag)

        steps.save = save
        with self.assertRaisesRegex(RuntimeError, "index.lock"):
            P.advance(P.new_state(), steps, self.cfg, self.dir)
        state = P.read_state(self.dir)
        self.assertEqual(state["stage"], "cvat_import")  # not marked done
        self.assertNotIn("cvat_import", [h["stage"] for h in state["history"]])
        state = P.advance(state, steps, self.cfg, self.dir)
        self.assertIn("pipeline: round 0 cvat_import", [m for _, m, _ in steps.saved])
        self.assertIsNone(state["retry"])

    def test_a_lock_left_by_a_dead_process_is_taken_over(self) -> None:
        self.dir.mkdir(parents=True)
        (self.dir / ".lock").write_text("999999999")
        self.assertFalse(P.pid_alive(999999999))
        self.assertTrue(P.pid_alive(os.getpid()))
        with P.Lock(self.dir):
            self.assertEqual((self.dir / ".lock").read_text(), str(os.getpid()))
            self.assertFalse(P.Lock(self.dir).acquire())  # a live holder is respected

    def test_a_kept_kaggle_download_is_installed_instead_of_a_new_run(self) -> None:
        root = Path(self.tmp.name)
        kept = root / ".work" / "kaggle" / "round_2-20261209-101010" / "output"
        kept.mkdir(parents=True)
        steps = P.Steps({"automation": {}}, root=root)
        with patch.object(P.Steps, "python") as python:
            steps.kaggle_round("round_2", "--round", "2")
            self.assertEqual(python.call_args.args[-2:], ("--install-from", str(kept)))
            self.assertFalse(kept.parent.exists())
            steps.kaggle_round("round_2", "--round", "2")  # nothing kept any more: a normal run
            self.assertNotIn("--install-from", python.call_args.args)

    def test_tool_output_is_streamed_and_its_tail_kept_on_failure(self) -> None:
        steps = P.Steps({"automation": {}}, root=Path(self.tmp.name))
        script = Path(self.tmp.name) / "tool.py"
        script.write_text("import sys\nfor i in range(100): print('line', i)\nsys.exit(3)\n")
        with self.assertRaises(P.PipelineError) as caught:
            steps.python(str(script))
        self.assertIn("line 99", str(caught.exception))
        self.assertNotIn("line 0\n", str(caught.exception))
        printed = [c.args[0] for c in print.call_args_list if c.args]
        self.assertIn("  line 0", printed)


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
