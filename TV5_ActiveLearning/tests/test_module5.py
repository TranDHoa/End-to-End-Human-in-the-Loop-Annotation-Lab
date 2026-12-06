"""Unit and contract tests for TV5 Module 5 (Active Learning).

Run with::

    python -m pytest TV5_ActiveLearning/tests -q
    python -m unittest discover -s TV5_ActiveLearning/tests -v
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from TV5_ActiveLearning.pillar_0_entrypoint import build_request, run  # noqa: E402
from TV5_ActiveLearning.pillar_1_input_factory.factory import generate_mock_dataset  # noqa: E402
from TV5_ActiveLearning.shared.paths import DEFAULT_AL_CONFIG, DEFAULT_DATASETS_CONFIG  # noqa: E402
from TV5_ActiveLearning.pillar_3_core.scoring.selectors import (apply_guardrails,  # noqa: E402
                                                                 expand_groups,
                                                                 select_batch)
from TV5_ActiveLearning.pillar_3_core.scoring.signals import (compute_disagreement,  # noqa: E402
                                                             compute_uncertainty,
                                                             normalise_ranks)
from TV5_ActiveLearning.shared.types import (Box, ImagePrediction,  # noqa: E402
                                             SampleMeta, ScoreSignals,
                                             canonical_image_ids)

TAXONOMY = ["car", "bus", "truck", "traffic sign", "traffic light", "pedestrian"]


def make_box(cls: int, conf: float, rival: int | None = None, size: float = 100.0) -> Box:
    probs = [0.0] * len(TAXONOMY)
    probs[cls] = conf
    if rival is not None:
        probs[rival] = 1.0 - conf
    return Box(xyxy=(0.0, 0.0, size, size), probs=tuple(probs), cls=cls, conf=conf)


class TestUncertainty(unittest.TestCase):
    def test_margin_of_ambiguous_box(self) -> None:
        box = make_box(1, 0.51, rival=2)
        self.assertAlmostEqual(box.margin(), 1.0 - (0.51 - 0.49))

    def test_margin_of_confident_box(self) -> None:
        box = make_box(0, 0.95, rival=5)
        self.assertLessEqual(box.margin(), 0.1 + 1e-9)

    def test_entropy_zero_for_one_hot(self) -> None:
        box = make_box(0, 1.0)
        self.assertAlmostEqual(box.entropy(), 0.0, places=6)

    def test_uncertainty_aggregation_modes(self) -> None:
        prediction = ImagePrediction(image_id="a.jpg", boxes=[
            make_box(0, 0.9, rival=1), make_box(2, 0.55, rival=3),
        ])
        maximum, details = compute_uncertainty(prediction, "margin", "max")
        total, _ = compute_uncertainty(prediction, "margin", "sum")
        average, _ = compute_uncertainty(prediction, "margin", "mean")
        self.assertGreaterEqual(maximum, average)
        self.assertGreaterEqual(total, average)
        # box 1: margin = 1 - (0.90 - 0.10) = 0.20 ; box 2: 1 - (0.55 - 0.45) = 0.90
        self.assertAlmostEqual(details["margin_max"], 0.90, places=6)
        self.assertAlmostEqual(details["margin_sum"], 1.10, places=6)
        self.assertAlmostEqual(details["margin_mean"], 0.55, places=6)

    def test_empty_prediction_is_zero(self) -> None:
        value, details = compute_uncertainty(ImagePrediction(image_id="a.jpg"), "margin", "max")
        self.assertEqual(value, 0.0)
        self.assertEqual(details["n_pred"], 0.0)


class TestDisagreement(unittest.TestCase):
    def test_identical_predictions_agree(self) -> None:
        a = ImagePrediction(image_id="a.jpg", boxes=[make_box(0, 0.9)])
        b = ImagePrediction(image_id="a.jpg", boxes=[make_box(0, 0.8)])
        value, details = compute_disagreement(a, b)
        self.assertEqual(details["disagree_box"], 0.0)
        self.assertEqual(details["disagree_cls"], 0.0)
        self.assertLess(value, 0.5)

    def test_class_mismatch_is_detected(self) -> None:
        a = ImagePrediction(image_id="a.jpg", boxes=[make_box(0, 0.9)])
        b = ImagePrediction(image_id="a.jpg", boxes=[make_box(1, 0.8)])
        _, details = compute_disagreement(a, b)
        self.assertEqual(details["disagree_cls"], 1.0)

    def test_missing_box_is_detected(self) -> None:
        a = ImagePrediction(image_id="a.jpg", boxes=[make_box(0, 0.9), make_box(2, 0.8)])
        b = ImagePrediction(image_id="a.jpg", boxes=[make_box(0, 0.9)])
        _, details = compute_disagreement(a, b)
        self.assertEqual(details["disagree_box"], 1.0)

    def test_no_secondary_model_is_flagged(self) -> None:
        a = ImagePrediction(image_id="a.jpg", boxes=[make_box(0, 0.9)])
        value, details = compute_disagreement(a, None)
        self.assertEqual(value, 0.0)
        self.assertEqual(details["disagree_available"], 0.0)

    def test_empty_side_includes_the_iou_deficit(self) -> None:
        """The published columns must reproduce the published value.

        When one detector finds nothing, the IoU deficit is 1.0 and has to be
        part of the value, otherwise scores.csv cannot be recomputed from its
        own columns (regression guard).
        """
        a = ImagePrediction(image_id="a.jpg", boxes=[make_box(0, 0.9), make_box(2, 0.8)])
        b = ImagePrediction(image_id="a.jpg", boxes=[])
        value, details = compute_disagreement(a, b)
        self.assertEqual(details["disagree_box"], 2.0)
        self.assertEqual(details["disagree_iou"], 1.0)
        self.assertAlmostEqual(
            value,
            details["disagree_box"] + details["disagree_cls"] + details["disagree_iou"],
            places=9,
        )


class TestGuardrails(unittest.TestCase):
    def _signals(self) -> dict[str, ScoreSignals]:
        out: dict[str, ScoreSignals] = {}
        for image_id, n_pred, max_conf, small_ratio in [
            ("good.jpg", 3, 0.7, 0.1),
            ("empty.jpg", 0, 0.0, 0.0),
            ("dead.jpg", 2, 0.01, 0.1),
            ("tiny.jpg", 4, 0.6, 0.9),
        ]:
            out[image_id] = ScoreSignals(image_id=image_id, raw={
                "n_pred": float(n_pred), "max_conf": max_conf,
                "small_ratio": small_ratio, "n_small": 3.0,
            })
        return out

    def test_guardrail_drops_and_flags(self) -> None:
        eligible, rejected, flags = apply_guardrails(self._signals(), {})
        self.assertIn("good.jpg", eligible)
        self.assertIn("empty.jpg", rejected)
        self.assertIn("dead.jpg", rejected)
        self.assertEqual(flags.get("tiny.jpg"), "needs_senior_review")


class TestGroupExpansion(unittest.TestCase):
    def test_expansion_closes_the_group(self) -> None:
        members = {"a.jpg": ["a.jpg", "b.jpg"], "b.jpg": ["a.jpg", "b.jpg"]}
        closed, added = expand_groups(["a.jpg"], members)
        self.assertEqual(closed, ["a.jpg", "b.jpg"])
        self.assertEqual(added, ["b.jpg"])

    def test_expansion_is_idempotent(self) -> None:
        members = {"a.jpg": ["a.jpg", "b.jpg"], "b.jpg": ["a.jpg", "b.jpg"]}
        closed, added = expand_groups(["a.jpg", "b.jpg"], members)
        self.assertEqual(closed, ["a.jpg", "b.jpg"])
        self.assertEqual(added, [])


class TestSelectionContract(unittest.TestCase):
    def test_selection_covers_whole_groups(self) -> None:
        metas = {
            "a.jpg": SampleMeta("a.jpg", Path("a.jpg"), "m", "g1", "pool", "pool", "unlabeled"),
            "b.jpg": SampleMeta("b.jpg", Path("b.jpg"), "m", "g1", "pool", "pool", "unlabeled"),
            "c.jpg": SampleMeta("c.jpg", Path("c.jpg"), "m", "g2", "pool", "pool", "unlabeled"),
        }
        signals = {k: ScoreSignals(image_id=k, raw={"n_pred": 2.0, "max_conf": 0.8,
                                                    "small_ratio": 0.1}) for k in metas}
        scores = {"a.jpg": 0.9, "b.jpg": 0.5, "c.jpg": 0.7}
        result = select_batch(signals, metas, scores, budget=1)
        self.assertIn("b.jpg", result["selected"])
        self.assertEqual(result["selected"], ["a.jpg", "b.jpg"])
        self.assertEqual(result["stats"]["n_group_expanded"], 1)

    def test_deterministic_ordering(self) -> None:
        metas = {f"{i}.jpg": SampleMeta(f"{i}.jpg", Path(f"{i}.jpg"), "m", f"g{i}",
                                        "pool", "pool", "unlabeled") for i in range(10)}
        signals = {k: ScoreSignals(image_id=k, raw={"n_pred": 1.0, "max_conf": 0.5,
                                                    "small_ratio": 0.0}) for k in metas}
        scores = {k: 0.5 for k in metas}
        first = select_batch(signals, metas, scores, budget=5)["selected"]
        second = select_batch(signals, metas, scores, budget=5)["selected"]
        self.assertEqual(first, second)
        self.assertEqual(first, sorted(first))


class TestRankNormalisation(unittest.TestCase):
    def test_ranks_span_zero_to_one(self) -> None:
        signals = {f"{i}.jpg": ScoreSignals(image_id=f"{i}.jpg", raw={"u": float(i)}) for i in range(5)}
        normalise_ranks(signals, ["u"])
        values = sorted(s.z["u"] for s in signals.values())
        self.assertAlmostEqual(values[0], 0.0)
        self.assertAlmostEqual(values[-1], 1.0)


class TestSelectionContractWithTv1(unittest.TestCase):
    """The selection must satisfy the contract of scripts/04_update_al_round.py."""

    def test_canonical_image_ids(self) -> None:
        self.assertEqual(canonical_image_ids(["B.JPG", "a.jpg"]), ["a.jpg", "b.jpg"])
        with self.assertRaises(ValueError):
            canonical_image_ids(["a.png"])
        with self.assertRaises(ValueError):
            canonical_image_ids(["dir/a.jpg"])
        with self.assertRaises(ValueError):
            canonical_image_ids(["a.jpg", "A.jpg"])
        with self.assertRaises(ValueError):
            canonical_image_ids([])


class TestEndToEnd(unittest.TestCase):
    def test_mock_run_produces_the_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = generate_mock_dataset(root / "mock", n_images=60, seed=3,
                                             seed_size=10, val_size=10, test_size=10,
                                             multi_image_groups=2)
            self.assertTrue(dataset.manifest_path.is_file())
            self.assertTrue(dataset.split_path.is_file())

            from TV5_ActiveLearning.shared.config import load_al_config

            config = load_al_config(
                DEFAULT_AL_CONFIG,
                DEFAULT_DATASETS_CONFIG,
                overrides={"dataset_id": "mock_v1"},
            )
            config.dataset.root = str(dataset.root)
            config.dataset.manifest = dataset.manifest_path.relative_to(dataset.root).as_posix()
            config.output_dir = str(root / "out")
            config.budget.k = 10
            config.primary.framework = "mock"
            config.secondary.framework = "mock"

            from TV5_ActiveLearning.pillar_3_core.pipeline import run_round
            from TV5_ActiveLearning.shared.types import ALRequest

            result = run_round(config, ALRequest(dataset_id="mock_v1"))
            self.assertTrue(result.ok, result.errors)
            self.assertGreater(result.selected_count, 0)

            from TV5_ActiveLearning.shared.io_utils import read_csv

            selection = read_csv(Path(result.selected_file))
            self.assertEqual(list(selection[0].keys()), ["image_id"])
            names = [row["image_id"] for row in selection]
            self.assertEqual(len(names), len(set(names)))
            for name in names:
                self.assertTrue(name.endswith(".jpg"))
                self.assertNotIn("/", name)

            scores = read_csv(Path(result.scores_file))
            self.assertEqual(len(scores), config.limit_images or len(scores))
            self.assertIn("reason", scores[0])
            self.assertIn("score", scores[0])

            report = Path(result.report_file).read_text(encoding="utf-8")
            self.assertIn("Why the top 5", report)
            self.assertIn("Limitations", report)

            # the selection must cover whole leakage groups
            manifest = read_csv(dataset.manifest_path)
            by_id = {row["image_id"]: row for row in manifest}
            available = {row["image_id"] for row in manifest
                         if row["base_split"] == "pool" and row["active_split"] == "pool"
                         and row["label_status"] == "unlabeled"}
            chosen = set(names)
            groups = {by_id[n]["group_id"] for n in chosen}
            required = {n for n in available if by_id[n]["group_id"] in groups}
            self.assertEqual(chosen, required)

    def test_scores_are_reproducible_from_their_own_columns(self) -> None:
        """scores.csv must be self-consistent: the published score has to be
        recomputable from the published signal columns (auditability)."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = generate_mock_dataset(root / "mock", n_images=60, seed=3,
                                             seed_size=10, val_size=10, test_size=10,
                                             multi_image_groups=2)

            from TV5_ActiveLearning.shared.config import load_al_config

            config = load_al_config(
                DEFAULT_AL_CONFIG,
                DEFAULT_DATASETS_CONFIG,
                overrides={"dataset_id": "mock_v1"},
            )
            config.dataset.root = str(dataset.root)
            config.dataset.manifest = dataset.manifest_path.relative_to(dataset.root).as_posix()
            config.output_dir = str(root / "out")
            config.budget.k = 10
            config.primary.framework = "mock"
            config.secondary.framework = "mock"

            from TV5_ActiveLearning.pillar_3_core.pipeline import run_round
            from TV5_ActiveLearning.shared.io_utils import read_csv
            from TV5_ActiveLearning.shared.types import ALRequest

            result = run_round(config, ALRequest(dataset_id="mock_v1"))
            self.assertTrue(result.ok, result.errors)
            scores = read_csv(Path(result.scores_file))

            weights = {k: v for k, v in config.scoring.weights.as_dict().items() if v != 0}
            total_weight = sum(abs(w) for w in weights.values())
            n = len(scores)
            ids = [row["image_id"] for row in scores]

            def raw_of(row: dict[str, str], signal: str) -> float:
                if signal == "uncertainty":
                    return float(row["unc_margin_max"])
                if signal == "disagreement":
                    return (float(row["disagree_box"]) + float(row["disagree_cls"])
                            + float(row["disagree_iou"]))
                if signal == "small_object":
                    return float(row["n_small"])
                if signal == "rare_class":
                    return float(row["rare_weight"])
                if signal == "context":
                    return float(row["context_score"])
                if signal == "diversity":
                    return float(row["diversity"])
                raise KeyError(signal)

            z_by_signal: dict[str, list[float]] = {}
            for signal in weights:
                values = [raw_of(row, signal) for row in scores]
                order = sorted(range(n), key=lambda i: (values[i], ids[i]))
                z = [0.0] * n
                for position, i in enumerate(order):
                    z[i] = position / (n - 1) if n > 1 else 0.0
                z_by_signal[signal] = z

            for i in range(n):
                expected = sum(weights[s] * z_by_signal[s][i] for s in weights) / total_weight
                self.assertAlmostEqual(expected, float(scores[i]["score"]), places=5,
                                       msg=f"score / {scores[i]['image_id']}")


if __name__ == "__main__":
    unittest.main()
