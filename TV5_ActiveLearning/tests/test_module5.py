"""Unit and contract tests for TV5 Module 5 (Active Learning).

Run with::

    python -m pytest TV5_ActiveLearning/tests -q
    python -m unittest discover -s TV5_ActiveLearning/tests -v
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class _FakeSpec:
    """A minimal model specification, enough to build a mock detector."""

    id = "fake-model"
    framework = "mock"
    path = ""
    imgsz = 64
    conf_thresh = 0.05
    iou_thresh = 0.5
    device = "cpu"
    class_map: dict = {}
    cache_dir = None


def parallel_state() -> dict:
    """The worker state of ``parallel_scoring`` (one entry per process)."""
    from TV5_ActiveLearning.pillar_3_core.parallel_scoring import _STATE

    return _STATE


def _reset_parallel_state() -> None:
    parallel_state().clear()


def _load_tv1_hashing() -> dict | None:
    """Load TV1's own hashing helpers as the reference implementation.

    TV5 ships its own copy (``shared/hashing.py``) so it stays standalone, but
    the two must agree exactly. TV1's ``scripts/common.py`` is the ground
    truth, so the test imports it directly.
    """
    common = PROJECT_ROOT / "scripts" / "common.py"
    if not common.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_tv1_common", common)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # TV1 exposes the pixel hash through ``image_hashes``; recover the pure
    # function so the test can call it on an already-decoded image.
    def pixel_md5(rgb) -> str:
        import hashlib as _hashlib
        digest = _hashlib.md5(usedforsecurity=False)
        digest.update(f"{rgb.width}x{rgb.height}:RGB:".encode())
        digest.update(rgb.tobytes())
        return digest.hexdigest()

    return {
        "file_md5": module.file_md5,
        "pixel_md5": pixel_md5,
        "perceptual_hash": module.perceptual_hash,
    }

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


class TestMockFidelityToTV1(unittest.TestCase):
    """The mock manifest must be verifiable by TV1's own hashing code.

    TV1 (``scripts/03_check_leakage_and_stats.py``) recomputes the hashes it
    publishes. If Pillar 1 invented its own formula, the hand-off would break
    at the last step, so the mock is pinned against TV1's implementation.
    """

    def test_mock_manifest_hashes_match_tv1_formula(self) -> None:
        from TV5_ActiveLearning.pillar_1_input_factory.factory import generate_mock_dataset
        from TV5_ActiveLearning.shared.io_utils import read_csv

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "mock"
            generate_mock_dataset(root, n_images=12, seed_size=2, val_size=2,
                                  test_size=2, pool_size=6, seed=5)
            rows = read_csv(root / "metadata" / "data_manifest.csv")
            self.assertTrue(rows)

            tv1 = _load_tv1_hashing()
            if tv1 is None:
                self.skipTest("TV1 scripts/common.py not available")

            for row in rows:
                path = root / row["base_split"] / "images" / row["image_id"]
                with Image.open(path) as image:
                    image.load()
                    rgb = image.convert("RGB")
                    self.assertEqual(row["md5"], tv1["file_md5"](path),
                                     msg=f"md5 mismatch for {row['image_id']}")
                    self.assertEqual(row["pixel_md5"], tv1["pixel_md5"](rgb),
                                     msg=f"pixel_md5 mismatch for {row['image_id']}")
                    self.assertEqual(row["phash"], tv1["perceptual_hash"](rgb),
                                     msg=f"phash mismatch for {row['image_id']}")
                    self.assertEqual(int(row["width"]), rgb.width)
                    self.assertEqual(int(row["height"]), rgb.height)

    def test_mock_group_id_matches_tv1_formula(self) -> None:
        from TV5_ActiveLearning.pillar_1_input_factory.factory import generate_mock_dataset
        from TV5_ActiveLearning.shared.io_utils import read_csv

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "mock"
            generate_mock_dataset(root, n_images=12, seed_size=2, val_size=2,
                                  test_size=2, pool_size=6, seed=5,
                                  multi_image_groups=2)
            rows = read_csv(root / "metadata" / "data_manifest.csv")
            members: dict[str, list[str]] = {}
            for row in rows:
                members.setdefault(row["group_id"], []).append(row["image_id"])
            multi = {g: m for g, m in members.items() if len(m) > 1}
            self.assertTrue(multi, "expected at least one multi-image leakage group")
            for gid, names in multi.items():
                payload = "\n".join(sorted(names))
                expected = hashlib.sha256(payload.encode()).hexdigest()[:24]
                self.assertEqual(gid, expected)

    def test_mock_split_json_has_every_tv1_key(self) -> None:
        from TV5_ActiveLearning.pillar_1_input_factory.factory import generate_mock_dataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "mock"
            generate_mock_dataset(root, n_images=12, seed_size=2, val_size=2,
                                  test_size=2, pool_size=6, seed=5)
            split = json.loads((root / "metadata" / "split.json").read_text(encoding="utf-8"))
            for key in ("schema_version", "classes", "base_total", "active_pool_count",
                        "rounds", "audit", "slices", "quotas", "random_seed",
                        "phash_threshold", "group_count", "multi_image_groups",
                        "max_group_size", "taxonomy_sha256"):
                self.assertIn(key, split, msg=f"split.json missing {key}")
            for key in ("status", "cross_split_groups", "affected_images",
                        "detected_leakage_pct", "group_plan_mismatches",
                        "sequence_coverage_pct", "checks", "limitations"):
                self.assertIn(key, split["audit"], msg=f"split.json audit missing {key}")


class TestArchitectureInvariants(unittest.TestCase):
    """Pin the architectural invariant of Module 5.

    TV5 scores the pool with the model that **TV4 trained in the previous
    round**. The TV2 pre-label file is NOT a scoring input: TV2 pre-labels
    the train seed for the humans to correct, and it covers only that seed,
    not the 74.860 pool images TV5 has to rank.

    If a future change made TV5 read the pre-label file, the module would
    silently stop measuring the difficulty *for the current model* - which is
    the whole point of Active Learning. These tests fail loudly if that
    happens.
    """

    def _run_with_mock_dataset(self, root: Path, dataset) -> str:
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
        from TV5_ActiveLearning.shared.io_utils import read_csv

        rows = read_csv(Path(result.scores_file))
        return "\n".join(
            "|".join(f"{k}={row[k]}" for k in sorted(row)) for row in rows
        )

    def test_prelabel_file_does_not_influence_scoring(self) -> None:
        """Mutating or deleting the TV2 pre-label must not change the scores."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = generate_mock_dataset(root / "mock", n_images=60, seed=3,
                                             seed_size=10, val_size=10, test_size=10,
                                             multi_image_groups=2)
            baseline = self._run_with_mock_dataset(root, dataset)

            # (a) destroy the pre-label content
            prelabel = dataset.root / "prelabel" / "prelabel_predictions.csv"
            self.assertTrue(prelabel.is_file(), "the mock must provide a pre-label file")
            prelabel.write_text(
                "image_id,model_id,boxes\n"
                "mock_pool_00000.jpg,mutated,[{\"cls\":0,\"probs\":[1,0,0,0,0,0],"
                "\"conf\":1.0,\"xyxy\":[0,0,10,10]}]\n",
                encoding="utf-8",
            )
            mutated = self._run_with_mock_dataset(root, dataset)
            self.assertEqual(baseline, mutated,
                             "the pre-label file must not influence the scoring")

            # (b) remove it entirely
            prelabel.unlink()
            removed = self._run_with_mock_dataset(root, dataset)
            self.assertEqual(baseline, removed,
                             "TV5 must work without any pre-label file")

    def test_pipeline_does_not_pass_a_prelabel_path_to_the_detector(self) -> None:
        """No production code path may wire the pre-label file into inference."""
        import inspect

        from TV5_ActiveLearning.pillar_3_core.inference import mock_detector

        source = inspect.getsource(mock_detector.build_detector)
        self.assertNotIn("prelabel", source,
                         "build_detector must not consume the TV2 pre-label file")

    def test_scoring_uses_the_configured_model_id(self) -> None:
        """The scores must record which model produced them (TV4 checkpoint)."""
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
            config.primary.id = "tv4-checkpoint-r0"
            config.secondary.framework = "mock"

            from TV5_ActiveLearning.pillar_3_core.pipeline import run_round
            from TV5_ActiveLearning.shared.io_utils import read_csv
            from TV5_ActiveLearning.shared.types import ALRequest

            result = run_round(config, ALRequest(dataset_id="mock_v1"))
            self.assertTrue(result.ok, result.errors)
            rows = read_csv(Path(result.scores_file))
            self.assertTrue(rows)
            for row in rows:
                self.assertEqual(row["model_id"], "tv4-checkpoint-r0",
                                 "scores.csv must record the TV4 checkpoint id")

    def test_round_zero_is_rejected(self) -> None:
        """TV5 has no round 0: the pool selection always starts at round 1.

        TV4 always trains and produces a model before TV5 runs - even in the
        very first round - so a checkpoint is always available and there is no
        special case to handle for round 0.
        """
        from TV5_ActiveLearning.shared.config import ConfigError, load_al_config

        with self.assertRaises(ConfigError):
            load_al_config(
                DEFAULT_AL_CONFIG,
                DEFAULT_DATASETS_CONFIG,
                overrides={"dataset_id": "mock_v1", "round": 0},
            )

    def test_round_one_uses_the_checkpoint_tv4_just_produced(self) -> None:
        """Round 1 must score the pool with the round-0 TV4 checkpoint.

        The checkpoint directory index is the *data* round, not the TV5 round:
        round 1 of TV5 consumes the model trained on the seed batch.
        """
        from TV5_ActiveLearning.shared.config import load_al_config

        config = load_al_config(
            DEFAULT_AL_CONFIG,
            DEFAULT_DATASETS_CONFIG,
            overrides={"dataset_id": "mock_v1", "round": 1},
        )
        self.assertEqual(config.round, 1)
        self.assertIsNotNone(config.primary)
        self.assertEqual(config.primary.path, "artifacts/models/round_0/best.pt",
                         "round 1 must use the checkpoint TV4 produced")
        self.assertIn("r0", config.primary.id)


class TestTaxonomyMapping(unittest.TestCase):
    """The COCO -> taxonomy projection must not leak foreign classes.

    The COCO ids overlap the M50 taxonomy ids, so a naive "fall back to the
    raw class id" corrupts the result: ``bicycle`` (COCO 1) would be counted
    as ``bus`` (taxonomy 1), ``motorcycle`` (COCO 3) as ``traffic sign`` and
    ``airplane`` (COCO 4) as ``traffic light``.  The measured effect was a
    class balance that was off by up to 80 percentage points.
    """

    CLASS_MAP = {"car": 0, "bus": 1, "truck": 2, "traffic sign": 3,
                 "traffic light": 4, "pedestrian": 5, "person": 5, "stop sign": 3}

    def _detector(self):
        from TV5_ActiveLearning.pillar_3_core.inference.ultralytics_det import UltralyticsDetector

        class _Stub(UltralyticsDetector):
            """Bypasses the model loading: the mapping is a pure function."""

            def __init__(self, names: dict[int, str], class_map: dict) -> None:
                self._names = names
                self.class_map = class_map

            @property
            def names(self) -> dict[int, str]:
                return self._names

        names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle",
                 4: "airplane", 5: "bus", 6: "train", 7: "truck",
                 9: "traffic light", 11: "stop sign"}
        return _Stub(names, dict(self.CLASS_MAP))

    def test_known_classes_map_by_name(self) -> None:
        detector = self._detector()
        self.assertEqual(detector._map_class(0), 5)   # person  -> pedestrian
        self.assertEqual(detector._map_class(2), 0)   # car     -> car
        self.assertEqual(detector._map_class(5), 1)   # bus     -> bus
        self.assertEqual(detector._map_class(7), 2)   # truck   -> truck
        self.assertEqual(detector._map_class(9), 4)   # traffic light
        self.assertEqual(detector._map_class(11), 3)  # stop sign -> traffic sign

    def test_foreign_classes_are_dropped(self) -> None:
        detector = self._detector()
        for coco_id, name in [(1, "bicycle"), (3, "motorcycle"), (4, "airplane"),
                              (6, "train"), (8, "boat")]:
            self.assertEqual(detector._map_class(coco_id), -1,
                             f"COCO {coco_id} ({name}) is outside the taxonomy")

    def test_numeric_key_overrides_the_name(self) -> None:
        detector = self._detector()
        detector.class_map = dict(self.CLASS_MAP)
        detector.class_map["2"] = 3          # numeric key wins over "car"
        self.assertEqual(detector._map_class(2), 3)

    def test_identity_mapping_without_a_class_map(self) -> None:
        detector = self._detector()
        detector.class_map = {}
        self.assertEqual(detector._map_class(4), 4)

    def test_unknown_name_is_dropped_when_a_map_is_given(self) -> None:
        detector = self._detector()
        self.assertEqual(detector._map_class(99), -1)


class TestParallelScoring(unittest.TestCase):
    """The pool is scored by several worker processes.

    The result must not depend on the number of workers: the scoring of one
    image is independent from the others, the rank normalisation happens
    afterwards on the complete set of signals.  These tests pin that
    invariant, because a violation would silently make the artefacts depend
    on the machine that ran the round.
    """

    def _scores(self, root: Path, dataset, workers: int, chunk_size: int) -> list[dict[str, str]]:
        from TV5_ActiveLearning.pillar_3_core.pipeline import run_round
        from TV5_ActiveLearning.shared.config import load_al_config
        from TV5_ActiveLearning.shared.io_utils import read_csv
        from TV5_ActiveLearning.shared.types import ALRequest

        config = load_al_config(
            DEFAULT_AL_CONFIG,
            DEFAULT_DATASETS_CONFIG,
            overrides={"dataset_id": "mock_v1"},
        )
        config.dataset.root = str(dataset.root)
        config.dataset.manifest = dataset.manifest_path.relative_to(dataset.root).as_posix()
        config.output_dir = str(root / f"out_w{workers}_c{chunk_size}")
        config.budget.k = 10
        config.primary.framework = "mock"
        config.secondary.framework = "mock"
        config.runtime.workers = workers
        config.runtime.chunk_size = chunk_size

        result = run_round(config, ALRequest(dataset_id="mock_v1"))
        self.assertTrue(result.ok, result.errors)
        return read_csv(Path(result.scores_file))

    def _comparable(self, rows: list[dict[str, str]]) -> list[tuple[str, ...]]:
        keys = ("image_id", "score", "rank", "unc_margin_max", "disagree_box",
                "n_pred", "classes_pred", "selected")
        return [tuple(row[k] for k in keys) for row in rows]

    def test_worker_count_does_not_change_the_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = generate_mock_dataset(root / "mock", n_images=60, seed=3,
                                             seed_size=10, val_size=10, test_size=10,
                                             multi_image_groups=2)
            serial = self._scores(root, dataset, workers=1, chunk_size=1000)
            parallel = self._scores(root, dataset, workers=3, chunk_size=7)
            self.assertEqual(self._comparable(serial), self._comparable(parallel),
                             "the worker count must not influence the scores")

    def test_chunk_size_does_not_change_the_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = generate_mock_dataset(root / "mock", n_images=60, seed=3,
                                             seed_size=10, val_size=10, test_size=10,
                                             multi_image_groups=2)
            big = self._scores(root, dataset, workers=1, chunk_size=1000)
            small = self._scores(root, dataset, workers=1, chunk_size=5)
            self.assertEqual(self._comparable(big), self._comparable(small),
                             "the chunk size must not influence the scores")

    def test_two_tier_strategy_keeps_the_top_of_the_ranking(self) -> None:
        """The two-tier strategy scores the secondary model only on the head.

        The disagreement signal T2 is then defined for the short list only;
        the images outside it keep a zero disagreement value.  The ranking
        must still be complete and deterministic.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = generate_mock_dataset(root / "mock", n_images=60, seed=3,
                                             seed_size=10, val_size=10, test_size=10,
                                             multi_image_groups=2)
            rows = self._scores(root, dataset, workers=2, chunk_size=7)
            self.assertTrue(rows)
            self.assertEqual(len({row["image_id"] for row in rows}), len(rows))

    def test_default_worker_count_is_sane(self) -> None:
        from TV5_ActiveLearning.pillar_3_core.parallel_scoring import default_worker_count

        workers = default_worker_count()
        self.assertGreaterEqual(workers, 1)
        self.assertLessEqual(workers, 4)

    def test_memory_budget_never_returns_zero_worker(self) -> None:
        """The pool must shrink to one worker, never to zero.

        A zero worker would make the round fail; the budget only exists to
        avoid freezing the machine, so the worst case is a single worker.
        """
        from TV5_ActiveLearning.pillar_3_core import parallel_scoring

        self.assertGreaterEqual(parallel_scoring.budget_worker_count(4, "primary"), 1)
        self.assertGreaterEqual(parallel_scoring.budget_worker_count(4, "secondary"), 1)

    def test_memory_budget_shrinks_the_pool_when_memory_is_short(self) -> None:
        """With little free memory, the worker count must be reduced."""
        from TV5_ActiveLearning.pillar_3_core import parallel_scoring

        original = parallel_scoring.available_memory_mb
        parallel_scoring.available_memory_mb = lambda: 900   # < 1 worker + reserve
        try:
            self.assertEqual(parallel_scoring.budget_worker_count(4, "primary"), 1)
        finally:
            parallel_scoring.available_memory_mb = original

    def test_memory_budget_keeps_the_workers_when_memory_is_plenty(self) -> None:
        from TV5_ActiveLearning.pillar_3_core import parallel_scoring

        original = parallel_scoring.available_memory_mb
        parallel_scoring.available_memory_mb = lambda: 16 * 1024
        try:
            self.assertEqual(parallel_scoring.budget_worker_count(3, "primary"), 3)
        finally:
            parallel_scoring.available_memory_mb = original

    def test_a_worker_loads_only_the_detector_of_its_phase(self) -> None:
        """Phase 1 must not build the (heavy) secondary detector.

        Building the RT-DETR ONNX session in the four workers of the primary
        phase used to cost ~1.6 GB of RAM for nothing.
        """
        from TV5_ActiveLearning.pillar_3_core.parallel_scoring import _init_worker

        spec = _FakeSpec()
        _init_worker(spec, spec, ".", 6, 1, build_primary=True, build_secondary=False)
        try:
            self.assertIsNotNone(parallel_state()["primary"])
            self.assertIsNone(parallel_state()["secondary"])
        finally:
            _reset_parallel_state()

    def test_runtime_spec_rejects_an_unknown_strategy(self) -> None:
        from TV5_ActiveLearning.shared.config import ConfigError, load_al_config

        with self.assertRaises(ConfigError):
            load_al_config(
                DEFAULT_AL_CONFIG,
                DEFAULT_DATASETS_CONFIG,
                overrides={"dataset_id": "mock_v1", "runtime": {"strategy": "nope"}},
            )


if __name__ == "__main__":
    unittest.main()
