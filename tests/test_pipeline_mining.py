"""Pool shards and hard-case mining (pipeline/pool_shards.py, pipeline/hard_cases.py)."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from pipeline import hard_cases as H  # noqa: E402
from pipeline import pool_shards as S  # noqa: E402


def box(cls: int, conf: float, x: float, y: float, size: float = 20.0) -> dict:
    return {"cls": cls, "conf": conf, "x1": x, "y1": y, "x2": x + size, "y2": y + size}


def pool_rows(n: int, group_every: int = 0) -> list[dict[str, str]]:
    """Every `group_every`-th pair of images is one leakage group; group members are near
    duplicates, so they share the context of the group's first image (as in BDD100K)."""
    rows = []
    for i in range(n):
        paired = group_every and i % group_every < 2
        first = i - (i % group_every) if paired else i
        rows.append({"image_id": f"{i:05d}.jpg", "group_id": f"g{first}", "active_split": "pool",
                     "label_status": "unlabeled", "timeofday": ["daytime", "night"][first % 2],
                     "weather": ["clear", "rainy", "snowy"][first % 3], "scene": "city street"})
    return rows


class PoolShardsTest(unittest.TestCase):
    def test_shards_are_balanced_stratified_and_keep_groups(self) -> None:
        rows = pool_rows(1000, group_every=10)
        rows.append({**rows[0], "image_id": "labeled.jpg", "label_status": "reviewed"})
        shards = S.build_shards(S.unlabeled_pool(rows), shard_size=300, seed=1)
        self.assertEqual(len(shards), 1000)  # the reviewed image is not in the pool
        sizes = Counter(r["shard"] for r in shards)
        self.assertEqual(len(sizes), 4)
        self.assertLessEqual(max(sizes.values()) - min(sizes.values()), 2)
        where = defaultdict(set)
        for r in shards:
            where[r["group_id"]].add(r["shard"])
        self.assertTrue(all(len(s) == 1 for s in where.values()))
        night = [sum(1 for r in shards if r["shard"] == s and r["timeofday"] == "night") for s in sizes]
        self.assertLessEqual(max(night) - min(night), 3)
        self.assertEqual(shards, S.build_shards(S.unlabeled_pool(rows), 300, 1))  # deterministic
        self.assertEqual([S.shard_for_round(r, 4) for r in (1, 2, 4, 5)], [0, 1, 3, 0])
        with self.assertRaises(ValueError):
            S.shard_for_round(0, 4)


class SignalsTest(unittest.TestCase):
    cfg = H.DEFAULTS

    def test_agreement_scores_zero_and_disagreement_counts(self) -> None:
        same = [box(0, 0.9, 0, 0), box(4, 0.8, 100, 100)]
        self.assertEqual(H.image_signals(same, same, self.cfg)["disagreement"], 0.0)
        main = [box(0, 0.9, 0, 0), box(5, 0.7, 200, 200)]           # pedestrian only YOLO sees
        aux = [box(2, 0.8, 0, 0), box(3, 0.6, 400, 400)]            # car vs truck; sign only RT-DETR sees
        s = H.image_signals(main, aux, self.cfg)
        self.assertEqual((s["only_main"], s["only_aux"], s["class_mismatch"], s["objects"]), (1, 1, 1, 3))
        self.assertAlmostEqual(s["disagreement"], (0.7 + 0.6 + 0.8) / 4)
        weak = H.image_signals([box(0, 0.1, 0, 0)], [], self.cfg)  # below min_conf: ignored
        self.assertEqual(weak["disagreement"], 0.0)

    def test_uncertainty_counts_borderline_main_boxes(self) -> None:
        s = H.image_signals([box(0, 0.3, 0, 0), box(0, 0.5, 50, 0), box(0, 0.9, 100, 0)], [], self.cfg)
        self.assertEqual(s["borderline"], 2)
        self.assertAlmostEqual(s["uncertainty"], 2 / 4)

    def test_percentile_ranks_share_ties(self) -> None:
        self.assertEqual(H.percentile_ranks([0, 0, 5, 9]), [1 / 6, 1 / 6, 2 / 3, 1.0])
        self.assertEqual(H.percentile_ranks([]), [])


class SelectionTest(unittest.TestCase):
    def make(self, n: int = 200) -> tuple[list, dict, dict]:
        candidates = pool_rows(n, group_every=10)
        main, aux = {}, {}
        for i, c in enumerate(candidates):
            hard = i % 4 == 0  # every 4th image: the models disagree
            main[c["image_id"]] = {"boxes": [box(0, 0.9, 0, 0)] + ([box(5, 0.8, 100, 100)] if hard else [])}
            aux[c["image_id"]] = {"boxes": [box(0, 0.9, 0, 0)]}
        return candidates, main, aux

    def test_budget_control_groups_and_cap(self) -> None:
        candidates, main, aux = self.make()
        cfg = {**H.DEFAULTS, "budget": 40, "control_fraction": 0.1, "context_cap": 0.4}
        rows = H.score_candidates(candidates, main, aux, cfg)
        selected = H.select(rows, cfg, seed="round-1")
        self.assertLessEqual(len(selected), 40)
        self.assertGreaterEqual(len(selected), 39)
        reasons = Counter(r["reason"] for r in selected)
        self.assertEqual(reasons["control_random"], 4)
        chosen = {r["image_id"] for r in selected}
        for group in {r["group_id"] for r in selected}:  # whole groups only
            self.assertTrue(all(r["image_id"] in chosen for r in rows if r["group_id"] == group))
        hard = [r for r in selected if r["reason"] == "hard"]
        hard_groups = defaultdict(list)
        for r in hard:
            hard_groups[r["group_id"]].append(r)
        # the disagreeing images win; a partner in the same group comes along with zero signal
        self.assertTrue(all(max(m["disagreement"] for m in g) > 0 for g in hard_groups.values()))
        per_context = Counter(f"{r['timeofday']}/{r['weather']}" for r in hard)
        self.assertLessEqual(max(per_context.values()), int(0.4 * 36))
        again = H.select(H.score_candidates(candidates, main, aux, cfg), cfg, seed="round-1")
        self.assertEqual({r["image_id"] for r in again}, chosen)  # deterministic

    def test_missing_prediction_is_an_error(self) -> None:
        candidates, main, aux = self.make(10)
        del aux[candidates[3]["image_id"]]
        with self.assertRaisesRegex(ValueError, "no prediction"):
            H.score_candidates(candidates, main, aux, H.DEFAULTS)

    def test_cli_writes_selection_for_tv1_and_tv2(self) -> None:
        candidates, main, aux = self.make(60)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shards = [{**c, "shard": 0} for c in candidates] + [{**candidates[0], "image_id": "other.jpg", "shard": 1}]
            H.write_csv(root / "pool_shards.csv", shards, S.FIELDS)
            H.write_csv(root / "manifest.csv", candidates[1:], list(candidates[0]))  # first image already labeled
            for name, preds in (("main.json", main), ("aux.json", aux)):
                (root / name).write_text(json.dumps({"images": preds}), encoding="utf-8")
            (root / "cfg.json").write_text(json.dumps({"budget": 20}), encoding="utf-8")
            H.main(["--shards", str(root / "pool_shards.csv"), "--shard", "0", "--manifest", str(root / "manifest.csv"),
                    "--main", str(root / "main.json"), "--aux", str(root / "aux.json"), "--round", "1",
                    "--out", str(root / "out"), "--config", str(root / "cfg.json")])
            with (root / "out" / "selected_images.csv").open(newline="", encoding="utf-8") as stream:
                selected = list(csv.DictReader(stream))
            report = json.loads((root / "out" / "mining_report.json").read_text(encoding="utf-8"))
        self.assertLessEqual(len(selected), 20)
        self.assertNotIn(candidates[0]["image_id"], {r["image_id"] for r in selected})
        self.assertEqual(report["candidates"], 59)
        self.assertIn("images_where_models_disagree", report["unseen_data"])


if __name__ == "__main__":
    unittest.main()
