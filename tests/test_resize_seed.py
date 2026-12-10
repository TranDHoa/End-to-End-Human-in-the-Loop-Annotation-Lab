from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
sys.path.insert(0, str(PROJECT / "TV2_Prelabel" / "scripts"))

_spec = importlib.util.spec_from_file_location("resize_seed", PROJECT / "scripts" / "05_resize_seed.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

import run_prelabel_round as R  # noqa: E402


def row(i: int, split: str, tod: str = "daytime", weather: str = "clear", scene: str = "city street",
        group: str | None = None) -> dict[str, str]:
    name = f"{split}{i:05d}.jpg"
    return {"image_id": name, "base_split": split, "active_split": split, "label_status": "unlabeled",
            "group_id": group or name, "timeofday": tod, "weather": weather, "scene": scene,
            "image_path": f"{split}/images/{name}"}


def world() -> list[dict[str, str]]:
    rows = [row(i, "train_seed") for i in range(150)]
    rows += [row(150 + i, "train_seed", "night", "rainy") for i in range(60)]
    rows += [row(i, "pool") for i in range(400)]
    rows += [row(400 + i, "pool", "night", "foggy") for i in range(12)]  # the seed has no fog
    rows += [row(500 + i, "pool", scene="tunnel") for i in range(3)]
    rows += [row(600 + i, "pool", "night", "rainy", group="g-pair") for i in range(2)]
    rows += [row(700 + i, "val") for i in range(5)]
    return rows


class AllocateTest(unittest.TestCase):
    def test_floor_then_share_sums_exactly(self) -> None:
        alloc = S.allocate({("a", "x"): 1000, ("b", "x"): 30, ("c", "x"): 4}, 50, 10)
        self.assertEqual(sum(alloc.values()), 50)
        self.assertEqual(alloc[("c", "x")], 4)  # a cell never gets more than it has
        self.assertGreaterEqual(alloc[("b", "x")], 10)
        self.assertGreater(alloc[("a", "x")], alloc[("b", "x")])

    def test_too_small_for_the_floors(self) -> None:
        with self.assertRaises(ValueError):
            S.allocate({("a", "x"): 100, ("b", "x"): 100}, 15, 10)


class PlanTest(unittest.TestCase):
    def test_covers_rare_cells_from_the_pool_and_defers_the_rest(self) -> None:
        manifest = world()
        result = S.plan(manifest, 60, 5, 3, 0, set(), 7)
        chosen = set(result["chosen"])
        by_id = {r["image_id"]: r for r in manifest}
        self.assertEqual(len(chosen), 60)
        self.assertGreaterEqual(result["cells"]["night/foggy"], 5)  # only the pool has fog
        self.assertEqual(result["scenes"]["tunnel"], 3)
        self.assertTrue(all(by_id[i]["active_split"] in ("train_seed", "pool") for i in chosen))
        self.assertEqual(set(result["from_seed"]) | set(result["deferred"]),
                         {r["image_id"] for r in manifest if r["active_split"] == "train_seed"})
        pair = {r["image_id"] for r in manifest if r["group_id"] == "g-pair"}
        self.assertIn(len(pair & chosen), (0, 2))  # leakage groups stay whole
        self.assertEqual(S.check(result, 60, 5, 3, 0, Counter(r["scene"] for r in manifest)), [])

    def test_deterministic(self) -> None:
        self.assertEqual(S.plan(world(), 60, 5, 3, 0, set(), 7)["chosen"],
                         S.plan(world(), 60, 5, 3, 0, set(), 7)["chosen"])

    def test_bus_swaps_keep_the_context_mix(self) -> None:
        manifest = world()
        flags = {f"train_seed{i:05d}.jpg" for i in range(100, 150)}
        plain = S.plan(manifest, 60, 5, 3, 0, set(), 7)
        swapped = S.plan(manifest, 60, 5, 3, 20, flags, 7)
        self.assertGreaterEqual(swapped["bus_flagged"], 20)
        self.assertGreater(swapped["bus_swaps"], 0)
        self.assertEqual(plain["cells"], swapped["cells"])

    def test_seed_only_never_takes_pool_images(self) -> None:
        result = S.plan(world(), 60, 5, 3, 0, set(), 7, use_pool=False)
        self.assertEqual(result["from_pool"], [])
        self.assertEqual(len(result["chosen"]), 60)
        self.assertNotIn("night/foggy", result["cells"])  # the seed has no fog: nothing to take

    def test_not_enough_buses(self) -> None:
        with self.assertRaises(ValueError):
            S.plan(world(), 60, 5, 3, 20, {"train_seed00001.jpg"}, 7)


class ImagesDirTest(unittest.TestCase):
    def test_mixed_seed_is_gathered_outside_the_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            rows = [row(1, "train_seed"), row(2, "pool")]
            rows[1]["active_split"] = "train_seed"
            for r in rows:
                (root / r["image_path"]).parent.mkdir(parents=True, exist_ok=True)
                (root / r["image_path"]).write_bytes(r["image_id"].encode())
            only_seed = R.round_images_dir(root, rows[:1], 0)
            self.assertEqual(only_seed, root / "train_seed" / "images")
            mixed = R.round_images_dir(root, rows, 0)
            self.assertEqual(mixed, Path(tmp) / ".work" / "prelabel_images_r0")
            self.assertEqual(sorted(p.name for p in mixed.iterdir()), sorted(r["image_id"] for r in rows))
            (root / rows[1]["image_path"]).unlink()
            with self.assertRaises(R.RoundError):
                R.round_images_dir(root, rows, 0)


if __name__ == "__main__":
    unittest.main()
