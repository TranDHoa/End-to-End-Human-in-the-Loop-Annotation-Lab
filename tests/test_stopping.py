"""The loop's stop rule (pipeline/stopping.py)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from pipeline import stopping as S  # noqa: E402


def cfg(**stop) -> dict:
    return {"selection": {"budget": 1000}, "stop": stop}


class StopRuleTest(unittest.TestCase):
    def test_defaults_match_the_project_config(self) -> None:
        import yaml

        real = yaml.safe_load((PROJECT / "pipeline" / "config.yaml").read_text(encoding="utf-8"))
        self.assertEqual(S.settings(real), S.DEFAULTS)

    def test_max_rounds_counts_round_zero(self) -> None:
        self.assertIsNone(S.last_round_known(3, cfg(max_rounds=5), 10**5))
        self.assertIn("max: 5 rounds", S.last_round_known(4, cfg(max_rounds=5), 10**5))

    def test_pool_smaller_than_one_budget(self) -> None:
        self.assertIsNone(S.last_round_known(0, cfg(), 1000))
        self.assertIn("pool: 999", S.last_round_known(0, cfg(), 999))

    def test_plateau_needs_every_recent_gain_below_min_gain(self) -> None:
        c = cfg(max_rounds=20, patience=2, min_gain=0.005)
        self.assertIsNone(S.stop_reason(1, {0: 0.10, 1: 0.101}, c, 10**5))  # only one gain so far
        self.assertIsNone(S.stop_reason(2, {0: 0.10, 1: 0.101, 2: 0.120}, c, 10**5))
        self.assertIsNone(S.stop_reason(3, {0: 0.10, 1: 0.101, 2: 0.120, 3: 0.124}, c, 10**5))
        reason = S.stop_reason(4, {0: 0.10, 1: 0.101, 2: 0.120, 3: 0.124, 4: 0.110}, c, 10**5)
        self.assertIn("plateau", reason)
        self.assertIn("+0.0040, -0.0140", reason)  # a drop counts as no progress

    def test_target_is_off_unless_set(self) -> None:
        self.assertIsNone(S.stop_reason(1, {0: 0.1, 1: 0.9}, cfg(max_rounds=9), 10**5))
        self.assertIn("target", S.stop_reason(1, {0: 0.1, 1: 0.36}, cfg(max_rounds=9, target_map50_95=0.35), 10**5))

    def test_best_round_is_by_val_and_later_on_a_tie(self) -> None:
        self.assertEqual(S.best_round({0: 0.1, 1: 0.3, 2: 0.3, 3: 0.2}), 2)
        with self.assertRaises(ValueError):
            S.best_round({})

    def test_bad_settings_are_refused(self) -> None:
        with self.assertRaises(ValueError):
            S.settings(cfg(max_rounds=0))

    def test_round_maps_reads_the_kaggle_stages_only(self) -> None:
        history = [{"round": 0, "stage": "prelabel", "images": 10}, {"round": 0, "stage": "kaggle", "map50_95": 0.2},
                   {"round": 1, "stage": "kaggle", "map50_95": None}]
        self.assertEqual(S.round_maps(history), {0: 0.2})


if __name__ == "__main__":
    unittest.main()
