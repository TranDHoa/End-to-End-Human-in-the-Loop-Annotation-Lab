"""When the active-learning loop ends (pipeline/config.yaml `stop:`).

After round N is trained, the loop stops at the first of:
  target    YOLO26n val mAP50-95 reached stop.target_map50_95 (off when null)
  max       N + 1 rounds trained, N + 1 = stop.max_rounds
  plateau   val mAP50-95 gained less than stop.min_gain in each of the last stop.patience rounds
  pool      fewer unlabeled pool images left than one round's budget

Only val decides. The test set is used once, after the stop, on the round with the best
val mAP50-95 (later round on a tie: same score, more labels).
"""
from __future__ import annotations

from typing import Any

DEFAULTS: dict[str, Any] = {"max_rounds": 3, "min_gain": 0.005, "patience": 2, "target_map50_95": None}


def settings(cfg: dict[str, Any]) -> dict[str, Any]:
    stop = {**DEFAULTS, **(cfg.get("stop") or {})}
    if int(stop["max_rounds"]) < 1 or int(stop["patience"]) < 1:
        raise ValueError(f"stop.max_rounds and stop.patience must be >= 1, got {stop}")
    return stop


def round_maps(history: list[dict[str, Any]]) -> dict[int, float]:
    """YOLO26n val mAP50-95 of every trained round, from the loop's history."""
    return {int(h["round"]): float(h["map50_95"]) for h in history
            if h.get("stage") == "kaggle" and h.get("map50_95") is not None}


def last_round_known(n: int, cfg: dict[str, Any], pool_left: int) -> str | None:
    """Reasons known before round N trains: then round N+1 is not mined at all."""
    stop = settings(cfg)
    if n + 1 >= int(stop["max_rounds"]):
        return f"max: {n + 1} rounds trained (stop.max_rounds = {stop['max_rounds']})"
    budget = (cfg.get("selection") or {}).get("budget")
    if budget is not None and pool_left < int(budget):
        return f"pool: {pool_left} unlabeled pool images left, one round needs {budget}"
    return None


def stop_reason(n: int, maps: dict[int, float], cfg: dict[str, Any], pool_left: int) -> str | None:
    stop = settings(cfg)
    target = stop["target_map50_95"]
    if target is not None and n in maps and maps[n] >= float(target):
        return f"target: val mAP50-95 {maps[n]:.4f} >= {float(target):.4f}"
    known = last_round_known(n, cfg, pool_left)
    if known:
        return known
    patience, min_gain = int(stop["patience"]), float(stop["min_gain"])
    rounds = range(n - patience + 1, n + 1)
    if n >= patience and all(r in maps and r - 1 in maps for r in rounds):
        gains = [maps[r] - maps[r - 1] for r in rounds]
        if all(g < min_gain for g in gains):
            shown = ", ".join(f"{g:+.4f}" for g in gains)
            return f"plateau: val mAP50-95 gained {shown} in the last {patience} rounds (< {min_gain})"
    return None


def best_round(maps: dict[int, float]) -> int:
    if not maps:
        raise ValueError("No trained round has a val mAP50-95")
    return max(maps, key=lambda r: (maps[r], r))
