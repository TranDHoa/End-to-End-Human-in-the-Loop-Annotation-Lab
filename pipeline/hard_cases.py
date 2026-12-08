#!/usr/bin/env python3
"""Pick the images of the next round from one pool shard.

Both detectors were trained on the same reviewed data (YOLO26n = the project's model,
RT-DETR-L = second opinion), so where they disagree the image is genuinely hard, not
just new to an untrained model. Per image:

  disagreement  boxes only one model sees, and same object with different classes,
                weighted by confidence and divided by (objects + 1) so a busy street
                does not win just by having many cars
  uncertainty   share of YOLO26n boxes whose confidence is borderline (default 0.25-0.60)
  score         weighted percentile ranks of both signals within the shard

Selection (budget B, control fraction c):
  1. control: c*B images drawn at random (seeded) from the shard - an unbiased sample,
     so the QC edit rate on them is the model's real error on unseen data;
  2. hard: the rest of B by score, whole leakage groups only, at most `context_cap` of
     them from one (timeofday, weather) so hard cases do not all come from one condition.

Inputs are per-model prediction files in TV2's format ({"images": {file: {w, h, boxes}}},
pixel xyxy, project class ids). Standard library only: it runs inside the Kaggle kernel.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

DEFAULTS: dict[str, Any] = {
    "budget": 1000,
    "control_fraction": 0.10,
    "context_cap": 0.40,
    "weights": {"disagreement": 0.6, "uncertainty": 0.4},
    "match_iou": 0.5,
    "min_conf": 0.25,
    "borderline": [0.25, 0.60],
}
SCORE_FIELDS = ["image_id", "group_id", "timeofday", "weather", "scene", "objects", "only_main",
                "only_aux", "class_mismatch", "borderline", "disagreement", "uncertainty",
                "disagreement_rank", "uncertainty_rank", "score", "selected", "reason"]


# ---------------------------------------------------------------- signals
def iou(a: dict[str, float], b: dict[str, float]) -> float:
    iw = min(a["x2"], b["x2"]) - max(a["x1"], b["x1"])
    ih = min(a["y2"], b["y2"]) - max(a["y1"], b["y1"])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"]) + (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]) - inter
    return inter / union if union > 0 else 0.0


def image_signals(main: list[dict[str, Any]], aux: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    """Disagreement between the two models and borderline confidence of the main model."""
    a = [b for b in main if b["conf"] >= cfg["min_conf"]]
    b = [x for x in aux if x["conf"] >= cfg["min_conf"]]
    pairs = sorted(((iou(p, q), i, j) for i, p in enumerate(a) for j, q in enumerate(b)), reverse=True)
    used_a: set[int] = set()
    used_b: set[int] = set()
    mismatch_weight = 0.0
    mismatches = 0
    for overlap, i, j in pairs:
        if overlap < cfg["match_iou"]:
            break
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        if a[i]["cls"] != b[j]["cls"]:
            mismatches += 1
            mismatch_weight += min(a[i]["conf"], b[j]["conf"])
    only_a = [p for i, p in enumerate(a) if i not in used_a]
    only_b = [q for j, q in enumerate(b) if j not in used_b]
    objects = len(used_a) + len(only_a) + len(only_b)
    disagreement = (sum(p["conf"] for p in only_a) + sum(q["conf"] for q in only_b) + mismatch_weight) / (objects + 1)
    low, high = cfg["borderline"]
    seen = [p for p in main if p["conf"] >= low]
    borderline = sum(1 for p in seen if p["conf"] < high)
    return {
        "objects": objects, "only_main": len(only_a), "only_aux": len(only_b),
        "class_mismatch": mismatches, "borderline": borderline,
        "disagreement": round(disagreement, 6), "uncertainty": round(borderline / (len(seen) + 1), 6),
    }


def percentile_ranks(values: list[float]) -> list[float]:
    """0..1, ties share their mean rank (so the many zero-signal images tie at the bottom)."""
    if not values:
        return []
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        mean_rank = (start + end) / 2
        for k in range(start, end + 1):
            ranks[order[k]] = mean_rank / max(len(values) - 1, 1)
        start = end + 1
    return ranks


def score_candidates(
    candidates: list[dict[str, str]],
    main_preds: dict[str, dict[str, Any]],
    aux_preds: dict[str, dict[str, Any]],
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    missing = [c["image_id"] for c in candidates if c["image_id"] not in main_preds or c["image_id"] not in aux_preds]
    if missing:
        raise ValueError(f"{len(missing)} candidate images have no prediction, e.g. {missing[:5]}")
    rows = []
    for cand in candidates:
        signals = image_signals(main_preds[cand["image_id"]]["boxes"], aux_preds[cand["image_id"]]["boxes"], cfg)
        rows.append({key: cand.get(key, "") for key in ("image_id", "group_id", "timeofday", "weather", "scene")}
                    | signals)
    d_rank = percentile_ranks([r["disagreement"] for r in rows])
    u_rank = percentile_ranks([r["uncertainty"] for r in rows])
    w = cfg["weights"]
    for row, dr, ur in zip(rows, d_rank, u_rank):
        row["disagreement_rank"] = round(dr, 6)
        row["uncertainty_rank"] = round(ur, 6)
        row["score"] = round(w["disagreement"] * dr + w["uncertainty"] * ur, 6)
        row["selected"] = 0
        row["reason"] = ""
    return rows


# ---------------------------------------------------------------- selection
def seeded_order(keys: list[str], seed: str) -> list[str]:
    return sorted(keys, key=lambda k: hashlib.sha256(f"{seed}:{k}".encode("utf-8")).hexdigest())


def select(rows: list[dict[str, Any]], cfg: dict[str, Any], seed: str) -> list[dict[str, Any]]:
    """Mark rows selected (whole groups); returns the selected rows. Never exceeds the budget."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row)
    budget = min(cfg["budget"], len(rows))
    control_budget = round(budget * cfg["control_fraction"])
    taken: set[str] = set()
    count = 0

    def take(group_id: str, reason: str) -> None:
        nonlocal count
        for row in groups[group_id]:
            row["selected"] = 1
            row["reason"] = reason
        taken.add(group_id)
        count += len(groups[group_id])

    for group_id in seeded_order(list(groups), seed):  # 1. random control
        if count >= control_budget:
            break
        if count + len(groups[group_id]) <= control_budget:
            take(group_id, "control_random")

    hard_budget = budget - count
    cap = max(1, int(cfg["context_cap"] * hard_budget))
    by_score = sorted((g for g in groups if g not in taken),
                      key=lambda g: (-max(r["score"] for r in groups[g]), g))
    context_of = lambda g: f"{groups[g][0]['timeofday']}/{groups[g][0]['weather']}"
    used: Counter[str] = Counter()
    for capped in (True, False):  # second pass without the cap if the cap left room
        for group_id in by_score:
            if count >= budget:
                break
            if group_id in taken or count + len(groups[group_id]) > budget:
                continue
            size = len(groups[group_id])
            if capped and used[context_of(group_id)] + size > cap:
                continue
            used[context_of(group_id)] += size
            take(group_id, "hard" if capped else "hard_uncapped")
    return [row for row in rows if row["selected"]]


def mining_report(rows: list[dict[str, Any]], selected: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    """How the models behave on this unseen shard, and what was picked."""
    n = len(rows) or 1
    by_context: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_context[f"{row['timeofday']}/{row['weather']}"].append(row)
    hard = [r for r in selected if r["reason"].startswith("hard")]
    control = [r for r in selected if r["reason"] == "control_random"]
    mean = lambda items, key: round(sum(r[key] for r in items) / len(items), 4) if items else None
    return {
        "candidates": len(rows),
        "selected": len(selected),
        "hard": len(hard),
        "control_random": len(control),
        "config": cfg,
        "unseen_data": {  # the shard has never been trained on: this is how strange it is to the models
            "images_where_models_disagree": round(sum(1 for r in rows if r["disagreement"] > 0) / n, 4),
            "mean_disagreement": mean(rows, "disagreement"),
            "mean_uncertainty": mean(rows, "uncertainty"),
            "boxes_only_main": sum(r["only_main"] for r in rows),
            "boxes_only_aux": sum(r["only_aux"] for r in rows),
            "class_mismatches": sum(r["class_mismatch"] for r in rows),
            "by_context": {key: {"images": len(items), "mean_disagreement": mean(items, "disagreement"),
                                 "mean_uncertainty": mean(items, "uncertainty")}
                           for key, items in sorted(by_context.items(), key=lambda kv: -len(kv[1]))},
        },
        "selected_mean_score": {"hard": mean(hard, "score"), "control_random": mean(control, "score")},
        "selected_contexts": dict(Counter(f"{r['timeofday']}/{r['weather']}" for r in hard).most_common()),
    }


# ---------------------------------------------------------------- IO
def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_predictions(path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["images"]


def shard_candidates(shards_csv: Path, shard: int, manifest_csv: Path | None) -> list[dict[str, str]]:
    """Shard rows still unlabeled in the pool (earlier rounds removed their images)."""
    rows = [r for r in read_csv(shards_csv) if int(r["shard"]) == shard]
    if manifest_csv is not None:
        open_pool = {r["image_id"] for r in read_csv(manifest_csv)
                     if r["active_split"] == "pool" and r["label_status"] == "unlabeled"}
        rows = [r for r in rows if r["image_id"] in open_pool]
    return rows


def mine(
    candidates: list[dict[str, str]],
    main_preds: dict[str, dict[str, Any]],
    aux_preds: dict[str, dict[str, Any]],
    out_dir: Path,
    cfg: dict[str, Any],
    seed: str,
) -> dict[str, Any]:
    rows = score_candidates(candidates, main_preds, aux_preds, cfg)
    selected = select(rows, cfg, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "selected_images.csv", sorted(selected, key=lambda r: r["image_id"]),
              ["image_id", "group_id", "reason", "score"])
    write_csv(out_dir / "scores.csv", sorted(rows, key=lambda r: -r["score"]), SCORE_FIELDS)
    report = mining_report(rows, selected, cfg)
    (out_dir / "mining_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shards", type=Path, required=True, help="pool_shards.csv")
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--manifest", type=Path, help="current manifest: drop images no longer in the pool")
    parser.add_argument("--main", type=Path, required=True, help="YOLO26n predictions (TV2 format)")
    parser.add_argument("--aux", type=Path, required=True, help="RT-DETR-L predictions (TV2 format)")
    parser.add_argument("--round", type=int, required=True, help="the round being selected (>= 1)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="JSON with selection settings (defaults built in)")
    args = parser.parse_args(argv)
    cfg = dict(DEFAULTS)
    if args.config:
        cfg.update(json.loads(args.config.read_text(encoding="utf-8")))
    report = mine(shard_candidates(args.shards, args.shard, args.manifest), load_predictions(args.main),
                  load_predictions(args.aux), args.out, cfg, seed=f"round-{args.round}")
    print(json.dumps({k: report[k] for k in ("candidates", "selected", "hard", "control_random")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
