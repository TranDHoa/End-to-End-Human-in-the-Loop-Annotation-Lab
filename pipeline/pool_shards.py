#!/usr/bin/env python3
"""Split the unlabeled pool into shards; round r >= 1 mines hard cases in one shard.

Shards are stratified: each has about the same mix of (timeofday, weather, scene) as the
whole pool, so every round sees every kind of scene. A leakage group never spans two
shards, so a selection can always take whole groups (TV1's release rule). Deterministic
for a given manifest and seed. Standard library only (it also runs inside Kaggle).

  python pipeline/pool_shards.py --manifest dataset/metadata/data_manifest.csv \
      --output artifacts/pipeline/pool_shards.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

FIELDS = ["image_id", "group_id", "shard", "timeofday", "weather", "scene"]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def unlabeled_pool(manifest: list[dict[str, str]]) -> list[dict[str, str]]:
    return [r for r in manifest if r["active_split"] == "pool" and r["label_status"] == "unlabeled"]


def stratum(row: dict[str, str]) -> tuple[str, str, str]:
    return tuple((row.get(key) or "undefined").strip().lower() for key in ("timeofday", "weather", "scene"))


def stable_key(seed: int, value: str) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode("utf-8")).hexdigest()


def build_shards(pool: list[dict[str, str]], shard_size: int, seed: int) -> list[dict[str, Any]]:
    """Assign every pool image a shard number 0..S-1 (S = ceil(pool / shard_size))."""
    if shard_size < 1:
        raise ValueError("shard_size must be positive")
    if not pool:
        return []
    count = math.ceil(len(pool) / shard_size)
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in pool:
        groups[row["group_id"]].append(row)
    by_stratum: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for group_id, members in groups.items():
        # a group's stratum is that of its first image by id: deterministic
        by_stratum[stratum(min(members, key=lambda r: r["image_id"]))].append(group_id)

    total = [0] * count
    per_stratum: dict[tuple[str, str, str], list[int]] = {}
    assignment: dict[str, int] = {}
    # big strata first, groups in a seeded random order inside each stratum
    for key in sorted(by_stratum, key=lambda k: (-len(by_stratum[k]), k)):
        counts = per_stratum.setdefault(key, [0] * count)
        for group_id in sorted(by_stratum[key], key=lambda g: stable_key(seed, g)):
            size = len(groups[group_id])
            shard = min(range(count), key=lambda s: (counts[s], total[s], s))
            assignment[group_id] = shard
            counts[shard] += size
            total[shard] += size

    rows = []
    for row in sorted(pool, key=lambda r: r["image_id"]):
        timeofday, weather, scene = stratum(row)
        rows.append({"image_id": row["image_id"], "group_id": row["group_id"],
                     "shard": assignment[row["group_id"]], "timeofday": timeofday,
                     "weather": weather, "scene": scene})
    return rows


def shard_for_round(round_number: int, shard_count: int) -> int:
    """Round 1 mines shard 0, round 2 shard 1, ...; after the last shard it wraps around
    (selected images have left the pool, so a revisited shard holds only leftovers)."""
    if round_number < 1:
        raise ValueError("Round 0 is the seed; hard-case mining starts at round 1")
    return (round_number - 1) % shard_count


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    sizes = Counter(row["shard"] for row in rows)
    mix = defaultdict(Counter)
    for row in rows:
        mix[row["shard"]][f"{row['timeofday']}/{row['weather']}"] += 1
    return {
        "images": len(rows),
        "shards": len(sizes),
        "shard_sizes": [sizes[s] for s in sorted(sizes)],
        "top_contexts_per_shard": {str(s): mix[s].most_common(3) for s in sorted(mix)},
    }


def write_shards(path: Path, rows: list[dict[str, Any]], meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=Path("dataset/metadata/data_manifest.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/pipeline/pool_shards.csv"))
    parser.add_argument("--shard-size", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    manifest_bytes = args.manifest.read_bytes()
    rows = build_shards(unlabeled_pool(read_rows(args.manifest)), args.shard_size, args.seed)
    meta = {"manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "shard_size": args.shard_size, "seed": args.seed, **summary(rows)}
    write_shards(args.output, rows, meta)
    print(json.dumps({k: meta[k] for k in ("images", "shards", "shard_sizes")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
