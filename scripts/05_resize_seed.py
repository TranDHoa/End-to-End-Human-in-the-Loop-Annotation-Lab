"""Shrink the round 0 seed to N images that still cover every context; top up rare
contexts from the pool. Before round 0 is released only (split.json has no rounds).

Strata are the 3 x 6 (timeofday, weather) cells; every other image (an undefined value)
falls in one more cell, "other". Each cell gets
    floor_h = min(available_h, floor)
    n_h     = floor_h + (N - sum floor) * share_h      (share of seed + pool, largest remainder)
Inside a cell the seed images come first, in a seeded order, whole leakage groups only;
a cell the seed cannot fill is topped up from the pool. Rare scenes (parking lot, tunnel,
gas stations) get a minimum count first, counted inside their cell. Then, if fewer than
--bus-min seed images are flagged as showing a bus, flagged seed images are swapped in for
unflagged ones of the same cell, so the context mix does not move.

Bus flags come from the round 0 predictions (RT-DETR-L conf >= 0.5: on val 81% of the
flagged images do show a bus) or from TV1's ground truth (--gt-labels), never shown to
reviewers. Pool top-ups have no flag: they count as no bus.

Applying it changes the manifest only, no file moves:
  * chosen pool images: active_split train_seed (base_split and image_path stay pool)
  * seed images left out: label_status deferred (out of round 0 and out of the pool)
and records the plan in split.json["seed_resize"]. Without --apply it prints the plan.

  python scripts/05_resize_seed.py --size 400
  python scripts/05_resize_seed.py --size 400 --apply
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

from common import read_csv, read_json, write_csv, write_json

TIMES = ("daytime", "night", "dawn/dusk")
WEATHERS = ("clear", "overcast", "partly cloudy", "rainy", "snowy", "foggy")
RARE_SCENES = ("parking lot", "tunnel", "gas stations")
OTHER = ("other", "other")
BUS = 1


def cell(row: dict[str, str]) -> tuple[str, str]:
    key = (row["timeofday"], row["weather"])
    return key if key[0] in TIMES and key[1] in WEATHERS else OTHER


def order_key(seed: int, value: str) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode("utf-8")).hexdigest()


def allocate(available: dict[tuple[str, str], int], total: int, floor: int) -> dict[tuple[str, str], int]:
    """floor per cell, the rest by share; largest remainder makes the sum exact."""
    if total > sum(available.values()):
        raise ValueError(f"Only {sum(available.values())} images available, asked for {total}")
    base = {k: min(v, floor) for k, v in available.items()}
    rest = total - sum(base.values())
    if rest < 0:
        raise ValueError(f"{total} images cannot give {len(available)} cells a floor of {floor}")
    weight = sum(available.values())
    exact = {k: rest * v / weight for k, v in available.items()}
    alloc = {k: min(available[k], base[k] + int(exact[k])) for k in available}
    by_remainder = sorted(available, key=lambda k: (-(exact[k] - int(exact[k])), k))
    while sum(alloc.values()) < total:
        for k in by_remainder:
            if sum(alloc.values()) >= total:
                break
            if alloc[k] < available[k]:
                alloc[k] += 1
    return alloc


def plan(manifest: list[dict[str, str]], size: int, floor: int, scene_floor: int, bus_min: int,
         bus_flags: set[str], seed: int, use_pool: bool = True) -> dict[str, Any]:
    seed_rows = [r for r in manifest if r["active_split"] == "train_seed" and r["label_status"] == "unlabeled"]
    pool_rows = [r for r in manifest if r["active_split"] == "pool" and r["label_status"] == "unlabeled"
                 and use_pool]
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in manifest:
        groups[r["group_id"]].append(r)
    for rows, name in ((seed_rows, "seed"), (pool_rows, "pool")):
        split = {r["active_split"] for r in rows}
        mixed = [g for g in {r["group_id"] for r in rows} if {x["active_split"] for x in groups[g]} - split]
        if mixed:
            raise ValueError(f"{name} leakage groups span splits: {mixed[:5]}")
    source = {r["image_id"]: "seed" for r in seed_rows} | {r["image_id"]: "pool" for r in pool_rows}
    by_id = {r["image_id"]: r for r in seed_rows + pool_rows}
    gid = {i: r["group_id"] for i, r in by_id.items()}
    available = Counter(cell(r) for r in seed_rows + pool_rows)
    for t in TIMES:
        for w in WEATHERS:
            available.setdefault((t, w), 0)
    target = allocate(dict(available), size, floor)

    chosen: set[str] = set()
    used: Counter[tuple[str, str]] = Counter()

    def group_of(image_id: str) -> list[str]:
        return sorted(x["image_id"] for x in groups[gid[image_id]])

    def candidates(rows: list[dict[str, str]]) -> list[str]:
        """Group heads in a seeded order (a group is taken whole)."""
        heads = sorted({r["group_id"]: r["image_id"] for r in rows}.values(), key=lambda i: order_key(seed, gid[i]))
        return heads

    def take(image_id: str, room: dict[tuple[str, str], int] | None = None) -> bool:
        members = group_of(image_id)
        if chosen & set(members):
            return False
        need = Counter(cell(by_id[m]) for m in members)
        limit = room or target
        if any(used[k] + v > limit[k] for k, v in need.items()):
            return False
        chosen.update(members)
        used.update(need)
        return True

    # 1. rare scenes, seed first, counted inside their cells
    for scene in RARE_SCENES:
        for rows in (seed_rows, pool_rows):
            for head in candidates([r for r in rows if r["scene"] == scene]):
                if sum(1 for i in chosen if by_id[i]["scene"] == scene) >= scene_floor:
                    break
                take(head)
    # 2. every cell: seed first, then the pool
    for rows in (seed_rows, pool_rows):
        for head in candidates(rows):
            take(head)
    if len(chosen) != size:  # a group too big for the last free places: fill with singletons anywhere
        spare = {k: target[k] + (size - len(chosen)) for k in target}
        for rows in (seed_rows, pool_rows):
            for head in candidates([r for r in rows if len(groups[r["group_id"]]) == 1]):
                if len(chosen) >= size:
                    break
                take(head, spare)
    if len(chosen) != size:
        raise ValueError(f"Could not fill {size} images (got {len(chosen)})")

    # 3. buses: swap inside a cell, singletons only, never a rare-scene pick
    def flagged() -> int:
        return sum(1 for i in chosen if source[i] == "seed" and i in bus_flags)

    swaps = 0
    if bus_min:
        keep = {i for i in chosen if by_id[i]["scene"] in RARE_SCENES}
        for k in sorted(target, key=lambda c: -target[c]):
            if flagged() >= bus_min:
                break
            outs = [i for i in sorted(chosen, key=lambda i: order_key(seed, i))
                    if cell(by_id[i]) == k and source[i] == "seed" and i not in bus_flags
                    and i not in keep and len(groups[gid[i]]) == 1]
            ins = [r["image_id"] for r in seed_rows if cell(r) == k and r["image_id"] in bus_flags
                   and r["image_id"] not in chosen and len(groups[r["group_id"]]) == 1]
            for out, new in zip(outs, sorted(ins, key=lambda i: order_key(seed, i))):
                if flagged() >= bus_min:
                    break
                chosen.discard(out)
                chosen.add(new)
                swaps += 1
        if flagged() < bus_min:
            raise ValueError(f"Only {flagged()} bus-flagged seed images reachable, need {bus_min}")

    picked = [by_id[i] for i in sorted(chosen)]
    return {
        "chosen": sorted(chosen),
        "from_seed": sorted(i for i in chosen if source[i] == "seed"),
        "from_pool": sorted(i for i in chosen if source[i] == "pool"),
        "deferred": sorted(r["image_id"] for r in seed_rows if r["image_id"] not in chosen),
        "target": {f"{k[0]}/{k[1]}": v for k, v in sorted(target.items())},
        "cells": {f"{k[0]}/{k[1]}": v for k, v in sorted(Counter(cell(r) for r in picked).items())},
        "available": {f"{k[0]}/{k[1]}": v for k, v in sorted(available.items())},
        "scenes": dict(Counter(r["scene"] for r in picked).most_common()),
        "timeofday": dict(Counter(r["timeofday"] for r in picked).most_common()),
        "weather": dict(Counter(r["weather"] for r in picked).most_common()),
        "bus_flagged": flagged(),
        "bus_swaps": swaps,
    }


def check(result: dict[str, Any], size: int, floor: int, scene_floor: int, bus_min: int,
          pool_scenes: Counter[str]) -> list[str]:
    problems = []
    if len(result["chosen"]) != size:
        problems.append(f"{len(result['chosen'])} images, expected {size}")
    for key, have in result["available"].items():
        if key != "other/other" and result["cells"].get(key, 0) < min(floor, have):
            problems.append(f"cell {key}: {result['cells'].get(key, 0)} < {min(floor, have)}")
    for scene in RARE_SCENES:
        need = min(scene_floor, pool_scenes[scene])
        if result["scenes"].get(scene, 0) < need:
            problems.append(f"scene {scene}: {result['scenes'].get(scene, 0)} < {need}")
    if result["bus_flagged"] < bus_min:
        problems.append(f"bus-flagged {result['bus_flagged']} < {bus_min}")
    return problems


def bus_flags_from_predictions(path: Path, conf: float) -> set[str]:
    images = read_json(path)["images"]
    return {name for name, entry in images.items()
            if any(b["cls"] == BUS and b["conf"] >= conf for b in entry["boxes"])}


def bus_flags_from_gt(labels: Path) -> set[str]:
    return {f.stem + ".jpg" for f in labels.glob("*.txt")
            if any(line.split()[:1] == [str(BUS)] for line in f.read_text(encoding="utf-8").splitlines())}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", type=Path, default=Path("dataset"))
    p.add_argument("--size", type=int, required=True)
    p.add_argument("--floor", type=int, default=10, help="images per (timeofday, weather) cell, at least")
    p.add_argument("--scene-floor", type=int, default=10, help="images per rare scene, at least")
    p.add_argument("--bus-min", type=int, default=75, help="seed images flagged as showing a bus, at least")
    p.add_argument("--predictions", type=Path, default=Path("artifacts/predictions/round_0/predictions_aux.json"),
                   help="round 0 RT-DETR-L predictions used to flag buses")
    p.add_argument("--bus-conf", type=float, default=0.5)
    p.add_argument("--gt-labels", type=Path, help="TV1's seed YOLO labels; used instead of --predictions")
    p.add_argument("--seed-only", action="store_true",
                   help="choose from the seed alone (no pool top-ups: for when the pool images are not available)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--apply", action="store_true", help="write the manifest and split.json")
    a = p.parse_args()
    meta = a.dataset / "metadata"
    split = read_json(meta / "split.json")
    if split.get("rounds"):
        p.error("Round 0 is already released; the seed can no longer change")
    if "seed_resize" in split:
        p.error(f"The seed was already resized ({split['seed_resize']['size']} images)")
    manifest = read_csv(meta / "data_manifest.csv")
    if a.gt_labels:
        flags, flag_source = bus_flags_from_gt(a.gt_labels), f"gt_labels:{a.gt_labels.as_posix()}"
    else:
        flags = bus_flags_from_predictions(a.predictions, a.bus_conf)
        flag_source = f"predictions:{a.predictions.as_posix()}:cls{BUS}>={a.bus_conf}"
    result = plan(manifest, a.size, a.floor, a.scene_floor, a.bus_min, flags, a.seed, not a.seed_only)
    sources = ("train_seed",) if a.seed_only else ("train_seed", "pool")
    pool_scenes = Counter(r["scene"] for r in manifest
                          if r["active_split"] in sources and r["label_status"] == "unlabeled")
    problems = check(result, a.size, a.floor, a.scene_floor, a.bus_min, pool_scenes)

    print(f"{a.size} images: {len(result['from_seed'])} from the seed, {len(result['from_pool'])} from the pool; "
          f"{len(result['deferred'])} seed images deferred")
    print(f"{'cell':26s}{'available':>10s}{'target':>8s}{'chosen':>8s}")
    for key in result["available"]:
        print(f"{key:26s}{result['available'][key]:10d}{result['target'][key]:8d}{result['cells'].get(key, 0):8d}")
    print("timeofday:", result["timeofday"])
    print("weather:  ", result["weather"])
    print("scene:    ", result["scenes"])
    print(f"bus-flagged seed images: {result['bus_flagged']} (min {a.bus_min}, {result['bus_swaps']} swaps; {flag_source})")
    if problems:
        sys.exit("ERROR: " + "; ".join(problems))
    if not a.apply:
        print("Plan only. Run again with --apply to write the manifest.")
        return

    pool_ids, deferred = set(result["from_pool"]), set(result["deferred"])
    for r in manifest:
        if r["image_id"] in pool_ids:
            r["active_split"] = "train_seed"
        elif r["image_id"] in deferred:
            r["label_status"] = "deferred"
    split["active_pool_count"] = sum(r["active_split"] == "pool" and r["label_status"] == "unlabeled" for r in manifest)
    split["seed_resize"] = {
        "size": a.size, "seed_only": a.seed_only, "floor": a.floor, "scene_floor": a.scene_floor, "bus_min": a.bus_min,
        "bus_flag_source": flag_source, "bus_flagged": result["bus_flagged"], "seed": a.seed,
        "from_seed": len(result["from_seed"]), "from_pool": len(result["from_pool"]),
        "deferred": len(result["deferred"]), "cells": result["cells"], "scenes": result["scenes"],
        "pool_images": result["from_pool"],
    }
    write_csv(meta / "data_manifest.csv", manifest, list(manifest[0]))
    write_json(meta / "split.json", split)
    print(json.dumps({k: split["seed_resize"][k] for k in ("size", "from_seed", "from_pool", "deferred")}))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit(f"ERROR: {exc}")
