#!/usr/bin/env python3
"""Select a fixed, reproducible batch from train_seed for round 0 pre-labeling.

- Reads dataset/metadata/data_manifest.csv (read-only; never edits it).
- Keeps rows of one split, drops rows whose image is missing on disk.
- At most ONE image per group_id (avoids near-duplicate / same-sequence frames).
- Stratifies by timeofday, then by weather inside each timeofday, using a tempered
  allocation (share ~ available**power; power=0.5 sits between proportional and uniform)
  so rare strata (night, snow, fog...) are not starved. Leftover quota is redistributed.
- Deterministic: sorted ids + random.Random(seed).

Example:
  python select_batch.py --manifest dataset/metadata/data_manifest.csv \
     --images-dir dataset/train_seed/images --split train_seed --n 500 --seed 42 \
     --out artifacts/prelabel/round_0/batch_r0.csv
"""
import argparse, csv, json, random
from collections import defaultdict, Counter
from pathlib import Path


def allocate(avail, total, power=0.5):
    """avail: {key: n_available}. Returns {key: quota}, sum = min(total, sum(avail)), quota <= avail."""
    total = min(total, sum(avail.values()))
    quota = {k: 0 for k in avail}
    open_keys = {k for k, v in avail.items() if v > 0}
    remaining = total
    while remaining > 0 and open_keys:
        w = {k: (avail[k] - quota[k]) ** power for k in open_keys}
        sw = sum(w.values())
        raw = {k: remaining * w[k] / sw for k in open_keys}
        add = {k: min(int(raw[k]), avail[k] - quota[k]) for k in open_keys}
        left = remaining - sum(add.values())
        # distribute the remainder by largest fractional part, respecting capacity
        for k in sorted(open_keys, key=lambda k: (raw[k] - int(raw[k]), k), reverse=True):
            if left <= 0:
                break
            if add[k] < avail[k] - quota[k]:
                add[k] += 1
                left -= 1
        for k in open_keys:
            quota[k] += add[k]
        remaining = total - sum(quota.values())
        open_keys = {k for k in open_keys if quota[k] < avail[k]}
        if sum(add.values()) == 0:
            break
    return quota


def select(rows, n, seed, power=0.5):
    rng = random.Random(seed)
    rows = sorted(rows, key=lambda r: r["image_id"])
    # one image per group_id (random but deterministic representative)
    by_group = defaultdict(list)
    for r in rows:
        by_group[r.get("group_id") or r["image_id"]].append(r)
    reps = [rng.choice(by_group[g]) for g in sorted(by_group)]

    tree = defaultdict(lambda: defaultdict(list))
    for r in reps:
        tree[r.get("timeofday") or "unknown"][r.get("weather") or "unknown"].append(r)

    q_tod = allocate({t: sum(len(v) for v in w.values()) for t, w in tree.items()}, n, power)
    chosen = []
    for t in sorted(tree):
        q_w = allocate({w: len(v) for w, v in tree[t].items()}, q_tod[t], power)
        for w in sorted(tree[t]):
            pool = sorted(tree[t][w], key=lambda r: r["image_id"])
            chosen += rng.sample(pool, q_w[w])
    return sorted(chosen, key=lambda r: r["image_id"]), len(reps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True); ap.add_argument("--images-dir", required=True)
    ap.add_argument("--split", default="train_seed"); ap.add_argument("--split-col", default="base_split")
    ap.add_argument("--n", type=int, default=500); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--power", type=float, default=0.5); ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    with open(a.manifest, newline="", encoding="utf-8") as f:
        allrows = list(csv.DictReader(f))
    vals = Counter(r[a.split_col] for r in allrows)
    rows = [r for r in allrows if r[a.split_col] == a.split]
    if not rows:
        raise SystemExit(f"no rows with {a.split_col}=={a.split!r}. Values present: {dict(vals)}")

    have = {p.name for p in Path(a.images_dir).rglob("*.jpg")}
    missing = [r["image_id"] for r in rows if r["image_id"] not in have]
    rows = [r for r in rows if r["image_id"] in have]
    if len(rows) < a.n:
        raise SystemExit(f"only {len(rows)} usable images (< {a.n}); missing on disk: {len(missing)}")

    chosen, n_groups = select(rows, a.n, a.seed, a.power)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["file_name", "image_path", "round", "split", "source", "timeofday", "weather", "scene", "group_id"]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in chosen:
            w.writerow(dict(file_name=r["image_id"], image_path=r.get("image_path", ""), round=a.round, split=a.split,
                            source="random_stratified", timeofday=r.get("timeofday", ""), weather=r.get("weather", ""),
                            scene=r.get("scene", ""), group_id=r.get("group_id", "")))
    summ = dict(seed=a.seed, n=len(chosen), power=a.power, split=a.split, usable=len(rows), groups=n_groups,
                missing_on_disk=len(missing),
                timeofday=dict(Counter(r["timeofday"] for r in chosen)),
                weather=dict(Counter(r["weather"] for r in chosen)),
                scene=dict(Counter(r["scene"] for r in chosen)))
    out.with_suffix(".summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
