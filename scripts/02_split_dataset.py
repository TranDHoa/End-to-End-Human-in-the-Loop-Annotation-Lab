"""Deterministic multi-label group-stratified split with exact quotas."""
from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
import random
import shutil
import sys
from typing import Any

from common import (SPLITS, copy_file, group_id, leakage_groups, parallel, read_json,
                    read_jsonl, taxonomy, workers_default, write_json)


def allocate(rows: list[dict[str, Any]], groups: list[list[int]], quotas: dict[str, int], seed: int) -> dict[int, str]:
    """Greedy multilabel stratification: balance class presence and instances.

    Non-singleton components first; singleton reserve permits exact capacities
    unless component packing itself is infeasible. Not a global optimum.
    """
    rng = random.Random(seed)
    n = len(rows)
    feats = [[int(c > 0) for c in row['counts']] + row['counts'] for row in rows]
    totals = [sum(f[k] for f in feats) for k in range(12)]
    targets = {s: [t * quotas[s] / n for t in totals] for s in SPLITS}
    current = {s: [0] * 12 for s in SPLITS}
    remain = quotas.copy()
    ties = {s: rng.random() for s in SPLITS}
    data = []
    for g in groups:
        f = [sum(feats[i][k] for i in g) for k in range(12)]
        rarity = min((totals[k] for k in range(6) if f[k] and totals[k]), default=n + 1)
        data.append((g, f, rarity, rng.random()))
    data.sort(key=lambda z: (len(z[0]) == 1, -len(z[0]), z[2], z[3]))
    result: dict[int, str] = {}
    for g, f, _, _ in data:
        eligible = [s for s in SPLITS if remain[s] >= len(g)]
        if not eligible:
            raise ValueError(f'Exact quotas infeasible for group of {len(g)} images; inspect groups/quotas')
        def score(s: str) -> tuple[float, float]:
            # Normalized deficits keep the small eval splits competitive.
            size_need = remain[s] / max(1, quotas[s])
            terms = []
            for k, v in enumerate(f):
                if v:
                    target = targets[s][k]
                    deficit = (target - current[s][k]) / max(1., target)
                    # Penalize overshoot, particularly for multi-image groups.
                    penalty = max(0., current[s][k] + v - target) / max(1., target)
                    terms.append((deficit - 0.5 * penalty) * (1.0 if k < 6 else 0.35))
            return (size_need + (sum(terms) / len(terms) if terms else 0.), ties[s])
        chosen = max(eligible, key=score)
        remain[chosen] -= len(g)
        for k in range(12):
            current[chosen][k] += f[k]
        result.update({i: chosen for i in g})
    if any(remain.values()):
        raise RuntimeError(f'Quota mismatch: {remain}')
    return result


def materialize(item: tuple[dict[str, Any], str], *, clean: Path, stage: Path, mode: str) -> None:
    row, split = item
    name = row['image_id']
    stem = Path(name).stem
    copy_file(clean / 'images' / name, stage / split / 'images' / name, mode)
    if split in ('val', 'test'):
        copy_file(clean / 'labels' / (stem + '.txt'), stage / split / 'labels' / (stem + '.txt'))
    else:
        copy_file(clean / 'labels' / (stem + '.txt'), stage / 'gt_labels' / split / 'labels' / (stem + '.txt'))
        copy_file(clean / 'original_json' / (stem + '.json'), stage / 'gt_labels' / split / 'original_json' / (stem + '.json'))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clean', type=Path, default=Path('.work/clean'))
    p.add_argument('--dataset', type=Path, default=Path('dataset'))
    p.add_argument('--classes', type=Path, default=Path('config/classes.json'))
    p.add_argument('--train-seed', type=int, default=2000)
    p.add_argument('--val', type=int, default=1000)
    p.add_argument('--test', type=int, default=2000)
    p.add_argument('--pool', type=int, default=74863, help='Use -1 explicitly to derive from accepted images')
    p.add_argument('--random-seed', type=int, default=42)
    p.add_argument('--phash-threshold', type=int, default=4)
    p.add_argument('--mode', choices=['copy', 'symlink'], default='copy')
    p.add_argument('--workers', type=int, default=workers_default())
    a = p.parse_args()
    _, _, digest = taxonomy(a.classes)
    summary = read_json(a.clean / 'summary.json')
    if digest != summary['taxonomy_sha256']:
        p.error('Taxonomy changed after cleaning; rebuild staging')
    rows = sorted(read_jsonl(a.clean / 'inventory.jsonl'), key=lambda r: r['image_id'])
    if len(rows) != summary['accepted'] or len({r['image_id'] for r in rows}) != len(rows):
        p.error('Invalid clean inventory')
    pool = len(rows) - a.train_seed - a.val - a.test if a.pool == -1 else a.pool
    quotas = dict(zip(SPLITS, (a.train_seed, a.val, a.test, pool)))
    if min(quotas.values()) < 1 or sum(quotas.values()) != len(rows):
        p.error(f'Expected {sum(quotas.values())} clean images, found {len(rows)}. Do not duplicate or invent images. Use --pool -1 only after approving revised counts.')
    if a.dataset.exists():
        p.error('Dataset already exists; refusing overwrite')
    groups = leakage_groups(rows, a.phash_threshold)
    assignments = allocate(rows, groups, quotas, a.random_seed)
    gids: dict[int, str] = {}
    for g in groups:
        gid = group_id(rows, g)
        for i in g:
            gids[i] = gid
    stage = a.dataset.with_name(a.dataset.name + '.building')
    if stage.exists():
        p.error(f'Stale staging directory: {stage}')
    stage.mkdir(parents=True)
    try:
        for s in SPLITS:
            (stage / s / 'images').mkdir(parents=True)
            if s in ('val', 'test'):
                (stage / s / 'labels').mkdir()
            else:
                for sub in ('labels', 'original_json'):
                    (stage / 'gt_labels' / s / sub).mkdir(parents=True)
        (stage / 'metadata').mkdir()
        fn = partial(materialize, clean=a.clean, stage=stage, mode=a.mode)
        for _ in parallel(fn, ((r, assignments[i]) for i, r in enumerate(rows)), a.workers, len(rows), 'Materialize split'):
            pass
        plan = {'random_seed': a.random_seed, 'algorithm': 'greedy_multilabel_group_v1', 'phash_threshold': a.phash_threshold,
                'quotas': quotas, 'taxonomy_sha256': digest, 'mode': a.mode,
                'group_count': len(groups), 'multi_image_groups': sum(len(g) > 1 for g in groups),
                'max_group_size': max(map(len, groups)),
                'assignments': {r['image_id']: {'split': assignments[i], 'group_id': gids[i]} for i, r in enumerate(rows)}}
        write_json(a.clean / 'split_plan.json', plan)
        stage.rename(a.dataset)
        print(f'Created {quotas}; {len(groups)} leakage groups; seed={a.random_seed}')
        if a.mode == 'symlink':
            print('Symlink mode is LOCAL ONLY; materialize with copy mode before DVC publication.')
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit(f'ERROR: {exc}')
