"""Publish reviewed YOLO labels as immutable AL deltas; update logical pool."""
from __future__ import annotations

import argparse
import csv
from functools import partial
from pathlib import Path
import shutil
import sys
from typing import Any

from common import (atomic_text, copy_file, file_md5, parallel, read_csv, read_json,
                    taxonomy, validate_yolo, workers_default, write_csv, write_json)


def selected_names(path: Path) -> list[str]:
    if path.suffix.lower() == '.csv':
        values = [r['image_id'] for r in read_csv(path)]
    else:
        values = [line.strip() for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    names = [v.strip().casefold() for v in values]
    if not names or len(names) != len(set(names)) or any(Path(n).name != n or not n.endswith('.jpg') for n in names):
        raise ValueError('Selection must contain unique canonical image_id filenames (.jpg), no paths')
    return sorted(names)


def package(row: dict[str, str], *, root: Path, labels: Path, stage: Path) -> tuple[str, list[int]]:
    name = row['image_id']
    stem = Path(name).stem
    source = root / row['base_split'] / 'images' / name
    if file_md5(source) != row['md5']:
        raise ValueError(f'Image differs from base manifest: {name}')
    lab = labels / (stem + '.txt')
    counts = validate_yolo(lab)
    copy_file(source, stage / 'images' / name)
    copy_file(lab, stage / 'labels' / lab.name)
    return name, counts


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--round', type=int, required=True, help='0 = all reviewed seed, 1+ = pool selection')
    p.add_argument('--selected', type=Path, required=True, help='CSV image_id column or newline-separated filenames')
    p.add_argument('--labels', type=Path, required=True, help='QC-approved YOLO .txt files; empty file means reviewed negative')
    p.add_argument('--dataset', type=Path, default=Path('dataset'))
    p.add_argument('--classes', type=Path, default=Path('config/classes.json'))
    p.add_argument('--workers', type=int, default=workers_default())
    a = p.parse_args()
    if a.round < 0:
        p.error('Round must be nonnegative')
    names, _, digest = taxonomy(a.classes)
    root = a.dataset
    meta = root / 'metadata'
    split = read_json(meta / 'split.json')
    if split['audit']['status'] != 'PASS' or split['taxonomy_sha256'] != digest:
        p.error('Base audit or taxonomy invalid')
    rounds = split['rounds']
    if [r['round'] for r in rounds] != list(range(len(rounds))):
        p.error('Non-contiguous previous rounds')
    if a.round != len(rounds):
        p.error(f'Expected next round {len(rounds)}; round 0 must be reviewed seed')
    target = root / f'round_{a.round}'
    stage = root / f'round_{a.round}.building'
    backup = root / f'.round_{a.round}_metadata_backup'
    if any(x.exists() for x in (target, stage, backup)):
        p.error('Round or transaction leftovers exist; recover before retrying')
    selected = set(selected_names(a.selected))
    manifest = read_csv(meta / 'data_manifest.csv')
    by_id = {r['image_id']: r for r in manifest}
    if len(by_id) != len(manifest) or len(manifest) != split['base_total']:
        p.error('Manifest integrity failure')
    source_split = 'train_seed' if a.round == 0 else 'pool'
    available = {r['image_id'] for r in manifest if r['active_split'] == source_split and r['label_status'] == 'unlabeled'}
    if not selected <= available:
        p.error(f'Not available / already selected / evaluation: {sorted(selected-available)[:10]}')
    if a.round == 0 and selected != available:
        p.error('Round 0 must include all seed images, including reviewed negatives')
    groups = {by_id[n]['group_id'] for n in selected}
    required = {n for n in available if by_id[n]['group_id'] in groups}
    if selected != required:
        p.error(f'Select whole leakage groups; missing: {sorted(required-selected)[:10]}')
    expected_labels = {Path(n).stem + '.txt' for n in selected}
    actual_labels = {f.name for f in a.labels.iterdir() if f.is_file()}
    if actual_labels != expected_labels or any(not f.is_file() for f in a.labels.iterdir()):
        p.error(f'Labels do not match selection: missing={sorted(expected_labels-actual_labels)[:10]}, extra={sorted(actual_labels-expected_labels)[:10]}')
    distribution = read_csv(meta / 'class_distribution.csv')
    stage.mkdir()
    (stage / 'images').mkdir()
    (stage / 'labels').mkdir()
    installed = False
    try:
        fn = partial(package, root=root, labels=a.labels, stage=stage)
        results = list(parallel(fn, (by_id[n] for n in sorted(selected)), a.workers, len(selected), 'Package reviewed round'))
        for name, _ in results:
            row = by_id[name]
            row.update(active_split='train', selected_round=str(a.round), label_status='reviewed',
                       image_path=f'round_{a.round}/images/{name}', label_path=f'round_{a.round}/labels/{Path(name).stem}.txt')
        round_info: dict[str, Any] = {'round': a.round, 'source_split': source_split, 'images': len(selected), 'label_source': 'human_reviewed',
                                      'instances': {name: sum(c[i] for _, c in results) for i, name in enumerate(names)}}
        write_json(stage / 'round.json', round_info)
        write_csv(stage / 'selection.csv', ({'image_id': n} for n in sorted(selected)), ['image_id'])
        split['rounds'].append(round_info)
        split['active_pool_count'] = sum(r['active_split'] == 'pool' for r in manifest)
        split['active_train_count'] = sum(r['active_split'] == 'train' for r in manifest)
        for i, name in enumerate(names):
            presence = sum(c[i] > 0 for _, c in results)
            distribution.append({'split': f'round_{a.round}', 'label_source': 'human_reviewed', 'class_id': str(i), 'class_name': name,
                                 'images': str(len(selected)), 'images_with_class': str(presence), 'instances': str(round_info['instances'][name]),
                                 'image_presence_pct': f'{100*presence/len(selected):.4f}', 'global_presence_pct': '', 'deviation_pp': ''})
        # Back up metadata before moving the round. Single writer only; backup
        # survives process kill and allows explicit manual recovery.
        backup.mkdir()
        for name in ('data_manifest.csv', 'class_distribution.csv', 'split.json'):
            copy_file(meta / name, backup / name)
        stage.rename(target)
        installed = True
        write_csv(meta / 'data_manifest.csv', manifest, list(manifest[0]))
        write_csv(meta / 'class_distribution.csv', distribution, list(distribution[0]))
        write_json(meta / 'split.json', split)
    except BaseException:
        if installed:
            for name in ('data_manifest.csv', 'class_distribution.csv', 'split.json'):
                shutil.copyfile(backup / name, meta / name)
            shutil.rmtree(target)
        shutil.rmtree(stage, ignore_errors=True)
        shutil.rmtree(backup, ignore_errors=True)
        raise
    shutil.rmtree(backup)
    path = root.as_posix()
    commands = f'''# Run at Git root; local cache is sufficient; no remote required.
# Review git status before committing. Optional backup: dvc push -r local_backup <targets>.
dvc add "{path}/round_{a.round}" "{path}/metadata"
git add "{path}/round_{a.round}.dvc" "{path}/metadata.dvc" "{path}/.gitignore"
python scripts/preflight_dvc.py --staged
git diff --cached --stat
git commit -m "data: release AL round {a.round}"
git tag -a al-round-{a.round:02d} -m "AL round {a.round}"
'''
    output = Path('.work') / f'release_round_{a.round}.txt'
    atomic_text(output, commands)
    print(f'Round {a.round}: {len(selected)} images; active pool={split["active_pool_count"]}; commands: {output}\n{commands}')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(f'ERROR: {exc}')
