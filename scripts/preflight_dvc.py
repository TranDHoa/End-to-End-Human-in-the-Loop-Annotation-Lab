"""Owner-side gate before tracking initial dataset, plus Git staged-file guard."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

from common import read_json, taxonomy


def check_dataset() -> None:
    root = Path('dataset')
    meta = root / 'metadata'
    split = read_json(meta / 'split.json')
    _, _, digest = taxonomy(Path('config/classes.json'))
    if split['audit']['status'] != 'PASS' or split['taxonomy_sha256'] != digest:
        raise ValueError('Base audit/taxonomy not approved')
    if split['mode'] != 'copy':
        raise ValueError('DVC publication requires copy mode, not external symlinks')
    for s in ('train_seed', 'val', 'test', 'pool', 'gt_labels', 'metadata'):
        path = root / s
        if not path.is_dir() or path.is_symlink():
            raise ValueError(f'Missing or linked target {path}')
        if any(p.is_symlink() for p in path.rglob('*')):
            raise ValueError(f'Symlink detected in {path}')
    for s in ('train_seed', 'pool', 'val', 'test'):
        allowed = {'images', 'labels'} if s in ('val', 'test') else {'images'}
        if {p.name for p in (root / s).iterdir()} != allowed:
            raise ValueError(f'Unexpected payload in {s}')
        if any(not p.is_file() or p.suffix.lower() != '.jpg' for p in (root / s / 'images').iterdir()):
            raise ValueError(f'Non-image payload in {s}')
        if s in ('val', 'test') and any(not p.is_file() or p.suffix != '.txt' for p in (root / s / 'labels').iterdir()):
            raise ValueError(f'Non-YOLO payload in {s}')
    if {p.name for p in meta.iterdir()} != {'data_manifest.csv', 'split.json', 'class_distribution.csv'}:
        raise ValueError('Unexpected metadata payload')
    # Always keep DVC ignore rules explicit, even if DVC notices root ignore.
    ignore = root / '.gitignore'
    existing = ignore.read_text(encoding='utf-8') if ignore.exists() else ''
    for s in ('train_seed', 'val', 'test', 'pool', 'gt_labels', 'metadata', 'round_*'):
        rule = '/' + s + '/'
        if rule not in existing.splitlines():
            existing += ('\n' if existing and not existing.endswith('\n') else '') + rule + '\n'
    ignore.write_text(existing, encoding='utf-8')


def staged_guard() -> None:
    raw = subprocess.check_output(['git', 'diff', '--cached', '--name-only', '--diff-filter=ACMR', '-z'])
    forbidden = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff', '.gif', '.pt', '.pth', '.onnx', '.zip', '.tar', '.gz', '.csv', '.jsonl', '.npy', '.npz', '.parquet', '.txt'}
    for name in os.fsdecode(raw).split('\0'):
        if not name:
            continue
        p = Path(name)
        if name.startswith('dataset/') and not (len(p.parts) == 2 and (p.suffix == '.dvc' or p.name == '.gitignore')):
            raise ValueError(f'Raw dataset staged: {name}')
        if p.parts[0] in ('raw', '.work', 'outputs', '.venv') or any(part in ('labels', 'gt_labels', 'original_json') for part in p.parts):
            raise ValueError(f'Restricted file staged: {name}')
        if name.startswith('.dvc/') and name not in ('.dvc/config', '.dvc/.gitignore', '.dvc/README.md'):
            raise ValueError(f'Private DVC file staged: {name}')
        if p.suffix.lower() in forbidden and name != 'requirements.txt':
            raise ValueError(f'Data file staged: {name}')
        if p.name.startswith('.env') and p.name != '.env.example' or p.name == 'credentials.json' or p.name.startswith('service-account'):
            raise ValueError(f'Potential secret staged: {name}')
        size = int(subprocess.check_output(['git', 'cat-file', '-s', ':' + name]).strip())
        if size > 5 * 1024 * 1024:
            raise ValueError(f'Large Git blob staged: {name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--staged', action='store_true')
    args = parser.parse_args()
    try:
        staged_guard() if args.staged else check_dataset()
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f'ERROR: {exc}')
