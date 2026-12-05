"""Validate BDD detection JSON and images; create a private clean staging area."""
from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

from PIL import Image
from common import (IMAGE_EXTENSIONS, file_md5, image_hashes, parallel, read_csv,
                    read_json, taxonomy, workers_default, write_json, write_jsonl, write_csv)


def annotation_rows(paths: list[Path]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    files = sorted({f for p in paths for f in (p.rglob('*.json') if p.is_dir() else [p])})
    if not files:
        raise ValueError('No annotation JSON files')
    for file in files:
        obj = read_json(file)
        rows = obj if isinstance(obj, list) else [obj]
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get('name'), str):
                raise ValueError(f'Unsupported BDD frame format: {file}')
            name = Path(row['name']).name.casefold()
            if name in result:
                raise ValueError(f'Duplicate annotation filename: {name}')
            result[name] = row
    return result


def convert_labels(row: dict[str, Any], aliases: dict[str, int], width: int,
                   height: int) -> tuple[str, list[int], Counter[str]]:
    labels = row.get('labels')
    if not isinstance(labels, list):
        raise ValueError('Missing labels array (unlabeled is not a negative image)')
    counts = [0] * 6
    issues: Counter[str] = Counter()
    lines: list[str] = []
    seen: set[str] = set()
    for obj in labels:
        if not isinstance(obj, dict) or not isinstance(obj.get('category'), str):
            raise ValueError('Invalid category record')
        cls = aliases.get(obj['category'].strip().casefold())
        if cls is None:
            issues['excluded_category'] += 1
            continue
        try:
            box = obj['box2d']
            a, b, c, d = [float(box[k]) for k in ('x1', 'y1', 'x2', 'y2')]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError('Malformed target bbox') from exc
        if not all(math.isfinite(v) for v in (a, b, c, d)) or c <= a or d <= b:
            raise ValueError('Invalid target bbox')
        x1, y1, x2, y2 = max(0., a), max(0., b), min(float(width), c), min(float(height), d)
        if x2 <= x1 or y2 <= y1:
            raise ValueError('Target bbox outside image')
        if (x1, y1, x2, y2) != (a, b, c, d):
            issues['clipped_bbox'] += 1
        xywh = ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
                (x2 - x1) / width, (y2 - y1) / height)
        vals = [f'{v:.10f}' for v in xywh]
        if float(vals[2]) <= 0 or float(vals[3]) <= 0:
            raise ValueError('Target bbox too small for serialization')
        line = f'{cls} ' + ' '.join(vals)
        if line in seen:
            issues['duplicate_bbox_removed'] += 1
            continue
        seen.add(line)
        lines.append(line)
        counts[cls] += 1
    return '\n'.join(lines) + ('\n' if lines else ''), counts, issues


def process(item: tuple[Path, dict[str, Any] | None], *, stage: Path,
            aliases: dict[str, int], size: tuple[int, int], quality: int,
            sequences: dict[str, str]) -> dict[str, Any]:
    path, row = item
    name = path.stem.casefold() + '.jpg'
    dest = stage / 'images' / name
    label = stage / 'labels' / (Path(name).stem + '.txt')
    original = stage / 'original_json' / (Path(name).stem + '.json')
    try:
        if row is None:
            raise ValueError('missing_annotation')
        source_md5 = file_md5(path)
        try:
            with Image.open(path) as im:
                im.verify()
            with Image.open(path) as im:
                im.load()
                if im.getexif().get(274, 1) != 1:
                    raise ValueError('Nonstandard EXIF orientation; manual review required')
                w, h = im.size
                text, counts, issues = convert_labels(row, aliases, w, h)
                rgb = im.convert('RGB')
                if rgb.size != size:
                    rgb = rgb.resize(size, Image.Resampling.LANCZOS)
                rgb.save(dest, format='JPEG', quality=quality, subsampling=0, optimize=False)
        except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
            raise ValueError(f'corrupt_or_unreadable_image: {exc}') from exc
        hashes = image_hashes(dest)
        label.write_text(text, encoding='utf-8', newline='\n')
        write_json(original, row)
        attrs = row.get('attributes') or {}
        if not isinstance(attrs, dict):
            raise ValueError('Invalid frame attributes')
        seq = sequences.get(path.name.casefold(), '') or str(row.get('videoName') or row.get('video_id') or row.get('sequence_id') or row.get('sequenceId') or '')
        if seq.casefold() in {'undefined', 'unknown', 'none', 'null'}:
            seq = ''
        # Explicit sequence IDs only, never scene category as group ID.
        import hashlib
        seq = hashlib.sha256(seq.strip().casefold().encode()).hexdigest() if seq.strip() else ''
        return {'ok': True, 'image_id': name, 'source_name': path.name, 'source_md5': source_md5,
                'source_width': w, 'source_height': h, 'scene': str(attrs.get('scene') or 'unknown'),
                'timeofday': str(attrs.get('timeofday') or 'unknown'), 'weather': str(attrs.get('weather') or 'unknown'),
                'sequence_id': seq, 'counts': counts, 'issues': dict(issues), **hashes}
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        for f in (dest, label, original):
            f.unlink(missing_ok=True)
        return {'ok': False, 'source_name': path.name, 'reason': str(exc)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images', type=Path, nargs='+', required=True, help='Labeled image directories (not official unlabeled test)')
    p.add_argument('--annotations', type=Path, nargs='+', required=True)
    p.add_argument('--classes', type=Path, default=Path('config/classes.json'))
    p.add_argument('--out', type=Path, default=Path('.work/clean'))
    p.add_argument('--sequence-map', type=Path, help='Optional CSV: filename,sequence_id')
    p.add_argument('--width', type=int, default=1280)
    p.add_argument('--height', type=int, default=720)
    p.add_argument('--jpeg-quality', type=int, default=95)
    p.add_argument('--workers', type=int, default=workers_default())
    a = p.parse_args()
    names, aliases, digest = taxonomy(a.classes)
    if min(a.width, a.height) < 1 or not 1 <= a.jpeg_quality <= 100:
        p.error('Invalid image size or quality')
    if a.out.exists():
        p.error(f'Output exists: {a.out}; use a new staging path')
    annotations = annotation_rows(a.annotations)
    if any(not root.is_dir() for root in a.images):
        p.error('Every --images path must exist and be a directory')
    files = sorted({f.resolve() for root in a.images for f in root.rglob('*') if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS}, key=lambda x: (x.name.casefold(), str(x)))
    if not files:
        p.error('No image files found')
    stems = Counter(f.stem.casefold() for f in files)
    collisions = [s for s, n in stems.items() if n > 1]
    if collisions:
        p.error(f'Filename/stem collisions; resolve before processing: {collisions[:10]}')
    sequences: dict[str, str] = {}
    if a.sequence_map:
        for row in read_csv(a.sequence_map):
            key = Path(row['filename']).name.casefold()
            val = row['sequence_id'].strip()
            if key in sequences and sequences[key] != val:
                p.error(f'Conflicting sequence ID: {key}')
            sequences[key] = val
    stage = a.out.with_name(a.out.name + '.building')
    if stage.exists():
        p.error(f'Stale staging directory: {stage}')
    for sub in ('images', 'labels', 'original_json'):
        (stage / sub).mkdir(parents=True, exist_ok=True)
    try:
        task = partial(process, stage=stage, aliases=aliases, size=(a.width, a.height), quality=a.jpeg_quality, sequences=sequences)
        good: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        indexes: dict[str, dict[str, str]] = {k: {} for k in ('source_md5', 'md5', 'pixel_md5')}
        issues: Counter[str] = Counter()
        for row in parallel(task, ((f, annotations.get(f.name.casefold())) for f in files), a.workers, len(files), 'Validate & clean'):
            if not row.pop('ok'):
                rejected.append(row)
                continue
            match = next((indexes[k][row[k]] for k in indexes if row[k] in indexes[k]), None)
            if match is not None:
                # Keep first deterministic representative. Conflicting labels are
                # flagged for manual review in the private log.
                conflict = file_md5(stage / 'labels' / (Path(row['image_id']).stem + '.txt')) != file_md5(stage / 'labels' / (Path(match).stem + '.txt'))
                rejected.append({'source_name': row['source_name'], 'reason': 'exact_duplicate_label_conflict' if conflict else 'exact_duplicate', 'duplicate_of': match})
                for sub, ext in [('images', '.jpg'), ('labels', '.txt'), ('original_json', '.json')]:
                    (stage / sub / (Path(row['image_id']).stem + ext)).unlink()
                continue
            for k in indexes:
                indexes[k][row[k]] = row['image_id']
            issues.update(row['issues'])
            good.append(row)
        write_jsonl(stage / 'inventory.jsonl', good)
        write_csv(stage / 'rejections.csv', rejected, ['source_name', 'reason', 'duplicate_of'])
        unmatched = sorted(set(annotations) - {f.name.casefold() for f in files})
        write_json(stage / 'unmatched_annotations.json', unmatched)
        summary = {'input_images': len(files), 'input_annotations': len(annotations), 'accepted': len(good),
                   'rejected': len(rejected), 'exact_duplicates': sum(r['reason'].startswith('exact_duplicate') for r in rejected),
                   'rejection_counts': dict(Counter(r['reason'].split(':')[0] for r in rejected)),
                   'unmatched_annotations': len(unmatched), 'label_actions': dict(issues),
                   'classes': names, 'taxonomy_sha256': digest, 'width': a.width, 'height': a.height,
                   'jpeg_quality': a.jpeg_quality, 'near_duplicates': 'grouped in step 02, not deleted'}
        write_json(stage / 'summary.json', summary)
        stage.rename(a.out)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(f'ERROR: {exc}')
