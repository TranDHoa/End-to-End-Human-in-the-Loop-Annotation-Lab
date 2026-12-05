"""Independently hash the materialized base splits, audit, and release metadata."""
from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path
import sys
from typing import Any

from common import (SPLITS, atomic_text, file_md5, group_id, image_hashes, leakage_groups,
                    parallel, read_json, read_jsonl, taxonomy, validate_yolo,
                    workers_default, write_csv, write_json)

FIELDS = ['image_id', 'base_split', 'active_split', 'selected_round', 'image_path', 'label_path',
          'label_status', 'group_id', 'md5', 'pixel_md5', 'phash', 'width', 'height',
          'scene', 'timeofday', 'weather', 'sequence_id']
DIST_FIELDS = ['split', 'label_source', 'class_id', 'class_name', 'images', 'images_with_class',
               'instances', 'image_presence_pct', 'global_presence_pct', 'deviation_pp']


def inspect(item: tuple[dict[str, Any], str], *, root: Path, clean: Path) -> dict[str, Any]:
    record, split = item
    name = record['image_id']
    stem = Path(name).stem
    actual = image_hashes(root / split / 'images' / name)
    for key, value in actual.items():
        if value != record[key]:
            raise ValueError(f'Image content changed: {split}/{name} ({key})')
    label = (root / split / 'labels' if split in ('val', 'test') else root / 'gt_labels' / split / 'labels') / (stem + '.txt')
    if validate_yolo(label) != record['counts'] or file_md5(label) != file_md5(clean / 'labels' / label.name):
        raise ValueError(f'Label mismatch: {split}/{name}')
    if split in ('train_seed', 'pool'):
        original = root / 'gt_labels' / split / 'original_json' / (stem + '.json')
        if file_md5(original) != file_md5(clean / 'original_json' / original.name):
            raise ValueError(f'Original GT changed: {name}')
    return {**record, **actual, 'split': split}


def distribution(rows: list[dict[str, Any]], names: list[str]) -> list[dict[str, Any]]:
    overall = [sum(r['counts'][i] > 0 for r in rows) / len(rows) * 100 for i in range(6)]
    output = []
    for s in SPLITS:
        members = [r for r in rows if r['split'] == s]
        for i, name in enumerate(names):
            presence = sum(r['counts'][i] > 0 for r in members)
            pct = presence / len(members) * 100
            output.append(dict(zip(DIST_FIELDS, [s, 'original_gt_aggregate', i, name, len(members), presence,
                          sum(r['counts'][i] for r in members), round(pct, 4), round(overall[i], 4), round(pct - overall[i], 4)])))
    return output


def check_files(folder: Path, expected: set[str]) -> None:
    if not folder.is_dir():
        raise ValueError(f'Missing directory: {folder}')
    actual = {f.name for f in folder.iterdir() if f.is_file()}
    nested = [f.name for f in folder.iterdir() if not f.is_file()]
    if actual != expected or nested:
        raise ValueError(f'Unexpected/missing files in {folder}: missing={sorted(expected-actual)[:5]}, extra={sorted(actual-expected)[:5]}, nested={nested[:5]}')


def report(summary: dict[str, Any], plan: dict[str, Any], audit: dict[str, Any], stats: list[dict[str, Any]]) -> str:
    out = ['# Data quality report — BDD100K', '', 'Generated from actual local files; base release (round 0 before annotation).', '',
           '## 1. Cleaning', '', '- Source/archive checksum and license: [fill in]', '- Download date / runtime versions / owner: [fill in]', '', '| Metric | Actual |', '|---|---:|']
    for key in ('input_images', 'input_annotations', 'accepted', 'rejected', 'exact_duplicates', 'unmatched_annotations'):
        out.append(f'| {key} | {summary[key]} |')
    out += ['', 'Rejection categories (private per-image log stays in `.work/clean/`):', '']
    out += [f'- {k}: {v}' for k, v in sorted(summary['rejection_counts'].items())] or ['- None']
    out += ['', 'Label actions (accepted images):'] + [f'- {k}: {v}' for k, v in sorted(summary['label_actions'].items())]
    out += ['', '## 2. Split', '', '| Split | Images | Share |', '|---|---:|---:|']
    total = sum(plan['quotas'].values())
    out += [f'| {s} | {n} | {100*n/total:.2f}% |' for s, n in plan['quotas'].items()]
    out += ['', f"Seed: `{plan['random_seed']}`; algorithm: `{plan['algorithm']}`; pHash distance <= {plan['phash_threshold']}.",
            f"Groups: {plan['group_count']}; multi-image groups: {plan['multi_image_groups']}; largest: {plan['max_group_size']}.",
            '', '## 3. Leakage gate', '', f"Status: **{audit['status']}**; cross-split components: {audit['cross_split_groups']}; affected images: {audit['affected_images']}.",
            f"Sequence ID coverage: {audit['sequence_coverage_pct']:.2f}%. Zero detected leakage is limited to tested criteria; scene/timeofday are categorical slices, not unique scene IDs.",
            '', '## 4. Six-class distribution (aggregate only)', '', '| Split | Class | Images with class | Instances | Presence | Deviation (pp) |', '|---|---|---:|---:|---:|---:|']
    out += [f"| {r['split']} | {r['class_name']} | {r['images_with_class']} | {r['instances']} | {r['image_presence_pct']:.2f}% | {r['deviation_pp']:+.2f} |" for r in stats]
    out += ['', 'Multi-label percentages need not sum to 100%. Deviation is measured relative to overall image presence; greedy stratification is not a guarantee of equal distributions.', '', '## 5. Release approval', '', '- Data owner / reviewer: [fill in]', '- Source/license and local handover approval: [fill in]', '- Git commit/tag and local DVC verification: [fill in]', '- GT and test excluded from annotator handover: [fill in]', '- Manual review of duplicate conflicts and large class deviations: [fill in]', '']
    return '\n'.join(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clean', type=Path, default=Path('.work/clean'))
    p.add_argument('--dataset', type=Path, default=Path('dataset'))
    p.add_argument('--classes', type=Path, default=Path('config/classes.json'))
    p.add_argument('--report', type=Path, default=Path('data_report.md'))
    p.add_argument('--workers', type=int, default=workers_default())
    p.add_argument('--audit-only', action='store_true', help='Verify immutable base without replacing current AL metadata')
    a = p.parse_args()
    names, _, digest = taxonomy(a.classes)
    summary = read_json(a.clean / 'summary.json')
    plan = read_json(a.clean / 'split_plan.json')
    if digest != plan['taxonomy_sha256'] or digest != summary['taxonomy_sha256']:
        p.error('Taxonomy mismatch')
    if not a.audit_only and any(x.is_dir() for x in a.dataset.glob('round_*')):
        p.error('Rounds exist; use --audit-only to avoid overwriting active manifest')
    rows = sorted(read_jsonl(a.clean / 'inventory.jsonl'), key=lambda r: r['image_id'])
    if set(plan['assignments']) != {r['image_id'] for r in rows}:
        p.error('Plan/inventory mismatch')
    expected: dict[str, set[str]] = {s: set() for s in SPLITS}
    for r in rows:
        expected[plan['assignments'][r['image_id']]['split']].add(r['image_id'])
    for s in SPLITS:
        if len(expected[s]) != plan['quotas'][s]:
            p.error(f'Quota mismatch {s}')
        allowed = {'images', 'labels'} if s in ('val', 'test') else {'images'}
        if {x.name for x in (a.dataset / s).iterdir()} != allowed:
            p.error(f'Unexpected files or directories at {s} root')
        check_files(a.dataset / s / 'images', expected[s])
        labels = {Path(n).stem + '.txt' for n in expected[s]}
        if s in ('val', 'test'):
            check_files(a.dataset / s / 'labels', labels)
        else:
            if (a.dataset / s / 'labels').exists():
                p.error(f'Hidden labels exposed: {s}/labels')
            check_files(a.dataset / 'gt_labels' / s / 'labels', labels)
            check_files(a.dataset / 'gt_labels' / s / 'original_json', {Path(n).stem + '.json' for n in expected[s]})
    fn = partial(inspect, root=a.dataset, clean=a.clean)
    checked = list(parallel(fn, ((r, plan['assignments'][r['image_id']]['split']) for r in rows), a.workers, len(rows), 'Independent hash & label audit'))
    groups = leakage_groups(checked, plan['phash_threshold'])
    crossed = [g for g in groups if len({checked[i]['split'] for i in g}) > 1]
    mismatched = 0
    for g in groups:
        gid = group_id(checked, g)
        mismatched += sum(plan['assignments'][checked[i]['image_id']]['group_id'] != gid for i in g)
    affected = sum(map(len, crossed))
    audit = {'status': 'PASS' if not crossed and not mismatched else 'FAIL', 'cross_split_groups': len(crossed),
             'affected_images': affected, 'detected_leakage_pct': 100 * affected / len(rows),
             'group_plan_mismatches': mismatched, 'sequence_coverage_pct': 100 * sum(bool(r['sequence_id']) for r in checked)/len(rows),
             'checks': ['filename_casefold', 'source_md5', 'file_md5', 'pixel_md5', 'phash_connected_components', 'explicit_sequence_id'],
             'limitations': 'scene/timeofday are slices, not sequence identifiers; pHash cannot detect all semantic overlap'}
    write_json(a.clean / 'audit.json', {**audit, 'crossed_examples': [[checked[i]['image_id'] for i in g[:10]] for g in crossed[:20]]})
    print(json.dumps(audit, indent=2))
    if audit['status'] != 'PASS':
        sys.exit('FAIL: do not publish data')
    if a.audit_only:
        return
    manifest = []
    for r in checked:
        s = r['split']
        labeled = s in ('val', 'test')
        manifest.append({**{k: r[k] for k in ('image_id', 'md5', 'pixel_md5', 'phash', 'width', 'height', 'scene', 'timeofday', 'weather', 'sequence_id')},
                         'base_split': s, 'active_split': s, 'selected_round': '', 'image_path': f"{s}/images/{r['image_id']}",
                         'label_path': f"{s}/labels/{Path(r['image_id']).stem}.txt" if labeled else '',
                         'label_status': 'evaluation_gt' if labeled else 'unlabeled', 'group_id': plan['assignments'][r['image_id']]['group_id']})
    stats = distribution(checked, names)
    slices = {s: {key: dict(Counter(r[key] for r in checked if r['split'] == s)) for key in ('scene', 'timeofday', 'weather')} for s in SPLITS}
    meta = a.dataset / 'metadata'
    write_csv(meta / 'data_manifest.csv', manifest, FIELDS)
    write_csv(meta / 'class_distribution.csv', stats, DIST_FIELDS)
    write_json(meta / 'split.json', {k: v for k, v in plan.items() if k != 'assignments'} | {'schema_version': 1, 'classes': names, 'base_total': len(rows), 'active_pool_count': plan['quotas']['pool'], 'rounds': [], 'audit': audit, 'slices': slices})
    atomic_text(a.report, report(summary, plan, audit, stats))
    print(f'Metadata and {a.report} generated; no per-image ground-truth counts published.')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(f'ERROR: {exc}')
