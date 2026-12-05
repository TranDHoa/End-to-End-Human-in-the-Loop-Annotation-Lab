"""End-to-end synthetic fixture and exact pHash-neighbor indexing checks."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'scripts'))
from common import leakage_groups, read_csv, read_json, validate_yolo  # noqa: E402


class PipelineTest(unittest.TestCase):
    def test_phash_index_transitivity(self) -> None:
        rows = [{'image_id': str(i), 'phash': f'{v:016x}'} for i, v in enumerate([0, 15, 255, (1 << 64) - 1])]
        self.assertEqual(leakage_groups(rows, 4, False), [[0, 1, 2], [3]])
        rng = random.Random(12)
        vals = [rng.getrandbits(64) for _ in range(120)]
        vals += [v ^ 0b1111 for v in vals[:15]]
        rows = [{'image_id': str(i), 'phash': f'{v:016x}'} for i, v in enumerate(vals)]
        groups = leakage_groups(rows, 4, False)
        assigned = {i: k for k, g in enumerate(groups) for i in g}
        for i, v in enumerate(vals):
            for j, u in enumerate(vals):
                if (v ^ u).bit_count() <= 4:
                    self.assertEqual(assigned[i], assigned[j])

    def test_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'config').mkdir()
            cfg = read_json(PROJECT / 'config/classes.json')
            cfg['status'] = 'CONFIRMED'
            (root / 'config/classes.json').write_text(json.dumps(cfg))
            raw = root / 'raw'
            raw.mkdir()
            rng = np.random.default_rng(19)
            categories = ['car', 'bus', 'truck', 'traffic sign', 'traffic light', 'pedestrian']
            anns = []
            for i in range(40):
                name = f'img_{i:03d}.jpg'
                arr = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
                Image.fromarray(arr).save(raw / name)
                labels = [{'category': categories[i % 6], 'box2d': {'x1': 1, 'y1': 2, 'x2': 30, 'y2': 30}}] if i % 7 else []
                anns.append({'name': name, 'attributes': {'scene': 'city street', 'timeofday': 'daytime'}, 'labels': labels})
            anns[0]['video_id'] = 'video_a'
            anns[1]['video_id'] = 'video_a'
            shutil.copyfile(raw / 'img_002.jpg', raw / 'zz_duplicate.jpg')
            anns.append({**anns[2], 'name': 'zz_duplicate.jpg'})
            (raw / 'zz_corrupt.jpg').write_bytes(b'invalid image')
            anns.append({'name': 'zz_corrupt.jpg', 'labels': []})
            (raw / 'labels.json').write_text(json.dumps(anns))

            def run(script: str, *args: str, success: bool = True) -> subprocess.CompletedProcess[str]:
                p = subprocess.run([sys.executable, str(PROJECT / 'scripts' / script), *args], cwd=root, text=True, capture_output=True)
                self.assertEqual(p.returncode == 0, success, p.stdout + p.stderr)
                return p

            run('01_validate_and_clean.py', '--images', 'raw', '--annotations', 'raw/labels.json', '--width', '64', '--height', '48', '--workers', '2')
            summary = read_json(root / '.work/clean/summary.json')
            self.assertEqual(summary['accepted'], 40)
            self.assertEqual(summary['rejected'], 2)
            self.assertEqual(summary['exact_duplicates'], 1)
            run('02_split_dataset.py', '--workers', '2', success=False)
            run('02_split_dataset.py', '--train-seed', '8', '--val', '5', '--test', '5', '--pool', '22', '--workers', '2')
            plan = read_json(root / '.work/clean/split_plan.json')
            self.assertEqual(plan['assignments']['img_000.jpg']['split'], plan['assignments']['img_001.jpg']['split'])
            run('02_split_dataset.py', '--train-seed', '8', '--val', '5', '--test', '5', '--pool', '22', '--dataset', 'repeat_split', '--workers', '2')
            self.assertEqual(plan, read_json(root / '.work/clean/split_plan.json'))
            run('03_check_leakage_and_stats.py', '--workers', '2')
            meta = root / 'dataset/metadata'
            self.assertEqual(read_json(meta / 'split.json')['audit']['detected_leakage_pct'], 0)
            manifest = read_csv(meta / 'data_manifest.csv')
            self.assertEqual(len(manifest), 40)
            self.assertFalse((root / 'dataset/train_seed/labels').exists())
            self.assertFalse((root / 'dataset/pool/labels').exists())
            self.assertTrue(all(not r['label_path'] for r in manifest if r['base_split'] in ('train_seed','pool')))
            run('preflight_dvc.py')

            def create_selection(rows: list[dict[str, str]], name: str) -> tuple[str, str]:
                selection = root / f'{name}.csv'
                with selection.open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, ['image_id'])
                    writer.writeheader()
                    writer.writerows({'image_id': r['image_id']} for r in rows)
                labels = root / name
                labels.mkdir()
                for r in rows:
                    (labels / (Path(r['image_id']).stem + '.txt')).write_text('0 0.5 0.5 0.5 0.5\n')
                return str(selection), str(labels)

            seed = [r for r in manifest if r['base_split'] == 'train_seed']
            sel, lab = create_selection(seed, 'seed')
            missing = Path(lab) / (Path(seed[0]['image_id']).stem + '.txt')
            missing.unlink()
            run('04_update_al_round.py', '--round', '0', '--selected', sel, '--labels', lab, success=False)
            missing.write_text('')  # reviewed negative
            run('04_update_al_round.py', '--round', '0', '--selected', sel, '--labels', lab)
            test = [r for r in manifest if r['base_split'] == 'test'][:1]
            sel, lab = create_selection(test, 'invalid')
            run('04_update_al_round.py', '--round', '1', '--selected', sel, '--labels', lab, success=False)
            pool = [r for r in manifest if r['base_split'] == 'pool']
            group = [r for r in pool if r['group_id'] == pool[0]['group_id']]
            sel, lab = create_selection(group, 'valid')
            run('04_update_al_round.py', '--round', '1', '--selected', sel, '--labels', lab)
            state = read_json(meta / 'split.json')
            self.assertEqual(state['active_pool_count'], 22 - len(group))
            self.assertEqual(state['active_train_count'], 8 + len(group))
            run('04_update_al_round.py', '--round', '2', '--selected', sel, '--labels', lab, success=False)
            run('03_check_leakage_and_stats.py', '--workers', '2', success=False)
            run('03_check_leakage_and_stats.py', '--audit-only', '--workers', '2')
            self.assertEqual(read_json(meta / 'split.json'), state)
            # Tamper with a base image: the independent audit must fail.
            target = root / 'dataset/test/images' / test[0]['image_id']
            target.write_bytes(b'bad')
            run('03_check_leakage_and_stats.py', '--audit-only', '--workers', '2', success=False)

    def test_yolo_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'label.txt'
            for bad in ['6 0.5 0.5 0.3 0.3', '0 nan 0.5 0.3 0.3', '0 0.9 0.5 0.5 0.2', '0 0.5 0.5 0 0.2']:
                p.write_text(bad)
                with self.assertRaises(ValueError):
                    validate_yolo(p)
            p.write_text('')
            self.assertEqual(validate_yolo(p), [0] * 6)
            p.write_text('5 0.5 0.5 0.3 0.3')
            self.assertEqual(validate_yolo(p), [0, 0, 0, 0, 0, 1])


if __name__ == '__main__':
    unittest.main()
