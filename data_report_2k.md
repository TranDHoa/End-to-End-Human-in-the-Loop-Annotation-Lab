# Data quality report — BDD100K

Generated from actual local files; base release (round 0 before annotation).

## 1. Cleaning

- Source/archive checksum and license: [fill in]
- Download date / runtime versions / owner: [fill in]

| Metric | Actual |
|---|---:|
| input_images | 2000 |
| input_annotations | 2000 |
| accepted | 2000 |
| rejected | 0 |
| exact_duplicates | 0 |
| unmatched_annotations | 0 |

Rejection categories (private per-image log stays in `.work/clean/`):

- None

Label actions (accepted images):

## 2. Split

| Split | Images | Share |
|---|---:|---:|
| train_seed | 500 | 25.00% |
| val | 300 | 15.00% |
| test | 500 | 25.00% |
| pool | 700 | 35.00% |

Seed: `42`; algorithm: `subset_of_original_split_whole_groups_v1`; pHash distance <= 4.
Groups: 1999; multi-image groups: 1; largest: 2.

## 3. Leakage gate

Status: **PASS**; cross-split components: 0; affected images: 0.
Sequence ID coverage: 0.00%. Zero detected leakage is limited to tested criteria; scene/timeofday are categorical slices, not unique scene IDs.

## 4. Six-class distribution (aggregate only)

| Split | Class | Images with class | Instances | Presence | Deviation (pp) |
|---|---|---:|---:|---:|---:|
| train_seed | car | 494 | 4899 | 98.80% | -0.25 |
| train_seed | bus | 56 | 66 | 11.20% | -0.45 |
| train_seed | truck | 155 | 241 | 31.00% | +2.60 |
| train_seed | traffic sign | 411 | 1709 | 82.20% | -0.35 |
| train_seed | traffic light | 264 | 1261 | 52.80% | -1.45 |
| train_seed | pedestrian | 149 | 647 | 29.80% | -0.40 |
| val | car | 299 | 3141 | 99.67% | +0.62 |
| val | bus | 36 | 45 | 12.00% | +0.35 |
| val | truck | 82 | 143 | 27.33% | -1.07 |
| val | traffic sign | 250 | 1028 | 83.33% | +0.78 |
| val | traffic light | 167 | 755 | 55.67% | +1.42 |
| val | pedestrian | 90 | 388 | 30.00% | -0.20 |
| test | car | 494 | 5074 | 98.80% | -0.25 |
| test | bus | 56 | 80 | 11.20% | -0.45 |
| test | truck | 152 | 248 | 30.40% | +2.00 |
| test | traffic sign | 414 | 1687 | 82.80% | +0.25 |
| test | traffic light | 278 | 1313 | 55.60% | +1.35 |
| test | pedestrian | 150 | 656 | 30.00% | -0.20 |
| pool | car | 694 | 7374 | 99.14% | +0.09 |
| pool | bus | 85 | 121 | 12.14% | +0.49 |
| pool | truck | 179 | 248 | 25.57% | -2.83 |
| pool | traffic sign | 576 | 2455 | 82.29% | -0.26 |
| pool | traffic light | 376 | 1828 | 53.71% | -0.54 |
| pool | pedestrian | 215 | 913 | 30.71% | +0.51 |

Multi-label percentages need not sum to 100%. Deviation is measured relative to overall image presence; greedy stratification is not a guarantee of equal distributions.

## 5. Release approval

- Data owner / reviewer: [fill in]
- Source/license and local handover approval: [fill in]
- Git commit/tag and local DVC verification: [fill in]
- GT and test excluded from annotator handover: [fill in]
- Manual review of duplicate conflicts and large class deviations: [fill in]
