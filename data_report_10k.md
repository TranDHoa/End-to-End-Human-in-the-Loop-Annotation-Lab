# Data quality report — BDD100K

Generated from actual local files; base release (round 0 before annotation).

## 1. Cleaning

- Source/archive checksum and license: [fill in]
- Download date / runtime versions / owner: [fill in]

| Metric | Actual |
|---|---:|
| input_images | 10000 |
| input_annotations | 10000 |
| accepted | 10000 |
| rejected | 0 |
| exact_duplicates | 0 |
| unmatched_annotations | 0 |

Rejection categories (private per-image log stays in `.work/clean/`):

- None

Label actions (accepted images):

## 2. Split

| Split | Images | Share |
|---|---:|---:|
| train_seed | 2000 | 20.00% |
| val | 300 | 3.00% |
| test | 500 | 5.00% |
| pool | 7200 | 72.00% |

Seed: `42`; algorithm: `subset_of_original_split_whole_groups_v1`; pHash distance <= 4.
Groups: 9963; multi-image groups: 14; largest: 17.

## 3. Leakage gate

Status: **PASS**; cross-split components: 0; affected images: 0.
Sequence ID coverage: 0.00%. Zero detected leakage is limited to tested criteria; scene/timeofday are categorical slices, not unique scene IDs.

## 4. Six-class distribution (aggregate only)

| Split | Class | Images with class | Instances | Presence | Deviation (pp) |
|---|---|---:|---:|---:|---:|
| train_seed | car | 1971 | 20146 | 98.55% | -0.17 |
| train_seed | bus | 257 | 325 | 12.85% | -0.01 |
| train_seed | truck | 535 | 878 | 26.75% | +0.02 |
| train_seed | traffic sign | 1635 | 6850 | 81.75% | -0.46 |
| train_seed | traffic light | 1111 | 5492 | 55.55% | -0.34 |
| train_seed | pedestrian | 638 | 2581 | 31.90% | +0.72 |
| val | car | 299 | 3141 | 99.67% | +0.95 |
| val | bus | 36 | 45 | 12.00% | -0.86 |
| val | truck | 82 | 143 | 27.33% | +0.60 |
| val | traffic sign | 250 | 1028 | 83.33% | +1.12 |
| val | traffic light | 167 | 755 | 55.67% | -0.22 |
| val | pedestrian | 90 | 388 | 30.00% | -1.18 |
| test | car | 494 | 5074 | 98.80% | +0.08 |
| test | bus | 56 | 80 | 11.20% | -1.66 |
| test | truck | 152 | 248 | 30.40% | +3.67 |
| test | traffic sign | 414 | 1687 | 82.80% | +0.59 |
| test | traffic light | 278 | 1313 | 55.60% | -0.29 |
| test | pedestrian | 150 | 656 | 30.00% | -1.18 |
| pool | car | 7108 | 73854 | 98.72% | +0.00 |
| pool | bus | 937 | 1223 | 13.01% | +0.15 |
| pool | truck | 1904 | 3021 | 26.44% | -0.29 |
| pool | traffic sign | 5922 | 24573 | 82.25% | +0.04 |
| pool | traffic light | 4033 | 19047 | 56.01% | +0.12 |
| pool | pedestrian | 2240 | 9448 | 31.11% | -0.07 |

Multi-label percentages need not sum to 100%. Deviation is measured relative to overall image presence; greedy stratification is not a guarantee of equal distributions.

## 5. Release approval

- Data owner / reviewer: [fill in]
- Source/license and local handover approval: [fill in]
- Git commit/tag and local DVC verification: [fill in]
- GT and test excluded from annotator handover: [fill in]
- Manual review of duplicate conflicts and large class deviations: [fill in]
