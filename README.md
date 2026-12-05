# BDD100K Active Learning — Local Data Engineering

Python 3.10+ (3.11/3.12 recommended), Git, DVC. No server, Docker, SSH, S3, Google Drive or remote needed. The data owner runs this pipeline on Windows PowerShell or WSL2. Keep the original archives, `raw/`, `.work/`, `dataset/gt_labels/`, and `.dvc/cache/` private. DVC is version control, not an access-control system.

## 1. Taxonomy (confirmed)

| ID | Name | BDD aliases |
|---:|---|---|
| 0 | car | car |
| 1 | bus | bus |
| 2 | truck | truck |
| 3 | traffic sign | traffic sign |
| 4 | traffic light | traffic light |
| 5 | pedestrian | pedestrian, person |

YOLO detection: `class_id x_center y_center width height`, normalized to [0,1]. Rider, motorcycle, bicycle and other classes are excluded, not merged. Images with explicit empty target labels remain valid negatives. Missing annotations are rejected. Do not mix old five-class outputs with these six-class outputs.

## 2. Download

- Portal: https://bdd-data.berkeley.edu/
- Official list and archive checksums: https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst
- Officially referenced mirror: https://dl.cv.ethz.ch/bdd100k/data/

Download 100K Images (5.3 GB per official documentation) and Detection 2020 Labels (53 MB). Use only 70k original train and 10k original val images, with their labels. Do not include official test images. If unavailable, use the original 2018 Labels package and document that choice; do not mix releases. Historically listed separate mirror URLs (availability not verified):

- https://dl.cv.ethz.ch/bdd100k/data/100k_images_train.zip
- https://dl.cv.ethz.ch/bdd100k/data/100k_images_val.zip
- https://dl.cv.ethz.ch/bdd100k/data/bdd100k_det_20_labels_trainval.zip

Check BDD100K terms before use/transfer. Download availability may vary. Check checksums against the official list only for matching archives (the combined image archive checksum is not the checksum of separate train/val archives). Keep 50–80 GB free as a conservative estimate; actual size varies. The 79,863 figure is a target, not a guaranteed count after quality filtering.

Arrange extracted files (move folders, not individual files if unnecessary):

```
raw/images/100k/train/*.jpg
raw/images/100k/val/*.jpg
raw/labels/det_train.json
raw/labels/det_val.json
```

For 2018, substitute `bdd100k_labels_images_train.json` and `bdd100k_labels_images_val.json` in the commands. Per-image annotation directories also work (pass train and val JSON directories only). `downloads/` may contain archives and is Git-ignored.

## 3. Install

PowerShell, from project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python --version
git --version
dvc --version
```

WSL2 Ubuntu alternative (use a Linux-side project folder, e.g. `~/bdd100k_local`, not `/mnt/c` for intensive file I/O):

```bash
sudo apt update && sudo apt install -y python3 python3-venv git unzip
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run Python commands from the root in either shell. Do not share one venv between Windows and Linux.

## 4. Clean and split

```bash
python scripts/01_validate_and_clean.py --images raw/images/100k/train raw/images/100k/val --annotations raw/labels/det_train.json raw/labels/det_val.json --workers 4
```

Inspect `.work/clean/summary.json`, `rejections.csv`, `unmatched_annotations.json` (private). Corrupt/missing/malformed annotations and exact duplicates are rejected; images normalized to JPEG 1280×720; pHash close images grouped later. Exact duplicate label conflicts require manual review. Original JSON records and derived labels stay private. No GPU required. If running out of memory, reduce workers; annotation JSON may still require substantial RAM.

```bash
python scripts/02_split_dataset.py --train-seed 2000 --val 1000 --test 2000 --pool 74863 --random-seed 42 --workers 4
```

Use the above strict quotas only if `accepted=79863`. Otherwise, after group approval, retain 2k/1k/2k and derive pool from actual valid count:

```bash
python scripts/02_split_dataset.py --train-seed 2000 --val 1000 --test 2000 --pool -1 --random-seed 42 --workers 4
```

Group-aware multi-label stratification balances presence and instance counts; it is heuristic, not exact equality per class. Near duplicate pHash groups and known sequence groups cannot cross splits. Use default copy mode; symlinks are not supported by the release gate. If exact quotas cannot be achieved without breaking groups, inspect/adjust quotas, do not break groups. Output paths must not already exist; archive old output before rebuilding. Optional `--sequence-map` to script 01 accepts CSV `filename,sequence_id`. Scene/timeofday are categories, not sequence IDs.

```bash
python scripts/03_check_leakage_and_stats.py --workers 4
```

Audit re-hashes files, validates GT and detects cross-split groups, then generates `dataset/metadata/{data_manifest.csv,class_distribution.csv,split.json}` and `data_report.md`. Review the actual report. Zero detected leakage is not proof of zero unknown video-level leakage. Keep `raw/` and `.work/clean/` for reproducibility and re-audit. Seed/pool have images only; their original and mapped labels are in `gt_labels/`. Metadata contains aggregate class distribution, not per-image GT counts.

## 5. Local Git + DVC

PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_dvc.ps1
```

WSL2:

```bash
bash scripts/setup_dvc.sh
```

The setup script re-audits, initializes Git and DVC, and independently runs `dvc add dataset/<name>` for each of train_seed, val, test, pool, gt_labels, metadata. It creates pointers and caches contents locally. This is enough for versioning on this machine. No remote or push required. Review `dvc status`. Then:

```bash
git add .
python scripts/preflight_dvc.py --staged
git diff --cached --stat
git commit -m "data: release BDD100K local base"
git tag -a data-v1.0.0 -m "Audited six-class base dataset"
```

If Git requests identity, configure your actual name/email locally. Check `git status` and `git log --oneline`. Git tracks code and pointers, never the heavy files. `.gitignore` is not protection against force-add; always run staged guard. If GitHub is desired, push only commits and tags; DVC objects are not included. Sharing Git alone does not enable `dvc pull` on a different machine.

To restore from an existing local cache (first commit any changes you wish to retain):

```bash
git checkout data-v1.0.0
dvc checkout dataset/train_seed.dvc dataset/val.dvc dataset/metadata.dvc
```

Do not delete `.dvc/cache/` or run `dvc gc` blindly. For optional offline backup to an external disk, configure a local filesystem remote (not a server). Example PowerShell: `dvc remote add --local -f local_backup E:/bdd_dvc_private_backup`; WSL: `dvc remote add --local -f local_backup /mnt/e/bdd_dvc_private_backup`. Make sure directory exists and disk is accessible. `dvc push -r local_backup` copies tracked data (including GT) to private backup; NEVER distribute this backup. You may skip this completely. A backup on the same disk does not protect against disk failure.

## 6. Offline handover

No shared server means other machines cannot pull from your local cache automatically. Transfer only the needed folder(s) via USB/external disk or another approved means; also give them code and matching pointer files/tag. Do not send raw, staging, private GT, entire repo cache, or the official label archives. For a DVC-based offline transfer to a separate disk directory, configure e.g. `dvc remote add --local -f handover E:/bdd_member2` and `dvc push -r handover dataset/train_seed.dvc dataset/val.dvc dataset/metadata.dvc`. On recipient's machine, clone/copy the code, checkout the matching tag, add the same remote name with their actual disk path, then `dvc pull -r handover dataset/train_seed.dvc dataset/val.dvc dataset/metadata.dvc`. Use a separate empty handover directory per role, not the private backup; never use an unqualified push/pull for handover. If simply copying folders, recipient can check `dvc status`; use targeted remote transfer if they also need cache-backed restoration. Do not run `dvc commit` on changed data because that may update the expected release pointers.

| Role | Data |
|---|---|
| M2 pre-label | train_seed, val, metadata; later selected pool batch only |
| M3 QC | selected images and prelabels, taxonomy; returns reviewed labels |
| M4 train | round_0, later round_1...round_k, val; test only for final evaluation |
| M5 hard cases | pool, metadata, model from M4; use active_split=pool, not test |
| M1 only | raw, .work, gt_labels, private cache/backup |

`gt_labels.dvc` pointer is not data, and no local access control is implied. BDD100K publicly available source labels mean this is a workflow blind-label protocol, not a guarantee against deliberate external lookup. Keep test fixed and do not tune with it. Use val for development; true performance on unlabeled pool cannot be computed without independent labels.

## 7. Optional Active Learning round update (after QC)

M1 does not run pre-label, CVAT, training or hard-case selection. Receive reviewed YOLO labels and CSV with `image_id` (canonical JPG filename). One `.txt` per selected image, including explicit empty file for a reviewed negative. To generate round 0 selection on PowerShell:

```powershell
Import-Csv dataset/metadata/data_manifest.csv | Where-Object { $_.base_split -eq 'train_seed' } | Select-Object image_id | Export-Csv .work/selected_seed.csv -NoTypeInformation -Encoding UTF8
python scripts/04_update_al_round.py --round 0 --selected .work/selected_seed.csv --labels outputs/seed_reviewed/labels
```

Later, use selection CSV from M5 plus QC-approved labels from M3:

```bash
python scripts/04_update_al_round.py --round 1 --selected .work/selected_round1.csv --labels outputs/round1_reviewed/labels
```

Round 0 includes all seed; round 1+ must come from current logical pool, and must include whole leakage groups. `pool/` remains physically immutable; use metadata `active_split` to determine remaining pool. Each round is a delta; M4 trains on the union of all reviewed rounds. Commands generated in `.work/release_round_1.txt` (or round 0 equivalent): add round and metadata to DVC, stage pointers, guard, commit, tag. No remote required. Re-audit base with `--audit-only` after rounds; never overwrite AL metadata by regenerating base report. Single writer only.

## 8. Test and completion

`python -m unittest discover -s tests -v` runs synthetic tests. Real data counts, runtime, Windows/WSL DVC behavior and permissions must be validated on your own machine. Final handover: report, manifest, distribution, split config, Git tag, six DVC pointers and selected data packages. Do not report target counts as measured results.
