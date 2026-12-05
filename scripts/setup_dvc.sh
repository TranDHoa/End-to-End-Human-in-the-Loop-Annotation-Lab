#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON="${PYTHON:-python}"
"$PYTHON" scripts/03_check_leakage_and_stats.py --audit-only
"$PYTHON" scripts/preflight_dvc.py
if [[ ! -e .git ]]; then git init -b main; fi
if [[ ! -f .dvc/config ]]; then
  rm -f .dvc/README.md
  if [[ -d .dvc ]]; then rmdir .dvc; fi
  dvc init
fi
for name in train_seed val test pool gt_labels metadata; do
  dvc add "dataset/$name"
done
dvc status
echo 'Local cache and independent DVC pointers ready. Commit code/pointers, not dataset contents.'
