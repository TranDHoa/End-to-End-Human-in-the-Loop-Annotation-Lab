#!/usr/bin/env python
"""Validate a selection against the contract of ``scripts/04_update_al_round.py``.

The check is performed on the TV5 side so that a broken batch is detected
here, and not by TV1 during the release of the round.

    python TV5_ActiveLearning/scripts/validate_selection.py \
        --config TV5_ActiveLearning/configs/active_learning.yaml \
        --dataset bdd100k_v1 \
        --selected TV5_ActiveLearning_TMP/outputs/round_1/selected_images.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from TV5_ActiveLearning.pillar_2_input_loader.loader import load_pool, selection_is_valid  # noqa: E402
from TV5_ActiveLearning.shared.config import load_al_config  # noqa: E402
from TV5_ActiveLearning.shared.io_utils import read_csv  # noqa: E402
from TV5_ActiveLearning.shared.paths import DEFAULT_AL_CONFIG, DEFAULT_DATASETS_CONFIG  # noqa: E402
from TV5_ActiveLearning.shared.types import ALRequest, canonical_image_ids  # noqa: E402


def read_selection(path: Path) -> list[str]:
    """Read the selection exactly like TV1 does (CSV column or newline list)."""
    if path.suffix.lower() == ".csv":
        values = [row["image_id"] for row in read_csv(path)]
    else:
        values = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    return canonical_image_ids(values)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_AL_CONFIG)
    parser.add_argument("--dataset-config", type=Path, default=DEFAULT_DATASETS_CONFIG)
    parser.add_argument("--dataset", dest="dataset_id", default=None)
    parser.add_argument("--selected", type=Path, required=True)
    parser.add_argument("--mode", default="full", choices=["full", "mock"])
    args = parser.parse_args()

    config = load_al_config(args.config, args.dataset_config,
                            overrides={"dataset_id": args.dataset_id, "mode": args.mode})
    if args.mode == "mock":
        from TV5_ActiveLearning.pillar_1_input_factory.factory import ensure_mock_inputs

        ensure_mock_inputs(config, ALRequest(dataset_id=config.dataset_id))

    bundle = load_pool(config)
    selected = read_selection(args.selected)
    ok, problems = selection_is_valid(selected, bundle)

    print(f"[validate] selected       : {len(selected)}")
    print(f"[validate] candidate pool : {len(bundle.pool)}")
    print(f"[validate] leakage groups : {len(bundle.pool.multi_image_groups())} multi-image")
    if ok:
        print("[validate] PASS - the selection satisfies the contract of 04_update_al_round.py")
        return 0
    print("[validate] FAIL")
    for problem in problems:
        print(f"  - {problem}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
