#!/usr/bin/env python
"""Simulate the pipeline / application call of Module 5.

Stages 1-4 of the M50 loop are not finished yet, so this script plays the
role of the orchestrator:

1. it builds the request that the pipeline/app would build (current round,
   budget, model of the previous round, output directory);
2. it writes the request as JSON, so the same payload can be replayed with
   ``run_module5.py --payload ...``;
3. it calls Pillar 0 exactly like the real caller would.

Usage
-----
    python TV5_ActiveLearning/scripts/simulate_pipeline_call.py
    python TV5_ActiveLearning/scripts/simulate_pipeline_call.py --dataset mock_v1 --mode mock
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from TV5_ActiveLearning.pillar_0_entrypoint import build_request, run  # noqa: E402
from TV5_ActiveLearning.shared.io_utils import write_json  # noqa: E402
from TV5_ActiveLearning.shared.paths import OUTPUTS_DIR, round_output_dir  # noqa: E402

DEFAULT_PAYLOAD = OUTPUTS_DIR / "pipeline_request.json"


def build_payload(args: argparse.Namespace) -> dict:
    """Build the request exactly as the pipeline/app would build it."""
    payload = {
        "dataset_id": args.dataset,
        "round": args.round,
        "budget_k": args.budget_k,
        "seed": args.seed,
        "mode": args.mode,
        "output_dir": args.output_dir,
        "models": {
            "primary": {"path": args.primary_model, "id": args.primary_model_id},
        },
        # Extra values the upstream stages might compute and pass along.
        "pipeline": {
            "current_round": args.round,
            "previous_round": max(0, args.round - 1),
            "trained_model": args.primary_model,
            "seed_images": 2000,
            "pool_images": 74860,
        },
    }
    if args.secondary_model:
        payload["models"]["secondary"] = {"path": args.secondary_model}
    if args.limit_images:
        payload["limit_images"] = args.limit_images
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="mock_v1",
                        help="dataset id from configs/datasets.yaml")
    parser.add_argument("--round", type=int, default=1,
                        help="round index of the selection (>= 1)")
    parser.add_argument("--budget-k", type=int, default=40,
                        help="number of images to label in this round")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--primary-model", default="artifacts/models/round_0/best.pt")
    parser.add_argument("--primary-model-id", default="yolo26n-bdd100k-r0")
    parser.add_argument("--secondary-model", default=None)
    parser.add_argument("--output-dir", default=None,
                        help="where the round artefacts are written "
                             "(default: <TV5>/outputs/round_<round>)")
    parser.add_argument("--mode", choices=["full", "mock", "score_only", "select_only"],
                        default="mock",
                        help="'mock' generates a synthetic dataset (Pillar 1) and a mock detector")
    parser.add_argument("--limit-images", type=int, default=None)
    parser.add_argument("--payload-out", type=Path, default=DEFAULT_PAYLOAD)
    args = parser.parse_args()

    if not args.output_dir:
        args.output_dir = str(round_output_dir(args.round))

    payload = build_payload(args)
    write_json(args.payload_out, payload)
    print(f"[sim] request written to {args.payload_out}")
    print(json.dumps(payload, ensure_ascii=False, indent=2))

    request = build_request(payload)
    result = run(request)

    print()
    print(f"[sim] status        : {'OK' if result.ok else 'FAILED'}")
    print(f"[sim] round         : {result.round}")
    print(f"[sim] dataset       : {result.dataset_id}")
    print(f"[sim] selected      : {result.selected_count}")
    print(f"[sim] output dir    : {result.output_dir}")
    for message in result.errors:
        print(f"[sim] ERROR         : {message}")
    for message in result.warnings:
        print(f"[sim] WARN          : {message}")
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
