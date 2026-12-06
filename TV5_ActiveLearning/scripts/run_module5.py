#!/usr/bin/env python
"""Run Module 5 (Active Learning) - the entry point of TV5.

This script is the thin command-line wrapper around ``pillar_0_entrypoint``.
It is the script that the pipeline / application will call (directly or
through the app) once a model has been trained.

Examples
--------
Run the production round::

    python TV5_ActiveLearning/scripts/run_module5.py \
        --dataset bdd100k_v1 --round 1 --budget-k 2000

Simulate the call of the pipeline/app with a JSON payload::

    python TV5_ActiveLearning/scripts/run_module5.py \
        --payload TV5_ActiveLearning_TMP/outputs/pipeline_request.json
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from TV5_ActiveLearning.pillar_0_entrypoint import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
