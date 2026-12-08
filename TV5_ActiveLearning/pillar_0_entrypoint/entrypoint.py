"""Pillar 0 - command intake for Module 5 (Active Learning).

This pillar is the ONLY public entry point of Module 5. The pipeline /
application (stages 1-4 of the M50 loop) calls it once a model has been
trained, in order to ask "which pool images should humans label next?".

Contract with the caller
------------------------
* In  : an ``ALRequest`` (see ``shared/types.py``) - either built from a dict
        (e.g. a JSON payload produced by the app) or from CLI flags.
        Everything is optional except ``dataset_id``; omitted fields fall back
        to ``configs/active_learning.yaml``.
* Out : a ``RunResult`` describing every artefact produced.

The pillar performs no domain logic of its own; it validates the request,
resolves the configuration, then delegates to Pillar 3 (core) and Pillar 2
(input loading). Pillar 1 (input factory) is a *test double* that may be used
only when explicitly requested via ``mode='mock'`` or when the real upstream
artefacts are absent.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from ..shared.config import ALConfig, ConfigError, load_al_config
from ..shared.io_utils import read_json, write_json
from ..shared.paths import DEFAULT_AL_CONFIG, DEFAULT_DATASETS_CONFIG
from ..shared.types import ALRequest, RunResult

DEFAULT_CONFIG = DEFAULT_AL_CONFIG
DEFAULT_DATASET_CONFIG = DEFAULT_DATASETS_CONFIG


class Config:
    """Static locations used by the entry point."""

    config_path = DEFAULT_CONFIG
    dataset_config_path = DEFAULT_DATASET_CONFIG


def build_request(
    payload: dict[str, Any] | None = None,
    **cli: Any,
) -> ALRequest:
    """Merge a JSON payload with CLI overrides into a single request.

    CLI wins over payload; payload wins over the YAML config.
    """
    merged: dict[str, Any] = dict(payload or {})
    for key, value in cli.items():
        if value is not None:
            merged[key] = value
    if not merged.get("dataset_id"):
        raise ConfigError("dataset_id is required (payload or CLI)")
    return ALRequest.from_mapping(merged)


def run(request: ALRequest) -> RunResult:
    """Execute one Active Learning round described by ``request``."""
    started = time.time()
    errors: list[str] = []
    warnings: list[str] = []

    config_path = Path(request.config_path) if request.config_path else Config.config_path
    dataset_config_path = Path(request.dataset_config_path) if request.dataset_config_path else Config.dataset_config_path

    try:
        config = load_al_config(
            config_path,
            dataset_config_path,
            overrides={
                "dataset_id": request.dataset_id,
                "round": request.round,
                "seed": request.seed,
                "budget_k": request.budget_k,
                "output_dir": request.output_dir,
                "mode": request.mode,
                "limit_images": request.limit_images,
                "work_dir": request.work_dir,
                "weights_override": request.weights_override,
                "runtime": request.runtime,
            },
        )
    except (ConfigError, OSError) as exc:
        return RunResult(
            ok=False,
            round=request.round,
            dataset_id=request.dataset_id,
            output_dir=str(request.output_dir or ""),
            errors=[f"configuration error: {exc}"],
        )

    # --- optional mock input layer (Pillar 1) --------------------------------
    if request.mode == "mock":
        from ..pillar_1_input_factory.factory import ensure_mock_inputs

        try:
            ensure_mock_inputs(config, request)
            warnings.append("mode=mock: synthetic inputs were generated for testing")
        except (OSError, ValueError) as exc:
            errors.append(f"mock input generation failed: {exc}")
        # In mock mode no trained checkpoint exists: use the deterministic
        # mock detector instead of failing on a missing .pt file.
        for model in (config.primary, config.secondary):
            if model is not None:
                model.framework = "mock"

    # --- delegate to the core (Pillar 3) -------------------------------------
    from ..pillar_3_core.pipeline import run_round

    try:
        result = run_round(config, request)
    except (ValueError, OSError, RuntimeError) as exc:
        errors.append(f"core failure: {exc}")
        result = RunResult(
            ok=False,
            round=config.round,
            dataset_id=config.dataset_id,
            output_dir=config.output_dir,
        )

    result.errors = list(result.errors) + errors
    result.warnings = list(result.warnings) + warnings
    result.ok = result.ok and not result.errors
    result.stats.setdefault("runtime_sec", round(time.time() - started, 2))
    result.stats.setdefault("request", request.to_dict())

    # --- machine readable receipt for the pipeline / application -------------
    try:
        receipt = Path(config.output_dir) / "run_result.json"
        write_json(receipt, result.to_dict())
        result.stats["receipt"] = str(receipt)
    except OSError:
        pass
    return result


def run_from_payload(payload: dict[str, Any]) -> RunResult:
    """Convenience wrapper used by the app / pipeline adapter."""
    return run(build_request(payload))


def main(argv: list[str] | None = None) -> int:
    """CLI form of the entry point.

    Example
    -------
    python TV5_ActiveLearning/scripts/run_module5.py --dataset bdd100k_v1 \
        --round 2 --budget-k 2000 --primary-model artifacts/models/round_1/best.pt
    """
    import argparse

    parser = argparse.ArgumentParser(description="TV5 Module 5 - Active Learning entry point")
    parser.add_argument("--config", type=Path, default=Config.config_path)
    parser.add_argument("--dataset-config", type=Path, default=Config.dataset_config_path)
    parser.add_argument("--payload", type=Path, help="JSON file with the request produced by the pipeline/app")
    parser.add_argument("--dataset-id", dest="dataset_id")
    parser.add_argument("--round", type=int)
    parser.add_argument("--budget-k", dest="budget_k", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--primary-model", dest="primary_model")
    parser.add_argument("--secondary-model", dest="secondary_model")
    parser.add_argument("--output-dir", dest="output_dir")
    parser.add_argument("--mode", choices=["full", "mock", "score_only", "select_only"], default=None)
    parser.add_argument("--limit-images", dest="limit_images", type=int)
    parser.add_argument("--work-dir", dest="work_dir")
    parser.add_argument("--workers", type=int,
                        help="number of worker processes used to score the pool "
                             "(0 = auto: one per physical core, max 4)")
    parser.add_argument("--strategy", choices=["parallel", "two_tier"],
                        help="scoring strategy: both models on the whole pool, "
                             "or the secondary model only on the head of the ranking")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    args = parser.parse_args()

    payload: dict[str, Any] = {}
    if args.payload:
        payload = read_json(args.payload)
    if args.workers is not None or args.strategy is not None:
        runtime = dict(payload.get("runtime") or {})
        if args.workers is not None:
            runtime["workers"] = args.workers
        if args.strategy is not None:
            runtime["strategy"] = args.strategy
        payload["runtime"] = runtime
    cli = {
        "config_path": str(args.config),
        "dataset_config_path": str(args.dataset_config),
        "dataset_id": args.dataset_id,
        "round": args.round,
        "budget_k": args.budget_k,
        "seed": args.seed,
        "primary_model": args.primary_model,
        "secondary_model": args.secondary_model,
        "output_dir": args.output_dir,
        "mode": args.mode,
        "limit_images": args.limit_images,
        "work_dir": args.work_dir,
    }
    if args.primary_model or args.secondary_model:
        models = payload.get("models", {})
        models["primary"] = {"path": args.primary_model} if args.primary_model else models.get("primary")
        if args.secondary_model:
            models["secondary"] = {"path": args.secondary_model}
        payload["models"] = models

    try:
        request = build_request(payload, **cli)
    except ConfigError as exc:
        print(f"ERROR: {exc}")
        return 2

    result = run(request)
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        status = "OK" if result.ok else "FAILED"
        print(f"[TV5] {status} round={result.round} dataset={result.dataset_id} "
              f"selected={result.selected_count} -> {result.output_dir}")
        for message in result.errors:
            print(f"  ERROR: {message}")
        for message in result.warnings:
            print(f"  WARN : {message}")
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
