"""Pillar 0 - public API of Module 5.

Usage from the pipeline / application::

    from TV5_ActiveLearning.pillar_0_entrypoint import run_from_payload

    result = run_from_payload({
        "dataset_id": "bdd100k_v1",
        "round": 2,
        "budget_k": 2000,
        "models": {"primary": {"path": "artifacts/models/round_1/best.pt"}},
    })
    if not result.ok:
        raise RuntimeError(result.errors)
"""
from .entrypoint import Config, build_request, main, run, run_from_payload

__all__ = ["Config", "build_request", "main", "run", "run_from_payload"]
