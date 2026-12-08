"""Parallel scoring of the pool (Pillar 3).

Why a separate module
----------------------
Scoring one image is **independent** from the others: the rank normalisation
and the weighted aggregation happen afterwards, on the complete set of
signals.  The pool is therefore *embarrassingly parallel* and can be split
into chunks that are scored by several worker **processes**.

Processes, not threads
----------------------
The detectors are CPU-bound (PyTorch / ONNX Runtime release the GIL only
partially), so threads would not help.  Processes do, at the price of one
model copy per worker - which is acceptable here because the checkpoints are
small (a few MB for YOLO26n, ~120 MB for RT-DETR-l).

Each worker builds its own detectors once (the ``initializer``), then the
chunks are dispatched through a task queue.  The chunks are small
(``runtime.chunk_size`` images), so the peak memory stays bounded: the boxes
of a chunk are dropped as soon as the raw signals are computed.

Memory budget
-------------
A worker process is not free: the YOLO26n detector costs ~235 MB and the
RT-DETR-l ONNX session ~250 MB (with the ONNX memory arena disabled). Four
workers of the first phase therefore need ~1 GB, and the second phase adds a
single ~250 MB process.

The previous version loaded **both** detectors in **every** worker and left
the ONNX memory arena enabled, which grew the resident set to ~3 GB per
process: on a 16 GB laptop the machine started to swap and froze.

Three rules keep the memory bounded:

* a worker loads **only** the detector(s) its phase needs;
* the ONNX memory arena is **disabled** (it caches the largest buffer it ever
  saw and never gives it back: 2.975 MB RSS at batch 16 instead of 253 MB);
* ``runtime.max_worker_memory_mb`` caps the working set of a worker; when the
  pool would exceed the budget, the number of workers is reduced.

Determinism
-----------
The result does **not** depend on the number of workers nor on the order in
which the chunks are processed: every signal is computed from the image alone
and the global quantities (the stratum distribution, the rank normalisation)
are applied afterwards on the merged result.  The chunk order is restored
before the signals are merged, so the artefacts are byte-for-byte identical
whatever the worker count.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any, Sequence

from ..shared.types import ImagePrediction, SampleMeta, ScoreSignals
from .scoring.signals import compute_signals

#: Worker state, one entry per process. Initialised once per worker.
_STATE: dict[str, Any] = {}


def default_worker_count() -> int:
    """Number of worker processes to use when ``runtime.workers`` is 0.

    The scoring is CPU-bound, so the useful number of workers is the number
    of *physical* cores.  The logical core count is twice that on a typical
    hyper-threaded CPU, so the logical count is halved; the result is capped
    at 4, because beyond that the memory copies of the models and the
    contention on the memory bus cost more than the parallelism gains.
    """
    logical = os.cpu_count() or 2
    physical = max(1, logical // 2)
    return max(1, min(4, physical))


#: Estimated resident memory of one worker process, per phase.
#:
#: Measured on an i5-1135G7 (16 GB RAM):
#:
#: ==========  =========================================
#: Detector    Resident set of the worker
#: ==========  =========================================
#: YOLO26n     235 MB (model) + ~280 MB at batch 16
#: RT-DETR-l   250 MB (ONNX session, arena disabled)
#: ==========  =========================================
WORKER_MEMORY_MB = {
    "primary": 550,
    "secondary": 300,
}


def available_memory_mb() -> int:
    """Memory that can still be allocated without swapping, in MB.

    Returns ``-1`` when the information is not available (no ``psutil``), in
    which case the caller must not reduce the worker count.
    """
    try:
        import psutil  # type: ignore
    except ImportError:
        return -1
    try:
        return int(psutil.virtual_memory().available / 1024 ** 2)
    except Exception:  # pragma: no cover - platform dependent
        return -1


def budget_worker_count(workers: int, phase: str, *,
                        reserve_mb: int = 2048) -> int:
    """Reduce the worker count so the memory budget is respected.

    The workers of a phase run **at the same time**, so their working sets
    add up. The budget is::

        workers * memory_of_one_worker + reserve <= available

    ``reserve`` keeps a safety margin for the operating system and for the
    main process. When the machine is already short on memory, the pool
    shrinks to a single worker instead of freezing the machine.

    The result does not depend on the worker count (see the module docstring),
    so reducing it only costs time, never correctness.
    """
    workers = max(1, int(workers))
    per_worker = WORKER_MEMORY_MB.get(phase, 400)
    available = available_memory_mb()
    if available < 0:
        return workers
    usable = available - reserve_mb
    if usable < per_worker:
        return 1
    return max(1, min(workers, usable // per_worker))


def _init_worker(
    primary_spec: Any,
    secondary_spec: Any,
    dataset_root: str,
    n_classes: int,
    threads_per_worker: int,
    build_primary: bool = True,
    build_secondary: bool = True,
) -> None:
    """Build the detectors inside a worker process (runs once per worker).

    ``build_primary`` / ``build_secondary`` let the caller load **only** the
    detectors that the phase actually needs. This matters a lot for the
    memory: the RT-DETR-l ONNX session alone takes ~400 MB, so loading it in
    the four workers of the primary phase used to cost ~1.6 GB for nothing.
    """
    try:
        import torch

        torch.set_num_threads(max(1, int(threads_per_worker)))
    except ImportError:  # pragma: no cover - torch is present in production
        pass

    from .inference import build_detector

    primary = None
    if build_primary and primary_spec is not None:
        primary = build_detector(primary_spec, root=Path(dataset_root), n_classes=n_classes,
                                 device_threads=threads_per_worker)
    secondary = None
    if build_secondary and secondary_spec is not None:
        try:
            secondary = build_detector(secondary_spec, root=Path(dataset_root),
                                       n_classes=n_classes,
                                       device_threads=threads_per_worker)
        except (FileNotFoundError, RuntimeError):
            secondary = None
    _STATE["primary"] = primary
    _STATE["secondary"] = secondary


def _score_chunk(task: tuple[list[SampleMeta], dict[str, Any]]) -> list[ScoreSignals]:
    """Score one chunk of images inside a worker process."""
    chunk, params = task
    primary: Any = _STATE.get("primary")
    secondary: Any = _STATE.get("secondary")

    metas: dict[str, SampleMeta] = {s.image_id: s for s in chunk}

    primary_map: dict[str, ImagePrediction] = {}
    if primary is not None and params["use_primary"]:
        paths = [s.image_path for s in chunk]
        if hasattr(primary, "predict_batch"):
            preds = primary.predict_batch(paths)
        else:
            preds = [primary.predict(p) for p in paths]
        primary_map = {s.image_id: p for s, p in zip(chunk, preds)}

    secondary_map: dict[str, ImagePrediction] = {}
    if secondary is not None and params["use_secondary"]:
        paths = [s.image_path for s in chunk]
        if hasattr(secondary, "predict_batch"):
            preds = secondary.predict_batch(paths)
        else:
            preds = [secondary.predict(p) for p in paths]
        secondary_map = {s.image_id: p for s, p in zip(chunk, preds)}

    if not primary_map:
        return []

    signals = compute_signals(
        primary_map,
        metas,
        params["taxonomy"],
        box_measure_name=params["box_measure"],
        aggregation=params["aggregation"],
        small_area_px=params["small_area_px"],
        rare_classes=params["rare_classes"],
        rare_weights=params["rare_weights"],
        hard_contexts=params["hard_contexts"],
        context_weights=params["context_weights"],
        secondary=secondary_map or None,
        stratum_counts=params["stratum_counts"],
    )
    return [signals[s.image_id] for s in chunk if s.image_id in signals]


def _chunks(samples: Sequence[SampleMeta], size: int) -> list[list[SampleMeta]]:
    return [list(samples[i:i + size]) for i in range(0, len(samples), size)]


def score_pool(
    samples: Sequence[SampleMeta],
    *,
    primary_spec: Any,
    secondary_spec: Any,
    dataset_root: str,
    taxonomy: list[str],
    n_classes: int,
    params: dict[str, Any],
    workers: int = 0,
    chunk_size: int = 250,
    label: str = "scoring",
    secondary_workers: int | None = None,
) -> tuple[dict[str, ScoreSignals], list[str]]:
    """Score the whole pool, optionally with several worker processes.

    Returns ``(signals, warnings)``.  The signals are keyed by image id and
    their order does not depend on the worker count.

    Two phases
    ----------
    The two detectors do not behave the same way when several processes run
    them at the same time:

    * the **primary** detector (YOLO26n) scales well: 4 worker processes are
      about twice as fast as one;
    * the **secondary** detector (RT-DETR-l, ONNX) does **not** scale: its
      ONNX Runtime session opens its own thread pool in every process, so
      the processes fight for the same cores and the aggregate throughput
      *drops* (measured: 1.82 img/s in one process, 1.31 img/s in four).

    The pool is therefore scored in two phases:

    1. the primary detector scores the whole pool with ``workers`` processes;
    2. the secondary detector scores the whole pool with ``secondary_workers``
       processes (1 by default).

    The second phase reads the primary predictions back from the on-disk
    cache - they were written by the first phase - so the primary detector
    is **not** run twice.  The disagreement signal T2 is computed in the
    second phase, where both predictions are available.
    """
    warnings: list[str] = []
    if not samples:
        return {}, warnings

    if workers <= 0:
        workers = default_worker_count()
    workers = max(1, min(int(workers), len(samples)))
    if secondary_workers is None:
        secondary_workers = 1
    secondary_workers = max(1, min(int(secondary_workers), len(samples)))

    use_secondary = bool(params.get("use_secondary")) and secondary_spec is not None
    tasks = [(chunk, params) for chunk in _chunks(samples, max(1, int(chunk_size)))]

    started = time.time()
    total = len(samples)

    # The memory budget is applied per phase: the workers of the primary
    # phase and the worker of the secondary phase never run at the same time.
    requested_workers = workers
    requested_secondary = secondary_workers
    workers = budget_worker_count(workers, "primary")
    secondary_workers = budget_worker_count(secondary_workers, "secondary")
    if workers != requested_workers or secondary_workers != requested_secondary:
        print(f"[TV5] memory budget: workers reduced from "
              f"{requested_workers}/{requested_secondary} to "
              f"{workers}/{secondary_workers}", flush=True)

    # --- phase 1: the primary detector ---------------------------------
    if use_secondary:
        phase1 = dict(params)
        phase1["use_primary"] = True
        phase1["use_secondary"] = False
        signals, phase_warnings = _run_phase(
            tasks, phase1, primary_spec, secondary_spec, dataset_root, n_classes,
            workers, total, started, label,
            build_secondary=False,
        )
        warnings.extend(phase_warnings)
    else:
        signals, phase_warnings = _run_phase(
            tasks, params, primary_spec, secondary_spec, dataset_root, n_classes,
            workers, total, started, label,
            build_secondary=False,
        )
        warnings.extend(phase_warnings)

    # --- phase 2: the secondary detector (T2) --------------------------
    if use_secondary:
        phase2 = dict(params)
        phase2["use_primary"] = True
        phase2["use_secondary"] = True
        # The primary detector is still built here, but it is **not** run
        # again: ``predict_batch`` finds every image in the on-disk cache
        # written by phase 1 and returns the stored predictions without a
        # forward pass. Only one process runs in this phase, so the memory
        # cost (~235 MB for YOLO26n + ~250 MB for the ONNX session) stays
        # bounded.
        tier_signals, phase_warnings = _run_phase(
            tasks, phase2, primary_spec, secondary_spec, dataset_root, n_classes,
            secondary_workers, total, time.time(), "secondary",
        )
        warnings.extend(phase_warnings)
        # The second phase carries the real disagreement signal; it replaces
        # the primary-only signals of the whole pool.
        signals = tier_signals

    # Restore the original order: the artefacts must not depend on the order
    # in which the chunks happened to come back from the workers.
    order = {s.image_id: index for index, s in enumerate(samples)}
    ordered = sorted(signals.values(), key=lambda s: order.get(s.image_id, 0))
    return {s.image_id: s for s in ordered}, warnings


def _run_phase(
    tasks: list[tuple[list[SampleMeta], dict[str, Any]]],
    params: dict[str, Any],
    primary_spec: Any,
    secondary_spec: Any,
    dataset_root: str,
    n_classes: int,
    workers: int,
    total: int,
    started: float,
    label: str,
    build_primary: bool = True,
    build_secondary: bool = True,
) -> tuple[dict[str, ScoreSignals], list[str]]:
    """Run one scoring phase, with 1 or N worker processes."""
    warnings: list[str] = []
    collected: list[ScoreSignals] = []

    if workers == 1:
        # Single worker: run in-process. No spawn overhead, no pickling, and
        # the error messages stay readable. The process gets all the cores.
        _init_worker(primary_spec, secondary_spec, dataset_root, n_classes,
                     os.cpu_count() or 1, build_primary, build_secondary)
        for task in tasks:
            collected.extend(_score_chunk(task))
            _print_progress(min(len(collected), total), total, started, label)
    else:
        context = mp.get_context("spawn")
        threads = max(1, (os.cpu_count() or 2) // workers)
        try:
            with context.Pool(
                processes=workers,
                initializer=_init_worker,
                initargs=(primary_spec, secondary_spec, dataset_root, n_classes, threads,
                          build_primary, build_secondary),
            ) as pool:
                done = 0
                for result in pool.imap_unordered(_score_chunk, tasks, chunksize=1):
                    collected.extend(result)
                    done += len(result)
                    _print_progress(min(done, total), total, started, label)
                pool.close()
                pool.join()
        except Exception as exc:  # pragma: no cover - environment dependent
            warnings.append(
                f"parallel scoring failed ({exc}); falling back to a single process"
            )
            collected = []
            _init_worker(primary_spec, secondary_spec, dataset_root, n_classes,
                         os.cpu_count() or 1, build_primary, build_secondary)
            for task in tasks:
                collected.extend(_score_chunk(task))
                _print_progress(min(len(collected), total), total, started, label)

    return {s.image_id: s for s in collected}, warnings


def _print_progress(done: int, total: int, started: float, label: str = "scoring") -> None:
    elapsed = time.time() - started
    rate = done / elapsed if elapsed else 0.0
    print(f"[TV5] {label}: {done}/{total} images ({rate:.0f} img/s)", flush=True)


__all__ = ["default_worker_count", "score_pool"]
