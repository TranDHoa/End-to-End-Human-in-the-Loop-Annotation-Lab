#!/usr/bin/env python3
"""The whole active-learning loop as one command. People only review and QC in CVAT.

Each round N walks through these stages; the state is kept in artifacts/pipeline/state.json
(committed with every step, so the history of the loop is in Git):

  prelabel     TV2 drafts the labels from predictions made on Kaggle: round 0 by the pretrained
               models (kaggle_round --prelabel-round0), later rounds by the Kaggle round
               (and flags where the new model changed). No model runs on this machine.
  cvat_import  TV3 puts the round into CVAT, splits jobs, assigns reviewer and QC, auto-QC issues
  review_qc    WAIT for people: review fixes, QC checks, rejected jobs go back to the reviewer
  export       WAIT for the lead: `approve --round N` (or automation.auto_export: true)
  release      TV1's scripts/04_update_al_round.py turns the QC labels into dataset/round_N
  kaggle       train YOLO26n + RT-DETR-L on rounds 0..N, pick round N+1, run the old model
  -> round N+1, prelabel

After each kaggle stage the stop rule (pipeline/stopping.py, config `stop:`) is checked:
max rounds, val mAP plateau, target mAP, or the pool running out. Then
  final_test   the best round's YOLO26n on the test split, once, on Kaggle
  finished     nothing more runs; `status` shows why the loop stopped and the test score

  python pipeline/run_pipeline.py status
  python pipeline/run_pipeline.py run                 # go as far as possible, then stop at a wait
  python pipeline/run_pipeline.py watch --interval 60 # keep going; picks up QC progress by itself
  python pipeline/run_pipeline.py approve --round N   # the lead allows the export of round N
  python pipeline/run_pipeline.py continue            # after `finished`: go on (raise stop.max_rounds first)

Each round trains on every released round 0..N; it starts from the checkpoint with the best
val mAP50-95 so far (training.init_from: best) or from round N-1 (previous).

After each step the outputs are `dvc add`-ed, `dvc push`-ed (automation.dvc_push) and their
pointers committed on the current branch (automation.git_commit). Nothing is pushed to Git.
A step counts as done only once that worked; otherwise it runs again (finished work is found
and not redone).

`approve` and `continue` can be typed while `watch` runs: they queue a request that watch
applies at its next tick. watch reads config.yaml again every tick. After a failure watch
waits 1, 2, 4 ... minutes (at most an hour) before trying again, and stops trying a Kaggle
stage by itself after 3 failures; `run` always tries at once.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from pipeline import stopping  # noqa: E402

CONFIG = ROOT / "pipeline" / "config.yaml"
STATE_DIR = ROOT / "artifacts" / "pipeline"
STAGES = ("prelabel", "cvat_import", "review_qc", "export", "release", "kaggle")
END_STAGES = ("final_test", "finished")  # after the stop rule fired; no new round starts
RESUME_STAGES = ("mine_more",)  # `continue` after a last round that picked nothing: pick round N+1
DVC_REMOTE = "team_storage"


class Waiting(Exception):
    """The loop cannot go on until someone does something (review, QC, approval, config)."""


class PipelineError(RuntimeError):
    pass


# ---------------------------------------------------------------- state
def new_state() -> dict[str, Any]:
    return {"version": 1, "round": 0, "stage": STAGES[0], "approved_exports": [], "history": [],
            "waiting": None, "last_error": None}


# change on every poll or failure: kept out of Git (.runtime.json)
RUNTIME_KEYS = ("waiting", "last_error", "retry", "request_errors")


def read_state(state_dir: Path) -> dict[str, Any]:
    path = state_dir / "state.json"
    if not path.is_file():
        return new_state()
    state = json.loads(path.read_text(encoding="utf-8"))
    if state.get("stage") not in STAGES + END_STAGES + RESUME_STAGES:
        raise PipelineError(f"{path}: unknown stage {state.get('stage')!r}")
    runtime = state_dir / ".runtime.json"
    state.update(json.loads(runtime.read_text(encoding="utf-8")) if runtime.is_file() else {})
    return state


def write_json_atomic(path: Path, data: Any) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_state(state_dir: Path, state: dict[str, Any]) -> Path:
    state_dir.mkdir(parents=True, exist_ok=True)
    path = state_dir / "state.json"
    write_json_atomic(path, {k: v for k, v in state.items() if k not in RUNTIME_KEYS})
    write_json_atomic(state_dir / ".runtime.json", {k: state.get(k) for k in RUNTIME_KEYS})
    return path


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":  # os.kill(pid, 0) would terminate the process on Windows
        import ctypes  # noqa: PLC0415

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        try:
            return bool(kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class Lock:
    """One pipeline process at a time (watch + a manual run would race on CVAT and DVC).
    A lock left by a process that no longer runs (crash, power cut) is taken over."""

    def __init__(self, state_dir: Path) -> None:
        self.path = state_dir / ".lock"

    def holder(self) -> int | None:
        try:
            pid = int(self.path.read_text(encoding="utf-8").strip() or 0)
        except (FileNotFoundError, ValueError):
            return None
        return pid if pid_alive(pid) else None

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                if self.holder() is not None:
                    return False
                print(f"Removing a stale {self.path} (its process is gone)", flush=True)
                self.path.unlink(missing_ok=True)
                continue
            os.write(descriptor, str(os.getpid()).encode())
            os.close(descriptor)
            return True
        return False

    def __enter__(self) -> "Lock":
        if not self.acquire():
            raise PipelineError(f"Another pipeline run holds {self.path} (pid {self.holder()})")
        return self

    def __exit__(self, *exc: Any) -> None:
        self.path.unlink(missing_ok=True)


# ---------------------------------------------------------------- requests from the lead
# `approve` and `continue` only leave a request file; whichever process holds the lock (a
# running `watch`, or the command itself when nothing runs) applies it at its next tick.
REQUEST_KINDS = ("approve", "continue")


def queue_request(state_dir: Path, kind: str, **data: Any) -> Path:
    if kind not in REQUEST_KINDS:
        raise ValueError(kind)
    folder = state_dir / "requests"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{time.time_ns()}-{kind}.json"
    write_json_atomic(path, {"kind": kind, "at": now(), **data})
    return path


def check_approval(state: dict[str, Any], round_number: int) -> None:
    """Only the round the loop is on, once it is in review/QC or waiting for the export."""
    if round_number != state["round"] or state["stage"] not in ("review_qc", "export"):
        raise PipelineError(f"approve --round {round_number} refused: the loop is at round {state['round']} "
                            f"{state['stage']}; only the current round can be approved, during review_qc or export")


def apply_requests(state: dict[str, Any], steps: "Steps", cfg: dict[str, Any], state_dir: Path) -> dict[str, Any]:
    folder = state_dir / "requests"
    for path in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        request = json.loads(path.read_text(encoding="utf-8"))
        try:
            if request["kind"] == "approve":
                check_approval(state, int(request["round"]))
                if request["round"] not in state["approved_exports"]:
                    state["approved_exports"].append(int(request["round"]))
                message = f"pipeline: export of round {request['round']} approved"
            else:
                state = reopen(state, steps, cfg)
                message = f"pipeline: continue after round {state['history'][-1]['round']}"
            steps.save([], [write_state(state_dir, state)], message)
            print(f"[{now()}] {message}", flush=True)
        except PipelineError as exc:
            state["request_errors"] = ((state.get("request_errors") or []) + [{**request, "error": str(exc)}])[-5:]
            write_state(state_dir, state)
            print(f"[{now()}] request {request['kind']} refused: {exc}", flush=True)
        path.unlink()
    return state


# ---------------------------------------------------------------- the loop
HEAVY_STAGES = ("kaggle", "mine_more", "final_test")  # each try uploads GBs and spends GPU quota
HEAVY_TRIES = 3  # automatic tries of a heavy stage before only a manual `run` tries it again


def backoff_seconds(failures: int) -> int:
    return min(3600, 60 * 2 ** max(0, failures - 1))  # 1, 2, 4, ... minutes, at most an hour


def check_retry(state: dict[str, Any], n: int, stage: str, force: bool) -> None:
    """After a failure, `watch` waits longer each time, and gives up on a heavy stage after
    HEAVY_TRIES; a manual `run` (force) always tries at once."""
    retry = state.get("retry")
    if force or not retry or (retry["round"], retry["stage"]) != (n, stage):
        return
    heavy = stage in HEAVY_STAGES or (stage == "prelabel" and n == 0)  # round 0 pre-label runs on Kaggle
    if heavy and retry["failures"] >= HEAVY_TRIES:
        raise Waiting(f"round {n} {stage} failed {retry['failures']} times (last: {retry['error']}); fix the cause, "
                      "then try again by hand: python pipeline/run_pipeline.py run")
    if time.time() < retry["next_at"]:
        raise Waiting(f"round {n} {stage} failed {retry['failures']} time(s); next try at "
                      f"{time.strftime('%H:%M:%S', time.localtime(retry['next_at']))} (last: {retry['error']})")


def record_failure(state: dict[str, Any], n: int, stage: str, exc: BaseException) -> None:
    error = f"{type(exc).__name__}: {exc}"
    retry = state.get("retry")
    failures = retry["failures"] + 1 if retry and (retry["round"], retry["stage"]) == (n, stage) else 1
    state["retry"] = {"round": n, "stage": stage, "failures": failures, "error": error[-500:],
                      "next_at": time.time() + backoff_seconds(failures)}
    state["last_error"] = {"round": n, "stage": stage, "error": error, "at": now()}


def advance(state: dict[str, Any], steps: "Steps", cfg: dict[str, Any], state_dir: Path,
            max_steps: int = 100, force: bool = True) -> dict[str, Any]:
    """Apply the lead's requests, then run stages until one has to wait. A stage counts as done
    only once its outputs are committed: if the commit (or dvc push) fails, the state is put
    back and the stage runs again (it detects its finished work, so nothing is redone).
    force=False (watch) honours the retry back-off after failures."""
    import copy  # noqa: PLC0415

    auto = cfg.get("automation", {})
    state = apply_requests(state, steps, cfg, state_dir)
    for _ in range(max_steps):
        n, stage = state["round"], state["stage"]
        try:
            check_retry(state, n, stage, force)
            if stage == "finished":
                stop = state["stop"]
                raise Waiting(f"the loop has finished after round {stop['round']} ({stop['reason']}); "
                              f"best round {stop['best_round']}, test mAP50-95 {stop.get('test_map50_95')}. "
                              "To go on: raise stop.max_rounds, then python pipeline/run_pipeline.py continue")
            if stage == "export" and not (auto.get("auto_export") or n in state["approved_exports"]):
                raise Waiting(f"round {n} passed QC; the lead approves the export: "
                              f"python pipeline/run_pipeline.py approve --round {n}")
            if stage == "final_test":
                info = steps.final_test(state["stop"]["best_round"], len(state.get("test_runs", [])) + 1) or {}
            elif stage == "mine_more":
                info = steps.mine_only(n) or {}
            elif stage == "kaggle":
                info = steps.kaggle(n, final=bool(stopping.last_round_known(n, cfg, steps.pool_left()))) or {}
            else:
                info = getattr(steps, stage)(n) or {}
        except Waiting as wait:
            state["waiting"] = {"round": n, "stage": stage, "reason": str(wait), "at": now()}
            write_state(state_dir, state)
            return state
        except Exception as exc:
            record_failure(state, n, stage, exc)
            write_state(state_dir, state)
            raise
        before = copy.deepcopy(state)
        outputs = info.pop("outputs", [])
        tag = info.get("tag")
        state["history"].append({"round": n, "stage": stage, "at": now(), **info})
        state["waiting"] = state["last_error"] = state["retry"] = None
        if stage == "final_test":
            state["stage"] = "finished"
            state["stop"]["test_map50_95"] = info.get("test_map50_95")
            state.setdefault("test_runs", []).append(
                {"run": len(state["test_runs"]) + 1, "after_round": n, "best_round": state["stop"]["best_round"],
                 "test_map50_95": info.get("test_map50_95"), "at": now()})
        elif stage == "mine_more":
            state["round"], state["stage"] = n + 1, STAGES[0]
        elif stage == "kaggle":
            maps = stopping.round_maps(state["history"])
            reason = stopping.stop_reason(n, maps, cfg, steps.pool_left())
            if reason:
                state["stage"] = "final_test"
                state["stop"] = {"round": n, "reason": reason, "best_round": stopping.best_round(maps),
                                 "val_map50_95": maps, "at": now()}
            else:
                state["round"], state["stage"] = n + 1, STAGES[0]
        else:
            state["stage"] = STAGES[STAGES.index(stage) + 1]
        path = write_state(state_dir, state)
        try:
            steps.save(outputs, [path], f"pipeline: round {n} {stage}", tag)
        except Exception as exc:  # not saved = not done: back to the stage, which finds its work done
            state = before
            record_failure(state, n, stage, exc)
            write_state(state_dir, state)
            raise
    raise PipelineError(f"Stopped after {max_steps} steps without waiting; check the state")


def reopen(state: dict[str, Any], steps: "Steps", cfg: dict[str, Any]) -> dict[str, Any]:
    """`continue`: a finished loop goes on with round N+1. Allowed once the stop rule no longer
    ends it after round N (raise stop.max_rounds); a plateau or target stop is the lead's call.
    The test result stays in test_runs; the next stop scores the test split again (run K+1)."""
    if state["stage"] != "finished":
        raise PipelineError(f"continue is for a finished loop; this one is at round {state['round']} {state['stage']}")
    n = state["round"]
    known = stopping.last_round_known(n, cfg, steps.pool_left())
    if known:
        raise PipelineError(f"the stop rule still ends the loop after round {n} ({known}); "
                            "raise stop.max_rounds in pipeline/config.yaml first")
    state.setdefault("stops", []).append(state.pop("stop"))
    if steps.mined(n + 1):  # the stop came after round N+1 was already picked (plateau, target)
        state["round"], state["stage"] = n + 1, STAGES[0]
    else:
        state["stage"] = "mine_more"
    state["history"].append({"round": n, "stage": "continue", "at": now()})
    return state


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


# ---------------------------------------------------------------- the real steps
class Steps:
    """Each stage calls the member's own tool; finished work is detected so a retry is safe."""

    def __init__(self, cfg: dict[str, Any], root: Path = ROOT, prelabel_mode: str | None = None) -> None:
        self.cfg, self.root = cfg, root
        self.auto = cfg.get("automation", {})
        self.prelabel_mode = prelabel_mode  # None | "replace" | "use-existing"
        self._tv3 = None
        if self.auto.get("tv3_state_dir"):  # e.g. a trial copy: keep its CVAT importer state apart
            # TV3's own override (state_directory()); LOCALAPPDATA stays as it is for dvc, git, kaggle.
            os.environ["TV3_STATE_DIR"] = str((root / self.auto["tv3_state_dir"] / "TV3CvatImporter").resolve())

    # -- helpers
    def sh(self, *command: str) -> str:
        print("$", subprocess.list2cmdline(command), flush=True)
        result = subprocess.run(command, cwd=self.root, text=True, encoding="utf-8", errors="replace",
                                capture_output=True)
        if result.stdout.strip():
            print(result.stdout.strip()[-3000:], flush=True)
        if result.returncode:
            raise PipelineError(f"{command[0]} {' '.join(command[1:3])} failed ({result.returncode}):\n"
                                f"{(result.stderr or result.stdout).strip()[-3000:]}")
        return result.stdout

    def python(self, *arguments: str) -> str:
        """Members' tools (Kaggle runs, DVC, TV1/TV2 scripts) can take hours: their output is
        shown line by line as it comes, and its tail goes into the error if they fail."""
        import collections  # noqa: PLC0415

        command = (sys.executable, "-u", *arguments)
        print("$", subprocess.list2cmdline(command), flush=True)
        tail: collections.deque[str] = collections.deque(maxlen=60)
        lines: list[str] = []
        with subprocess.Popen(command, cwd=self.root, text=True, encoding="utf-8", errors="replace",
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1) as process:
            assert process.stdout is not None
            for line in process.stdout:
                print("  " + line.rstrip(), flush=True)
                tail.append(line.rstrip())
                lines.append(line)
            code = process.wait()
        if code:
            raise PipelineError(f"{' '.join(arguments[:3])} failed ({code}):\n" + "\n".join(tail)[-3000:])
        return "".join(lines)

    def dvc_add(self, *paths: str) -> list[str]:
        self.python("-m", "dvc", "add", *paths)
        pointers = [f"{p}.dvc" for p in paths]
        ignores = sorted({(Path(p).parent / ".gitignore").as_posix() for p in paths})
        return pointers + [i for i in ignores if (self.root / i).is_file()]

    def tv3(self):
        if self._tv3 is None:
            sys.path.insert(0, str(self.root / "TV3_CVAT_QC" / "scripts"))
            import auto_import_prelabel as tv3  # noqa: PLC0415

            self._tv3 = tv3
        return self._tv3

    def save(self, outputs: list[str], extra: list[Path], message: str, tag: str | None = None) -> None:
        pointers = [p for p in outputs if p.endswith(".dvc")]
        if pointers and self.auto.get("dvc_push"):
            self.python("-m", "dvc", "push", "-r", DVC_REMOTE, *pointers)
        if not self.auto.get("git_commit", True):
            return
        paths = outputs + [p.relative_to(self.root).as_posix() for p in extra]
        self.sh("git", "add", "--", *paths)
        if self.sh("git", "diff", "--cached", "--name-only", "--", *paths).strip():
            self.sh("git", "commit", "-q", "-m", message, "--", *paths)
        if tag and not self.sh("git", "tag", "--list", tag).strip():
            self.sh("git", "tag", "-a", tag, "-m", message)

    def expected_images(self, n: int) -> set[str]:
        sys.path.insert(0, str(self.root / "scripts"))
        from common import read_csv  # noqa: PLC0415

        if n == 0:
            return {r["image_id"] for r in read_csv(self.root / "dataset" / "metadata" / "data_manifest.csv")
                    if r["active_split"] == "train_seed" and r["label_status"] == "unlabeled"}
        return {r["image_id"] for r in read_csv(self.root / "artifacts" / "hardcases" / f"round_{n}" /
                                                "selected_images.csv")}

    def kaggle_round(self, label: str, *arguments: str) -> None:
        """pipeline/kaggle_round.py; a Kaggle output kept from a failed install is installed
        instead of starting a new Kaggle run (no second upload, no second GPU run)."""
        work = self.root / ".work" / "kaggle"
        kept = sorted(p / "output" for p in work.glob(f"{label}-*") if (p / "output").is_dir())
        if kept:
            print(f"Installing the Kaggle output kept in {kept[-1]} (no new Kaggle run)", flush=True)
            self.python("-m", "pipeline.kaggle_round", *arguments, "--install-from", str(kept[-1]))
            shutil.rmtree(kept[-1].parent)
        else:
            self.python("-m", "pipeline.kaggle_round", *arguments)

    def kaggle_refs(self, n: int, *extra: str) -> tuple[str, str]:
        dataset, kernel = self.auto.get("kaggle_dataset"), self.auto.get("kaggle_kernel")
        if not (dataset and kernel):
            raise Waiting("set automation.kaggle_dataset and kaggle_kernel in pipeline/config.yaml")
        if not self.auto.get("kaggle_upload_confirmed"):
            raise Waiting("confirm the Kaggle dataset is private, then set automation.kaggle_upload_confirmed: true "
                          f"(try first: python -m pipeline.kaggle_round --round {n} {' '.join(extra)} "
                          f"--kaggle-dataset {dataset} --kaggle-kernel {kernel} --dry-run "
                          "--keep .work/kaggle_dry_run)".replace("  ", " "))
        return dataset, kernel

    # -- stages
    def prelabel(self, n: int) -> dict[str, Any]:
        """TV2 builds the draft; it runs no model here: round 0 takes the pretrained models'
        predictions from Kaggle (run first if missing), later rounds those of the Kaggle round."""
        rel = f"artifacts/prelabel/round_{n}"
        output = self.root / rel
        command = ["TV2_Prelabel/scripts/run_prelabel_round.py", "--round", str(n),
                   "--device", str(self.auto.get("prelabel_device", "cpu"))]
        if output.exists():  # decided before anything is uploaded
            run = json.loads((output / "prelabel_run.json").read_text(encoding="utf-8"))                 if (output / "prelabel_run.json").is_file() else {}
            expected = len(self.expected_images(n))
            if self.prelabel_mode == "replace":
                command.append("--replace")
            elif self.prelabel_mode == "use-existing" and run.get("images") == expected and not run.get("trial"):
                command = []
            else:
                raise Waiting(
                    f"{rel} already exists ({run.get('images', '?')} images, this round needs {expected}). "
                    "Run again with --replace-prelabel to rebuild it"
                    + (", or --use-existing-prelabel to keep it" if run.get("images") == expected else ""))
        outputs: list[str] = []
        predictions = "artifacts/predictions/round_0"
        if n == 0 and command and not (self.root / predictions / "predictions_aux.json").is_file():
            dataset, kernel = self.kaggle_refs(0, "--prelabel-round0")
            self.kaggle_round("prelabel_0", "--round", "0", "--prelabel-round0",
                              "--kaggle-dataset", dataset, "--kaggle-kernel", kernel, "--confirm-upload")
        if n == 0 and (self.root / predictions).is_dir():
            outputs += self.dvc_add(predictions)
        if command:
            self.python(*command)
        run = json.loads((output / "prelabel_run.json").read_text(encoding="utf-8"))
        if command and n == 0 and run.get("predictions") != "kaggle":
            raise PipelineError(f"{rel} was built with local models, expected the Kaggle predictions")
        return {"outputs": outputs + self.dvc_add(rel), "images": run["images"],
                "qc_candidates": run["qc_candidates"], "model_changes": run.get("model_changes")}

    def cvat_import(self, n: int) -> dict[str, Any]:
        tv3 = self.tv3()
        logger = tv3.configure_logging()
        tv3.cvat_host()
        pointer, _, _ = tv3.round_paths(n)
        dvc_hash = tv3.parse_dvc_hash((self.root / pointer).read_text(encoding="utf-8"))
        state = tv3.read_state()
        known = state["rounds"].get(str(n))
        if not (known and known.get("hash") == dvc_hash and known.get("task_id")):
            team = tv3.load_team_config(self.root / tv3.TEAM_CONFIG)
            state["rounds"][str(n)] = tv3.import_round(self.root, n, dvc_hash, tv3.get_access_token(), team, logger)
            tv3.write_state(state)
        return {"cvat_task_id": state["rounds"][str(n)]["task_id"]}

    def review_qc(self, n: int) -> dict[str, Any]:
        from cvat_sdk import make_client  # noqa: PLC0415

        tv3 = self.tv3()
        logger = tv3.configure_logging()
        state = tv3.read_state()
        round_state = state["rounds"].get(str(n))
        if not round_state:
            raise PipelineError(f"Round {n} is not in the CVAT importer state")
        with make_client(tv3.cvat_host(), access_token=tv3.get_access_token()) as client:
            if tv3.reconcile_jobs(client, round_state, logger):
                tv3.write_state(state)
            jobs, _ = tv3.collect_status(client, {"rounds": {str(n): round_state}})
        total = sum(j["frames"] for j in jobs)
        accepted = sum(j["frames"] for j in jobs if j["accepted"])
        if not jobs or accepted < total:
            in_review = sum(j["frames"] for j in jobs if j["stage"] == "annotation")
            in_qc = sum(j["frames"] for j in jobs if j["stage"] == "validation")
            raise Waiting(f"round {n} in CVAT: {accepted}/{total} images accepted, {in_review} in review, "
                          f"{in_qc} in QC, returned by QC {sum(int(j['returned_by_qc']) for j in jobs)} times")
        return {"images_accepted": accepted, "returned_by_qc": sum(int(j["returned_by_qc"]) for j in jobs)}

    def export(self, n: int) -> dict[str, Any]:
        tv3 = self.tv3()
        rel = f"artifacts/qc/round_{n}"
        exported = (tv3.read_state()["rounds"].get(str(n)) or {}).get("exported")
        if not (exported and (self.root / rel / "qc_report.json").is_file()):
            tv3.export_round(self.root, n, replace=False, dvc_push=False, logger=tv3.configure_logging())
        report = json.loads((self.root / rel / "qc_report.json").read_text(encoding="utf-8"))
        return {"outputs": self.dvc_add(rel), "images": report["images"], "edits": report["edits"]}

    def release(self, n: int) -> dict[str, Any]:
        split = json.loads((self.root / "dataset" / "metadata" / "split.json").read_text(encoding="utf-8"))
        if len(split["rounds"]) == n:
            self.python("scripts/04_update_al_round.py", "--round", str(n), "--dataset", "dataset",
                        "--selected", f"artifacts/qc/round_{n}/selected.csv",
                        "--labels", f"artifacts/qc/round_{n}/labels")
        elif len(split["rounds"]) != n + 1:
            raise PipelineError(f"dataset has {len(split['rounds'])} released rounds; round {n} cannot be released")
        outputs = self.dvc_add(f"dataset/round_{n}", "dataset/metadata")
        return {"outputs": outputs, "tag": f"al-round-{n:02d}"}

    def pool_left(self) -> int:
        """Unlabeled pool images still available for a next round (after the last release)."""
        from pipeline import pool_shards  # noqa: PLC0415

        manifest = self.root / "dataset" / "metadata" / "data_manifest.csv"
        return len(pool_shards.unlabeled_pool(pool_shards.read_rows(manifest)))

    def kaggle(self, n: int, final: bool = False) -> dict[str, Any]:
        """final: the stop rule already knows round N is the last one, so nothing is mined."""
        dataset, kernel = self.kaggle_refs(n)
        targets = [f"artifacts/models/round_{n}", f"artifacts/models/round_{n}_aux"]
        if not final:
            targets.append(f"artifacts/hardcases/round_{n + 1}")
        if not all((self.root / t).is_dir() and any((self.root / t).iterdir()) for t in targets):
            self.kaggle_round(f"round_{n}", "--round", str(n), "--kaggle-dataset", dataset,
                              "--kaggle-kernel", kernel, "--confirm-upload", "--skip-dvc-pull",
                              *(["--final"] if final else []))
        metrics = json.loads((self.root / targets[0] / "metrics.json").read_text(encoding="utf-8"))
        if final:
            return {"outputs": self.dvc_add(*targets), "map50_95": metrics.get("map50_95"), "final": True}
        report = json.loads((self.root / targets[2] / "mining_report.json").read_text(encoding="utf-8"))
        outputs = self.dvc_add(*targets, "artifacts/pool_shards")
        return {"outputs": outputs, "map50_95": metrics.get("map50_95"), "next_round_images": report["selected"],
                "unseen_disagreement": report["unseen_data"]["images_where_models_disagree"]}

    def mined(self, n: int) -> bool:
        return (self.root / "artifacts" / "hardcases" / f"round_{n}" / "selected_images.csv").is_file()

    def mine_only(self, n: int) -> dict[str, Any]:
        """After `continue`: round N is trained but picked nothing; pick round N+1 on Kaggle."""
        rel = f"artifacts/hardcases/round_{n + 1}"
        if not self.mined(n + 1):
            dataset, kernel = self.kaggle_refs(n, "--mine-only")
            self.kaggle_round(f"mine_{n}", "--round", str(n), "--mine-only",
                              "--kaggle-dataset", dataset, "--kaggle-kernel", kernel, "--confirm-upload")
        report = json.loads((self.root / rel / "mining_report.json").read_text(encoding="utf-8"))
        return {"outputs": self.dvc_add(rel, "artifacts/pool_shards"), "next_round_images": report["selected"]}

    def final_test(self, best: int, run: int = 1) -> dict[str, Any]:
        """The test split, once per stop: the best val round's YOLO26n, on Kaggle
        -> artifacts/final_test/run_K (K counts how often the test split has been used)."""
        rel = f"artifacts/final_test/run_{run}"
        if not (self.root / rel / "metrics.json").is_file():
            if not (self.root / "dataset" / "test" / "labels").is_dir():
                self.python("-m", "dvc", "pull", "-r", "base_storage", "dataset/test.dvc", "-j", "2")
            dataset, kernel = self.kaggle_refs(best, "--final-test")
            self.kaggle_round(f"final_test_{run}", "--round", str(best), "--final-test", "--test-run", str(run),
                              "--kaggle-dataset", dataset, "--kaggle-kernel", kernel, "--confirm-upload")
        metrics = json.loads((self.root / rel / "metrics.json").read_text(encoding="utf-8"))
        if metrics.get("round") != best:
            raise PipelineError(f"{rel} is for round {metrics.get('round')}, the loop chose round {best}")
        return {"outputs": self.dvc_add(rel), "best_round": best, "test_run": run,
                "test_map50_95": metrics["map50_95"], "test_map50": metrics["map50"],
                "test_images": metrics["images"], "tag": "al-final" if run == 1 else f"al-final-{run}"}


# ---------------------------------------------------------------- main
def show(state: dict[str, Any], cfg: dict[str, Any] | None = None) -> None:
    print(f"Round {state['round']}, stage: {state['stage']}  ({' -> '.join(STAGES)})")
    runs = state.get("test_runs", [])
    if runs:
        print(f"Test split used {len(runs)} time(s): " + "; ".join(
            f"run {r['run']} round {r['best_round']} mAP50-95 {r['test_map50_95']}" for r in runs)
              + (" (report every run; choosing among them by test score overfits test)" if len(runs) > 1 else ""))
    if state.get("stop"):
        stop = state["stop"]
        print(f"Stopped after round {stop['round']}: {stop['reason']}. Best round {stop['best_round']}; "
              f"test mAP50-95 {stop.get('test_map50_95', 'not measured yet')}")
    elif cfg is not None:
        s = stopping.settings(cfg)
        print(f"Stops at: {s['max_rounds']} rounds, or val mAP50-95 gain < {s['min_gain']} for {s['patience']} "
              f"rounds in a row" + (f", or val mAP50-95 >= {s['target_map50_95']}" if s["target_map50_95"]
                                    is not None else "") + ", or the pool running out")
    if state.get("waiting"):
        print(f"Waiting: {state['waiting']['reason']}")
    if state.get("last_error"):
        print(f"Last error ({state['last_error']['stage']}, {state['last_error']['at']}): "
              f"{state['last_error']['error']}")
    for request in state.get("request_errors") or []:
        print(f"Refused request {request['kind']} ({request['at']}): {request['error']}")
    queued = sorted((STATE_DIR / "requests").glob("*.json")) if (STATE_DIR / "requests").is_dir() else []
    if queued:
        print(f"Queued requests: {', '.join(p.stem.split('-', 1)[1] for p in queued)}")
    for item in state["history"][-8:]:
        extra = {k: v for k, v in item.items() if k not in ("round", "stage", "at")}
        print(f"  {item['at']}  round {item['round']} {item['stage']} done  {json.dumps(extra, ensure_ascii=False)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="Where the loop is and what it waits for")
    run_parser = sub.add_parser("run", help="Advance until a stage has to wait")
    watch_parser = sub.add_parser("watch", help="Run again every --interval seconds")
    watch_parser.add_argument("--interval", type=int, default=60)
    for p in (run_parser, watch_parser):
        group = p.add_mutually_exclusive_group()
        group.add_argument("--replace-prelabel", action="store_true",
                           help="Rebuild an existing artifacts/prelabel/round_N (the old copy is kept aside)")
        group.add_argument("--use-existing-prelabel", action="store_true",
                           help="Keep an existing complete artifacts/prelabel/round_N")
    approve = sub.add_parser("approve", help="The lead allows the export of a round after QC")
    approve.add_argument("--round", type=int, required=True)
    sub.add_parser("continue", help="A finished loop goes on (raise stop.max_rounds first)")
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    if args.command == "status":
        show(read_state(STATE_DIR), cfg)
        return 0
    mode = ("replace" if getattr(args, "replace_prelabel", False)
            else "use-existing" if getattr(args, "use_existing_prelabel", False) else None)
    if args.command in ("approve", "continue"):
        state = read_state(STATE_DIR)
        if args.command == "approve":
            check_approval(state, args.round)  # refused at once; checked again when it is applied
            queue_request(STATE_DIR, "approve", round=args.round)
        else:
            queue_request(STATE_DIR, "continue")
        lock = Lock(STATE_DIR)
        if not lock.acquire():  # a running watch applies it at its next tick
            print(f"{args.command} queued; the running pipeline (pid {lock.holder()}) applies it within a minute.")
            return 0
        try:
            state = advance(read_state(STATE_DIR), Steps(cfg, prelabel_mode=mode), cfg, STATE_DIR)
        finally:
            lock.__exit__()
        show(state, cfg)
        return 0
    with Lock(STATE_DIR):
        if args.command == "run":
            state = advance(read_state(STATE_DIR), Steps(cfg, prelabel_mode=mode), cfg, STATE_DIR)
        else:
            if args.interval < 15:
                parser.error("--interval must be at least 15 seconds")
            while True:
                # config.yaml and the state are read again every tick: edits and requests apply
                cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
                state = read_state(STATE_DIR)
                try:
                    state = advance(state, Steps(cfg, prelabel_mode=mode), cfg, STATE_DIR, force=False)
                    print(f"[{now()}] {state['waiting']['reason'] if state.get('waiting') else 'ok'}", flush=True)
                except Exception as exc:  # recorded in the state; tried again after a back-off
                    print(f"[{now()}] round {state['round']} {state['stage']} failed: {exc}", flush=True)
                    state = read_state(STATE_DIR)
                if state["stage"] == "finished" and not any((STATE_DIR / "requests").glob("*.json")):
                    break
                time.sleep(args.interval)
    show(state, cfg)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except PipelineError as exc:
        raise SystemExit(f"ERROR: {exc}")
