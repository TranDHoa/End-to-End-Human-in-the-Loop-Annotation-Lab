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

After each step the outputs are `dvc add`-ed, optionally `dvc push`-ed (automation.dvc_push)
and their pointers committed on the current branch (automation.git_commit). Nothing is pushed
to Git. A failed step is recorded and retried on the next run; finished work is not redone.
"""
from __future__ import annotations

import argparse
import json
import os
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


RUNTIME_KEYS = ("waiting", "last_error")  # change on every poll: kept out of Git (.runtime.json)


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


class Lock:
    """One pipeline process at a time (watch + a manual run would race on CVAT and DVC)."""

    def __init__(self, state_dir: Path) -> None:
        self.path = state_dir / ".lock"

    def __enter__(self) -> "Lock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise PipelineError(f"Another pipeline run holds {self.path} (pid {self.path.read_text().strip()}); "
                                "if none is running, delete that file") from None
        os.write(descriptor, str(os.getpid()).encode())
        os.close(descriptor)
        return self

    def __exit__(self, *exc: Any) -> None:
        self.path.unlink(missing_ok=True)


# ---------------------------------------------------------------- the loop
def advance(state: dict[str, Any], steps: "Steps", cfg: dict[str, Any], state_dir: Path,
            max_steps: int = 100) -> dict[str, Any]:
    """Run stages until one has to wait. Every finished stage is saved and committed at once."""
    auto = cfg.get("automation", {})
    for _ in range(max_steps):
        n, stage = state["round"], state["stage"]
        try:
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
            state["last_error"] = None
            write_state(state_dir, state)
            return state
        except Exception as exc:
            state["last_error"] = {"round": n, "stage": stage, "error": f"{type(exc).__name__}: {exc}", "at": now()}
            write_state(state_dir, state)
            raise
        outputs = info.pop("outputs", [])
        tag = info.get("tag")
        state["history"].append({"round": n, "stage": stage, "at": now(), **info})
        state["waiting"] = state["last_error"] = None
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
        steps.save(outputs, [path], f"pipeline: round {n} {stage}", tag)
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
            # TV3 keeps its state under %LOCALAPPDATA%\TV3CvatImporter (see state_directory()).
            os.environ["LOCALAPPDATA"] = str((root / self.auto["tv3_state_dir"]).resolve())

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
        return self.sh(sys.executable, *arguments)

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
            self.python("-m", "pipeline.kaggle_round", "--round", "0", "--prelabel-round0",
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
            self.python("-m", "pipeline.kaggle_round", "--round", str(n), "--kaggle-dataset", dataset,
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
            self.python("-m", "pipeline.kaggle_round", "--round", str(n), "--mine-only",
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
            self.python("-m", "pipeline.kaggle_round", "--round", str(best), "--final-test", "--test-run", str(run),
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
    steps = Steps(cfg, prelabel_mode=mode)
    with Lock(STATE_DIR):
        state = read_state(STATE_DIR)
        if args.command == "approve":
            if args.round not in state["approved_exports"]:
                state["approved_exports"].append(args.round)
            write_state(STATE_DIR, state)
            print(f"Export of round {args.round} approved.")
            state = advance(state, steps, cfg, STATE_DIR)
        elif args.command == "continue":
            state = reopen(state, steps, cfg)
            path = write_state(STATE_DIR, state)
            steps.save([], [path], f"pipeline: continue after round {state['history'][-1]['round']}")
            print(f"Loop reopened at round {state['round']} {state['stage']}.")
            state = advance(state, steps, cfg, STATE_DIR)
        elif args.command == "run":
            state = advance(state, steps, cfg, STATE_DIR)
        else:
            if args.interval < 15:
                parser.error("--interval must be at least 15 seconds")
            while True:
                try:
                    state = advance(state, steps, cfg, STATE_DIR)
                    print(f"[{now()}] {state['waiting']['reason'] if state.get('waiting') else 'ok'}", flush=True)
                except Exception as exc:  # recorded in the state; try again next time
                    print(f"[{now()}] round {state['round']} {state['stage']} failed: {exc}", flush=True)
                    state = read_state(STATE_DIR)
                if state["stage"] == "finished":
                    break
                time.sleep(args.interval)
    show(state, cfg)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except PipelineError as exc:
        raise SystemExit(f"ERROR: {exc}")
