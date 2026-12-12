#!/usr/bin/env python3
"""Build a separate copy of the project that runs the real loop on a ready-made dataset
(TV1's dataset_2k / dataset_10k, downloaded from Drive).

  python pipeline/make_profile.py --dataset <...>/dataset_2k --out <...>/run-2k --budget 100
  cd <...>/run-2k
  python pipeline/run_pipeline.py watch --interval 60

Unlike make_trial.py (which cuts a few images out of the full dataset) this takes a whole
dataset folder as it is: train_seed/, val/ (with labels), test/ (with labels), pool/ and
metadata/ (data_manifest.csv, split.json, class_distribution.csv). gt_labels/ is never copied:
the copy must not hold the answers for the images people review.

The copy has its own Git repository, DVC project (remotes point at a local folder), pipeline
state and TV3 importer state. CVAT and the Kaggle dataset/kernel in pipeline/config.yaml are
shared with every other run.
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import yaml  # noqa: E402

from common import read_csv  # noqa: E402

SPLITS = ("train_seed", "val", "test", "pool")
LABELED = ("val", "test")


def run(command: list[str], cwd: Path) -> str:
    result = subprocess.run(command, cwd=cwd, text=True, capture_output=True)
    if result.returncode:
        raise SystemExit(f"{' '.join(command[:3])} failed:\n{(result.stderr or result.stdout).strip()}")
    return result.stdout


def check_dataset(src: Path) -> dict[str, int]:
    """Every manifest row has its image (and its label for val/test) and nothing extra."""
    meta = src / "metadata"
    for name in ("data_manifest.csv", "split.json", "class_distribution.csv"):
        if not (meta / name).is_file():
            raise SystemExit(f"{meta / name} is missing; the dataset needs TV1's metadata")
    rows = read_csv(meta / "data_manifest.csv")
    counts = {split: 0 for split in SPLITS}
    for row in rows:
        split = row["base_split"]
        if split not in counts:
            raise SystemExit(f"Unknown base_split {split!r} for {row['image_id']}")
        if row["active_split"] != split or row["selected_round"]:
            raise SystemExit("The dataset already has released rounds; start from a fresh base release")
        counts[split] += 1
        if not (src / row["image_path"]).is_file():
            raise SystemExit(f"Missing image {src / row['image_path']}")
        if split in LABELED and not (src / row["label_path"]).is_file():
            raise SystemExit(f"Missing label {src / row['label_path']}")
    for split in SPLITS:
        on_disk = sum(1 for _ in (src / split / "images").glob("*"))
        if on_disk != counts[split]:
            raise SystemExit(f"{split}: {on_disk} files in images/, {counts[split]} rows in the manifest")
    if not counts["train_seed"] or not counts["val"] or not counts["pool"]:
        raise SystemExit(f"Need seed, val and pool images; got {counts}")
    return counts


def build(src: Path, out: Path, budget: int, max_rounds: int, auto_export: bool) -> None:
    counts = check_dataset(src)

    # 1. code at HEAD, as its own repository
    if run(["git", "status", "--porcelain", "--untracked-files=no"], ROOT).strip():
        print("Note: uncommitted changes are not in the copy (it uses the code at HEAD).")
    archive = subprocess.run(["git", "archive", "--format=tar", "HEAD"], cwd=ROOT, capture_output=True, check=True)
    out.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
        tar.extractall(out, filter="data")

    # 2. the dataset (the full dataset's pointers and the earlier rounds' outputs are dropped)
    dataset = out / "dataset"
    for pointer in dataset.glob("*.dvc"):
        pointer.unlink()
    for pointer in (out / "artifacts").rglob("*.dvc"):
        pointer.unlink()
    state = out / "artifacts" / "pipeline"
    for name in ("state.json", ".runtime.json"):
        (state / name).unlink(missing_ok=True)
    for split in SPLITS:
        shutil.copytree(src / split, dataset / split)
    shutil.copytree(src / "metadata", dataset / "metadata")
    split = json.loads((dataset / "metadata" / "split.json").read_text(encoding="utf-8"))
    if split.get("rounds"):
        raise SystemExit("split.json already lists released rounds; start from a fresh base release")

    # 3. settings for this dataset
    cfg_path = out / "pipeline" / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    pool = counts["pool"]
    cfg["pool"]["shard_size"] = min(int(cfg["pool"]["shard_size"]), pool)
    cfg["selection"]["budget"] = budget
    cfg["stop"] = {**cfg.get("stop", {}), "max_rounds": max_rounds}
    cfg["automation"].update(auto_export=auto_export, dvc_push=False, git_commit=True, tv3_state_dir=".tv3_state")
    header = (f"# RUN COPY of {src.name} (pipeline/make_profile.py): {counts['train_seed']} seed, "
              f"{counts['val']} val, {counts['test']} test, {pool} pool images.\n")
    cfg_path.write_text(header + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    shutil.copy2(ROOT / "TV3_CVAT_QC" / "configs" / "qc_team.yaml", out / "TV3_CVAT_QC" / "configs" / "qc_team.yaml")
    with (out / ".gitignore").open("a", encoding="utf-8") as stream:
        stream.write("\n# run copy only\n/.tv3_state/\n/.dvc_local_remote/\n")

    # 4. Git + DVC with a local remote (dvc pull/push never reach the team's storage)
    python = sys.executable
    run(["git", "init", "-q", "-b", "main"], out)
    run([python, "-m", "dvc", "init", "-q", "-f"], out)
    remote = (out / ".dvc_local_remote").as_posix()
    for name in ("team_storage", "base_storage"):
        run([python, "-m", "dvc", "remote", "add", "--local", "-f", name, remote], out)
    run([python, "-m", "dvc", "add", "-q", *[f"dataset/{s}" for s in SPLITS], "dataset/metadata"], out)
    run([python, "-m", "dvc", "push", "-q", "-r", "base_storage"], out)
    run(["git", "add", "-A"], out)
    run(["git", "commit", "-q", "-m", f"run copy: {src.name} base release"], out)
    run(["git", "tag", "data-v1.0.0"], out)
    hard = budget - round(budget * float(cfg["selection"].get("control_fraction", 0.1)))
    print(f"Run copy: {out}\n  {counts}; shard {cfg['pool']['shard_size']}, budget {budget} "
          f"({hard} hard + {budget - hard} random), max {max_rounds} rounds, auto_export {auto_export}\n"
          f"Next: cd {out}\n  python pipeline/run_pipeline.py watch --interval 60")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True, help="folder with train_seed/ val/ test/ pool/ metadata/")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=100, help="images per round from round 1 on")
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--auto-export", action="store_true", help="export after QC without the lead's approval")
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; delete it to build a fresh copy")
    build(args.dataset.resolve(), args.out.resolve(), args.budget, args.max_rounds, args.auto_export)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
