#!/usr/bin/env python3
"""Build a small, separate copy of the project to try the whole pipeline on ~10 images.

  python pipeline/make_trial.py                       # -> .work/pipeline_trial
  cd .work/pipeline_trial
  python pipeline/run_pipeline.py run                 # the real loop, on the small data

What it contains (nothing in it touches the real dataset, Git history, DVC remotes or the
real CVAT importer state):
  * the code at HEAD (git archive), in its own Git repository and DVC project
  * dataset/train_seed  --seed-images real seed images (round 0 labels them)
  * dataset/pool        --pool-images other real seed images, playing the unlabeled pool
  * dataset/val         --val-images real val images with their ground-truth labels
  * dataset/test        --test-images other real val images (with labels), playing the test split
  * stop.max_rounds     --max-rounds (2), so the trial also reaches the stop and the final test
  * dataset/metadata    a manifest/split.json for just these images (TV1's rules still apply)
  * DVC remotes team_storage/base_storage pointed at a local folder (.dvc_trial_remote)
  * pipeline/config.yaml: tiny shards and budget, 1 epoch, CVAT importer state kept in
    .tv3_state; Kaggle settings copied from the real config

Only CVAT (a new task named "TV2 prelabel round_0 ...") and Kaggle (new versions of the
configured dataset/kernel) are shared with the real run; delete the CVAT task afterwards.
"""
from __future__ import annotations

import argparse
import hashlib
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

from common import read_csv, write_csv  # noqa: E402


def run(command: list[str], cwd: Path) -> str:
    result = subprocess.run(command, cwd=cwd, text=True, capture_output=True)
    if result.returncode:
        raise SystemExit(f"{' '.join(command[:3])} failed:\n{(result.stderr or result.stdout).strip()}")
    return result.stdout


def singleton_rows(rows: list[dict[str, str]], split: str, label_status: str) -> list[dict[str, str]]:
    """Images alone in their leakage group (so any subset is made of whole groups), in a
    fixed pseudo-random order."""
    sizes: dict[str, int] = {}
    for row in rows:
        sizes[row["group_id"]] = sizes.get(row["group_id"], 0) + 1
    chosen = [r for r in rows if r["active_split"] == split and r["label_status"] == label_status
              and sizes[r["group_id"]] == 1]
    return sorted(chosen, key=lambda r: hashlib.sha256(r["image_id"].encode()).hexdigest())


def build(out: Path, seed_n: int, pool_n: int, val_n: int, test_n: int, max_rounds: int) -> None:
    dataset = ROOT / "dataset"
    manifest = read_csv(dataset / "metadata" / "data_manifest.csv")
    fields = list(manifest[0])
    seed_rows = singleton_rows(manifest, "train_seed", "unlabeled")
    labeled_val = singleton_rows(manifest, "val", manifest_val_status(manifest))
    # the real test split is not on this machine: other real val images play it
    val_rows, test_rows = labeled_val[:val_n], labeled_val[val_n:val_n + test_n]
    if len(seed_rows) < seed_n + pool_n or len(val_rows) < val_n or len(test_rows) < test_n:
        raise SystemExit("Not enough single-image groups for the requested sizes")
    seed, pool = seed_rows[:seed_n], seed_rows[seed_n:seed_n + pool_n]

    # 1. code at HEAD, as its own repository
    if run(["git", "status", "--porcelain", "--untracked-files=no"], ROOT).strip():
        print("Note: uncommitted changes are not in the trial (it uses the code at HEAD).")
    archive = subprocess.run(["git", "archive", "--format=tar", "HEAD"], cwd=ROOT, capture_output=True, check=True)
    out.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
        tar.extractall(out, filter="data")

    # 2. the small dataset (the real pointers of splits the trial does not have are dropped)
    trial = out / "dataset"
    for pointer in ("test.dvc", "gt_labels.dvc", "train_seed.dvc", "pool.dvc", "val.dvc", "metadata.dvc"):
        (trial / pointer).unlink(missing_ok=True)
    for pointer in (out / "artifacts").rglob("*.dvc"):  # the real rounds' outputs: the trial starts empty
        pointer.unlink()
    rows = []
    for row in seed:
        copy(dataset / row["image_path"], trial / "train_seed" / "images" / row["image_id"])
        rows.append(dict(row))
    for row in pool:  # a real seed image, playing an unlabeled pool image here
        copy(dataset / row["image_path"], trial / "pool" / "images" / row["image_id"])
        rows.append({**row, "base_split": "pool", "active_split": "pool",
                     "image_path": f"pool/images/{row['image_id']}", "label_path": ""})
    for row in val_rows:
        copy(dataset / row["image_path"], trial / "val" / "images" / row["image_id"])
        copy(dataset / row["label_path"], trial / "val" / "labels" / Path(row["label_path"]).name)
        rows.append(dict(row))
    for row in test_rows:  # a real val image, playing a test image here
        name = Path(row["label_path"]).name
        copy(dataset / row["image_path"], trial / "test" / "images" / row["image_id"])
        copy(dataset / row["label_path"], trial / "test" / "labels" / name)
        rows.append({**row, "base_split": "test", "active_split": "test",
                     "image_path": f"test/images/{row['image_id']}", "label_path": f"test/labels/{name}"})
    meta = trial / "metadata"
    meta.mkdir(parents=True)
    write_csv(meta / "data_manifest.csv", rows, fields)
    shutil.copy2(dataset / "metadata" / "class_distribution.csv", meta / "class_distribution.csv")
    split = json.loads((dataset / "metadata" / "split.json").read_text(encoding="utf-8"))
    split.update(base_total=len(rows), active_pool_count=len(pool), rounds=[], trial=True,
                 quotas={"train_seed": len(seed), "val": len(val_rows), "test": len(test_rows), "pool": len(pool)})
    (meta / "split.json").write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")

    # 3. settings for a small, fast run
    cfg_path = out / "pipeline" / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    real = yaml.safe_load((ROOT / "pipeline" / "config.yaml").read_text(encoding="utf-8"))["automation"]
    cfg["pool"]["shard_size"] = max(1, pool_n // 2)
    cfg["selection"]["budget"] = seed_n
    cfg["training"].update(epochs_first=1, epochs_next=1)
    cfg["stop"] = {**cfg.get("stop", {}), "max_rounds": max_rounds}
    cfg["automation"].update({k: real.get(k, cfg["automation"].get(k)) for k in
                              ("kaggle_dataset", "kaggle_kernel", "kaggle_upload_confirmed")})
    cfg["automation"].update(dvc_push=False, git_commit=True, tv3_state_dir=".tv3_state")
    cfg_path.write_text("# TRIAL copy (pipeline/make_trial.py): small data, 1 epoch.\n"
                        + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    shutil.copy2(ROOT / "TV3_CVAT_QC" / "configs" / "qc_team.yaml", out / "TV3_CVAT_QC" / "configs" / "qc_team.yaml")
    with (out / ".gitignore").open("a", encoding="utf-8") as stream:
        stream.write("\n# trial only\n/.tv3_state/\n/.dvc_trial_remote/\n")

    # 4. Git + DVC with a local remote (dvc pull/push never reach the team's storage)
    python = sys.executable
    run(["git", "init", "-q", "-b", "main"], out)
    run([python, "-m", "dvc", "init", "-q", "-f"], out)
    remote = (out / ".dvc_trial_remote").as_posix()
    for name in ("team_storage", "base_storage"):
        run([python, "-m", "dvc", "remote", "add", "--local", "-f", name, remote], out)
    run([python, "-m", "dvc", "add", "-q", "dataset/train_seed", "dataset/pool", "dataset/val", "dataset/test",
         "dataset/metadata"], out)
    run(["git", "add", "-A"], out)
    run(["git", "commit", "-q", "-m", "trial: small copy of the project for a pipeline test run"], out)
    print(f"Trial project: {out}\n  {len(seed)} seed, {len(pool)} pool, {len(val_rows)} val, "
          f"{len(test_rows)} test images; shard {cfg['pool']['shard_size']}, budget {cfg['selection']['budget']}, "
          f"1 epoch, stops after {max_rounds} rounds\n"
          f"Next: cd {out}\n  python pipeline/run_pipeline.py run")


def manifest_val_status(rows: list[dict[str, str]]) -> str:
    statuses = {r["label_status"] for r in rows if r["active_split"] == "val"}
    if len(statuses) != 1:
        raise SystemExit(f"Unexpected val label_status values {statuses}")
    return statuses.pop()


def copy(source: Path, target: Path) -> None:
    if not source.is_file():
        raise SystemExit(f"Missing {source}; dvc pull the real dataset first")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / ".work" / "pipeline_trial")
    parser.add_argument("--seed-images", type=int, default=10)
    parser.add_argument("--pool-images", type=int, default=60)
    parser.add_argument("--val-images", type=int, default=20)
    parser.add_argument("--test-images", type=int, default=20)
    parser.add_argument("--max-rounds", type=int, default=2, help="stop.max_rounds of the trial")
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; delete it to build a fresh trial")
    build(args.out.resolve(), args.seed_images, args.pool_images, args.val_images, args.test_images,
          args.max_rounds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
