#!/usr/bin/env python3
"""Build prelabeled_dataset.zip: images + draft labels in the Ultralytics YOLO layout CVAT imports.

  data.yaml, train.txt, images/train/*.jpg, labels/train/*.txt

The exact layout CVAT expects should be confirmed once by exporting a tiny task from CVAT
("Ultralytics YOLO Detection 1.0") and comparing; adjust here if it differs.

  python make_package.py --images-dir dataset/train_seed/images --labels-dir artifacts/prelabel/round_0/labels \
      --batch-csv artifacts/prelabel/round_0/batch_r0.csv --out artifacts/prelabel/round_0/prelabeled_dataset.zip
"""
import argparse, csv, zipfile
from pathlib import Path

NAMES = ["car", "bus", "truck", "traffic sign", "traffic light", "pedestrian"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", required=True); ap.add_argument("--labels-dir", required=True)
    ap.add_argument("--batch-csv", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.batch_csv, newline="", encoding="utf-8") as f:
        files = sorted(r["file_name"] for r in csv.DictReader(f))
    idx = {p.name: p for p in Path(a.images_dir).rglob("*.jpg")}
    miss_img = [f for f in files if f not in idx]
    miss_lab = [f for f in files if not (Path(a.labels_dir) / (Path(f).stem + ".txt")).exists()]
    if miss_img or miss_lab:
        raise SystemExit(f"missing images: {len(miss_img)} {miss_img[:3]}; missing labels: {len(miss_lab)} {miss_lab[:3]}")
    yaml = "path: .\ntrain: train.txt\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES))
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_STORED) as z:
        z.writestr("data.yaml", yaml)
        z.writestr("train.txt", "".join(f"images/train/{f}\n" for f in files))
        for f in files:
            z.write(idx[f], f"images/train/{f}")
            z.write(Path(a.labels_dir) / (Path(f).stem + ".txt"), f"labels/train/{Path(f).stem}.txt")
    print(f"{len(files)} images -> {a.out} ({Path(a.out).stat().st_size / 1e6:.1f} MB)")

if __name__ == "__main__":
    main()
