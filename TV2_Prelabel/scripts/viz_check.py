#!/usr/bin/env python3
"""Draw draft YOLO labels on images for a quick visual check.

  python viz_check.py --images-dir dataset/train_seed/images --labels-dir artifacts/prelabel/round_0_probe/labels \
      --out artifacts/prelabel/round_0_probe/viz --n 20
"""
import argparse
from pathlib import Path
from PIL import Image, ImageDraw

NAMES = {0: "car", 1: "bus", 2: "truck", 3: "sign", 4: "light", 5: "ped"}
COLORS = {0: (0, 200, 0), 1: (255, 160, 0), 2: (255, 0, 0), 3: (0, 120, 255), 4: (255, 0, 255), 5: (255, 255, 0)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", required=True); ap.add_argument("--labels-dir", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    imgs = {p.stem: p for p in Path(a.images_dir).rglob("*.jpg")}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    done = 0
    for lab in sorted(Path(a.labels_dir).glob("*.txt")):
        if lab.stem not in imgs:
            continue
        im = Image.open(imgs[lab.stem]).convert("RGB"); d = ImageDraw.Draw(im); w, h = im.size
        for line in lab.read_text().splitlines():
            c, cx, cy, bw, bh = line.split()[:5]; c = int(c)
            x1, y1, x2, y2 = (float(cx) - float(bw) / 2) * w, (float(cy) - float(bh) / 2) * h, (float(cx) + float(bw) / 2) * w, (float(cy) + float(bh) / 2) * h
            d.rectangle([x1, y1, x2, y2], outline=COLORS.get(c, (255, 255, 255)), width=3)
            d.text((x1 + 2, max(0, y1 - 11)), NAMES.get(c, str(c)), fill=COLORS.get(c, (255, 255, 255)))
        im.save(out / f"{lab.stem}.jpg", quality=90); done += 1
        if done >= a.n:
            break
    print(f"saved {done} images to {out}")

if __name__ == "__main__":
    main()
