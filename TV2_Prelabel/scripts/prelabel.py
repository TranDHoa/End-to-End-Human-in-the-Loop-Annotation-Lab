#!/usr/bin/env python3
"""M50 - Part 2: auto pre-labeling.

Reads a manifest + image dir, runs one or more detectors (Ultralytics), and writes
  predictions_r{N}_{model}.json   raw boxes (conf >= --conf-raw), pixel xyxy, M50 class ids
  prelabel_yolo/                  draft YOLO labels (5 cols) from the PRIMARY model, conf >= --conf-draft
  r{N}_prelabel_yolo.zip          zip of the above for CVAT import (verify structure against a CVAT export)
  prelabel_meta_r{N}.json         parameters, counts, timing (reproducibility)

Example:
  python prelabel.py --manifest data/rounds/r1/manifest_r1.csv --images-dir dataset/pool \
      --round 1 --limit 500 --models yolo26n.pt rtdetr-l.pt --out data/rounds/r1
"""
import argparse, csv, hashlib, json, os, time, zipfile
from pathlib import Path

# M50 class order is fixed (data.yaml): do not change.
M50_NAMES = {0: "car", 1: "bus", 2: "truck", 3: "traffic sign", 4: "traffic light", 5: "pedestrian"}
# COCO id -> M50 id  (car, bus, truck, stop sign, traffic light, person)
COCO2M50 = {2: 0, 5: 1, 7: 2, 11: 3, 9: 4, 0: 5}
COCO_BIKE = {1, 3}  # bicycle, motorcycle: kept only to detect riders
PRIMARY_DEFAULT = 0  # index in --models used for the CVAT draft


# ---------- pure helpers (unit-testable) ----------
def xyxy_to_yolo(x1, y1, x2, y2, w, h):
    cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
    bw, bh = (x2 - x1) / w, (y2 - y1) / h
    return cx, cy, bw, bh

def yolo_to_xyxy(cx, cy, bw, bh, w, h):
    return (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h

def clip_box(x1, y1, x2, y2, w, h):
    return max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)

def to_yolo_line(cls, x1, y1, x2, y2, w, h):
    cx, cy, bw, bh = xyxy_to_yolo(x1, y1, x2, y2, w, h)
    return f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"

def split_detections(dets, w, h):
    """dets: iterable of (coco_cls, conf, x1, y1, x2, y2). Returns (boxes, aux) with M50 ids."""
    boxes, aux = [], []
    for c, conf, x1, y1, x2, y2 in dets:
        x1, y1, x2, y2 = clip_box(x1, y1, x2, y2, w, h)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        rec = dict(conf=round(float(conf), 4), x1=round(x1, 1), y1=round(y1, 1), x2=round(x2, 1), y2=round(y2, 1))
        if c in COCO2M50:
            boxes.append(dict(cls=COCO2M50[c], **rec))
        elif c in COCO_BIKE:
            aux.append(dict(coco_cls=int(c), **rec))
    return boxes, aux

def apply_rider_policy(boxes, aux, policy="keep", ioa=0.4):
    """policy=drop: remove pedestrian boxes mostly (>= ioa of their area) inside a bicycle/motorcycle box."""
    if policy == "keep" or not aux:
        return boxes
    def inter(a, b):
        iw = min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]); ih = min(a["y2"], b["y2"]) - max(a["y1"], b["y1"])
        return max(0, iw) * max(0, ih)
    out = []
    for b in boxes:
        if b["cls"] == 5:
            area = (b["x2"] - b["x1"]) * (b["y2"] - b["y1"])
            if area > 0 and any(inter(b, a) / area >= ioa for a in aux):
                continue
        out.append(b)
    return out


# ---------- IO ----------
def read_manifest(path, round_no=None, split=None, limit=None):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if round_no is not None and rows and "round" in rows[0]:
        rows = [r for r in rows if str(r["round"]) == str(round_no)]
    if split and rows and "split" in rows[0]:
        rows = [r for r in rows if r["split"] == split]
    rows.sort(key=lambda r: r["file_name"])  # deterministic order
    return rows[:limit] if limit else rows

def sha256_file(p, n=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(n):
            h.update(chunk)
    return h.hexdigest()[:16]

def load_model(weights):
    from ultralytics import RTDETR, YOLO
    return RTDETR(weights) if "rtdetr" in Path(weights).name.lower() else YOLO(weights)

def run_model(weights, files, out_json, imgsz, conf_raw, device, batch=16):
    """Runs inference with resume. Returns dict file_name -> {w,h,boxes,aux}."""
    res = {}
    if out_json.exists():  # reuse cache only if it was produced with the same model/imgsz/conf
        old = json.loads(out_json.read_text(encoding="utf-8"))
        if (old.get("model"), old.get("imgsz"), old.get("conf_raw")) == (str(weights), imgsz, conf_raw):
            res = old["images"]
        else:
            print(f"[{Path(weights).name}] cached predictions use different params -> recomputing", flush=True)
    todo = [p for p in files if p.name not in res]
    if todo:
        model = load_model(weights)
        t0 = time.time()
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            for r in model.predict([str(p) for p in chunk], imgsz=imgsz, conf=conf_raw, device=device,
                                   verbose=False, max_det=300):
                h, w = r.orig_shape
                dets = zip(r.boxes.cls.int().tolist(), r.boxes.conf.tolist(), *zip(*r.boxes.xyxy.tolist())) \
                    if len(r.boxes) else []
                boxes, aux = split_detections(dets, w, h)
                res[Path(r.path).name] = dict(w=w, h=h, boxes=boxes, aux=aux)
            save_json(out_json, dict(model=str(weights), weights_sha256=sha256_file(weights) if os.path.exists(weights) else None,
                                     imgsz=imgsz, conf_raw=conf_raw, images=res))
            print(f"[{Path(weights).name}] {min(i + batch, len(todo))}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
    return res

def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)  # atomic: safe to resume after a crash


VEHICLES = {0, 1, 2}  # car, bus, truck compete for the same object -> one shared group

def _iou(a, b):
    iw = min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]); ih = min(a["y2"], b["y2"]) - max(a["y1"], b["y1"])
    if iw <= 0 or ih <= 0:
        return 0.0
    i = iw * ih
    return i / ((a["x2"] - a["x1"]) * (a["y2"] - a["y1"]) + (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]) - i)

def dedupe_cross_class(boxes, iou_thr=0.6):
    """Keep the highest-conf box among overlapping boxes of the same group.
    car/bus/truck form one group (one physical vehicle -> one box); other classes dedupe within themselves."""
    if iou_thr is None or iou_thr <= 0:
        return boxes
    key = lambda b: "veh" if b["cls"] in VEHICLES else b["cls"]
    kept = []
    for b in sorted(boxes, key=lambda b: -b["conf"]):
        if all(key(k) != key(b) or _iou(k, b) < iou_thr for k in kept):
            kept.append(b)
    return kept

def make_draft_boxes(p, conf_draft, rider_policy="keep", conf_cls=None, dedupe_iou=0.6, hood_y=1.0):
    """Raw predictions of one image -> boxes that go into the CVAT draft.
    hood_y < 1 drops boxes whose centre lies below that fraction of the image height
    (dashboard / bonnet reflections). 1.0 = off."""
    conf_cls = conf_cls or {}
    bx = [b for b in p["boxes"] if b["conf"] >= conf_cls.get(b["cls"], conf_draft)]
    if hood_y < 1.0:
        bx = [b for b in bx if (b["y1"] + b["y2"]) / 2 / p["h"] <= hood_y]
    bx = dedupe_cross_class(bx, dedupe_iou)
    return apply_rider_policy(bx, [a for a in p["aux"] if a["conf"] >= conf_draft], rider_policy)

def parse_conf_cls(s):
    """'4=0.15,0=0.3' -> {4: 0.15, 0: 0.3}"""
    return {int(k): float(v) for k, v in (kv.split("=") for kv in s.split(","))} if s else {}

def write_draft(preds, out_dir, conf_draft, rider_policy, conf_cls=None, dedupe_iou=0.6, hood_y=1.0):
    lab = out_dir / "labels"  # repo contract: artifacts/prelabel/round_N/labels/<image_stem>.txt
    lab.mkdir(parents=True, exist_ok=True)
    counts = {n: 0 for n in M50_NAMES.values()}
    empty = 0
    for fn, p in preds.items():
        bx = make_draft_boxes(p, conf_draft, rider_policy, conf_cls, dedupe_iou, hood_y)
        lines = [to_yolo_line(b["cls"], b["x1"], b["y1"], b["x2"], b["y2"], p["w"], p["h"]) for b in bx]
        for b in bx:
            counts[M50_NAMES[b["cls"]]] += 1
        empty += not lines
        (lab / (Path(fn).stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    names = ", ".join(f"{k}: {v}" for k, v in M50_NAMES.items())
    (out_dir / "data.yaml").write_text(f"path: .\ntrain: images/train\nnames: {{{names}}}\n", encoding="utf-8")
    return counts, empty

def zip_dir(d, zpath):
    """Zips only data.yaml + labels/ (what CVAT import needs), not the JSON/report files."""
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(d.rglob("*")):
            rel = p.relative_to(d).as_posix()
            if p.is_file() and (rel == "data.yaml" or rel.startswith("labels/")):
                z.write(p, rel)

def write_report(path, meta, n_models):
    c = meta["draft_boxes_per_class"]
    lines = [f"# Pre-label report - round {meta['round']}", "",
             f"- Images: {meta['n_images']}  | models: {', '.join(meta['models'])} (primary = first)",
             f"- imgsz {meta['imgsz']}, conf_raw {meta['conf_raw']}, conf_draft {meta['conf_draft']}, conf_cls {meta.get('conf_cls')}, dedupe_iou {meta.get('dedupe_iou')}, hood_y {meta.get('hood_y')}, rider_policy {meta['rider_policy']}",
             f"- Empty draft images: {meta['draft_empty_images']}  | total time: {meta['total_sec']}s", "",
             "| class | draft boxes |", "|---|---|"] + [f"| {k} | {v} |" for k, v in c.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="yaml with the same keys as the options (underscores); CLI overrides it")
    ap.add_argument("--manifest", default=None); ap.add_argument("--images-dir", default=None)
    ap.add_argument("--out", default=None); ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--limit", type=int, default=500); ap.add_argument("--split", default=None)
    ap.add_argument("--models", nargs="+", default=None, help="first one = primary (draft for CVAT)")
    ap.add_argument("--imgsz", type=int, default=640); ap.add_argument("--device", default="cpu")
    ap.add_argument("--conf-raw", type=float, default=0.05); ap.add_argument("--conf-draft", type=float, default=0.25)
    ap.add_argument("--rider-policy", choices=["keep", "drop"], default="keep")
    ap.add_argument("--conf-cls", default="", help='per-class draft conf override, e.g. "4=0.15,0=0.2" (M50 class ids)')
    ap.add_argument("--dedupe-iou", type=float, default=0.6, help="car/bus/truck overlap suppression IoU; 0 = off")
    ap.add_argument("--hood-y", type=float, default=1.0, help="drop boxes with centre below this fraction of image height (hood reflections); 1.0 = off")
    pre = argparse.ArgumentParser(add_help=False); pre.add_argument("--config")
    known, _ = pre.parse_known_args()
    if known.config:
        import yaml
        cfg = yaml.safe_load(Path(known.config).read_text(encoding="utf-8")) or {}
        if "coco2m50" in cfg:
            COCO2M50.clear(); COCO2M50.update({int(k): int(v) for k, v in cfg.pop("coco2m50").items()})
        ap.set_defaults(**{k.replace("-", "_"): v for k, v in cfg.items()})
    a = ap.parse_args()
    for need in ("manifest", "images_dir", "out", "models"):
        if getattr(a, need) is None:
            ap.error(f"--{need.replace('_', '-')} is required (on the command line or in --config)")

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = read_manifest(a.manifest, a.round, a.split, a.limit)
    index = {p.name: p for p in Path(a.images_dir).rglob("*.jpg")}  # tolerate sub-folders
    files = [index.get(r["file_name"], Path(a.images_dir) / r["file_name"]) for r in rows]
    missing = [p.name for p in files if not p.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} images missing, e.g. {missing[:3]}")
    print(f"{len(files)} images")

    t0 = time.time(); all_preds = {}
    for w in a.models:
        tag = Path(w).stem.replace("-", "").replace(".", "")
        all_preds[w] = run_model(w, files, out / f"predictions_r{a.round}_{tag}.json", a.imgsz, a.conf_raw, a.device)

    primary = all_preds[a.models[PRIMARY_DEFAULT]]
    counts, empty = write_draft({p.name: primary[p.name] for p in files}, out, a.conf_draft, a.rider_policy,\
                                parse_conf_cls(a.conf_cls), a.dedupe_iou, a.hood_y)
    zip_dir(out, out / f"r{a.round}_prelabel_yolo.zip")
    # combined predictions.json (repo contract): {"models": {tag: {file_name: {w,h,boxes,aux}}}}
    save_json(out / "predictions.json", dict(round=a.round, models={
        Path(w).stem: {p.name: all_preds[w][p.name] for p in files} for w in a.models}))
    meta = dict(round=a.round, n_images=len(files), models=a.models, primary=a.models[0], imgsz=a.imgsz,
                conf_raw=a.conf_raw, conf_draft=a.conf_draft, rider_policy=a.rider_policy, coco2m50=COCO2M50,
                conf_cls=parse_conf_cls(a.conf_cls), dedupe_iou=a.dedupe_iou, hood_y=a.hood_y,
                draft_boxes_per_class=counts, draft_empty_images=empty, total_sec=round(time.time() - t0, 1))
    save_json(out / f"prelabel_meta_r{a.round}.json", meta)
    write_report(out / "prelabel_report.md", meta, len(a.models))
    print("done", counts, "empty:", empty)

if __name__ == "__main__":
    main()