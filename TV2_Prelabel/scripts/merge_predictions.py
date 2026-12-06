#!/usr/bin/env python3
"""Merge the predictions of two (or more) detectors into one set of boxes.

Per image, per class: boxes from different models with IoU >= --iou are fused (confidence-weighted
mean of coordinates). Fused confidence:
  mean : sum(w_m * conf_m) / sum(w_m)   (a model that did not see the object counts as 0)
  max  : max conf over models
Each fused box carries n_models and per-model confidences. Boxes of DIFFERENT classes that overlap
(IoU >= --conflict-iou) are flagged conflict=true (typical: van car vs truck) -> input for auto_qc.py.

Input  : predictions.json written by prelabel.py ({"models": {tag: {file: {...}}}}) or per-model
         files from calibrate_val.py ({"images": {...}}); give them with --inputs (2+ files).
Output : <out>/predictions_merged.json   ({"merge": params, "images": {file: {w,h,boxes,aux}}})
         optional --write-labels: <out>/labels/*.txt draft + data.yaml, using the same filters as prelabel.py

  python merge_predictions.py --inputs artifacts/prelabel/round_0/predictions.json \
      --out artifacts/prelabel/round_0 --write-labels --conf-draft 0.2 --conf-cls "4=0.15" --rider-policy drop
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prelabel as P


def load_models(paths):
    """-> list of (name, {file: {w,h,boxes,aux}})"""
    out = []
    for p in paths:
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        if "models" in d:
            out += list(d["models"].items())
        else:
            out.append((Path(p).stem, d["images"]))
    return out


def _fuse(members, weights):
    ws = {m: weights[m] * b["conf"] for m, b in members.items()}
    sw = sum(ws.values()) or 1.0
    return {k: round(sum(ws[m] * b[k] for m, b in members.items()) / sw, 1) for k in ("x1", "y1", "x2", "y2")}


def merge_image(per_model_boxes, weights, iou_thr=0.55, mode="mean", conflict_iou=0.5):
    items = sorted(((m, b) for m, bl in enumerate(per_model_boxes) for b in bl), key=lambda t: -t[1]["conf"])
    clusters = []
    for m, b in items:
        for c in clusters:
            if c["cls"] == b["cls"] and m not in c["members"] and P._iou(c["box"], b) >= iou_thr:
                c["members"][m] = b
                c["box"] = _fuse(c["members"], weights)
                break
        else:
            clusters.append(dict(cls=b["cls"], members={m: b}, box={k: b[k] for k in ("x1", "y1", "x2", "y2")}))
    total_w = sum(weights)
    out = []
    for c in clusters:
        confs = {m: b["conf"] for m, b in c["members"].items()}
        conf = max(confs.values()) if mode == "max" else sum(weights[m] * v for m, v in confs.items()) / total_w
        out.append(dict(cls=c["cls"], conf=round(conf, 4), n_models=len(confs),
                        confs={str(m): v for m, v in confs.items()}, conflict=False, **c["box"]))
    for i, a in enumerate(out):
        for b in out[i + 1:]:
            if a["cls"] != b["cls"] and P._iou(a, b) >= conflict_iou:
                a["conflict"] = b["conflict"] = True
    return sorted(out, key=lambda b: -b["conf"])


def merge_all(models, weights, iou_thr=0.55, mode="mean", conflict_iou=0.5):
    files = sorted(set.intersection(*[set(d) for _, d in models]))
    images = {}
    for fn in files:
        ps = [d[fn] for _, d in models]
        images[fn] = dict(w=ps[0]["w"], h=ps[0]["h"],
                          boxes=merge_image([p["boxes"] for p in ps], weights, iou_thr, mode, conflict_iou),
                          aux=[a for p in ps for a in p["aux"]])
    return images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--weights", nargs="+", type=float, default=None, help="one weight per model (default all 1)")
    ap.add_argument("--iou", type=float, default=0.55); ap.add_argument("--conflict-iou", type=float, default=0.5)
    ap.add_argument("--conf-mode", choices=["mean", "max"], default="mean")
    ap.add_argument("--write-labels", action="store_true"); ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--conf-draft", type=float, default=0.2); ap.add_argument("--conf-cls", default="")
    ap.add_argument("--rider-policy", choices=["keep", "drop"], default="keep")
    ap.add_argument("--dedupe-iou", type=float, default=0.6); ap.add_argument("--hood-y", type=float, default=1.0)
    a = ap.parse_args()

    models = load_models(a.inputs)
    if len(models) < 2:
        raise SystemExit("need at least 2 models to merge")
    weights = a.weights or [1.0] * len(models)
    if len(weights) != len(models):
        raise SystemExit(f"{len(models)} models but {len(weights)} weights")
    images = merge_all(models, weights, a.iou, a.conf_mode, a.conflict_iou)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    meta = dict(models=[n for n, _ in models], weights=weights, iou=a.iou, conf_mode=a.conf_mode, conflict_iou=a.conflict_iou)
    P.save_json(out / "predictions_merged.json", dict(merge=meta, images=images))

    nb = sum(len(v["boxes"]) for v in images.values())
    both = sum(b["n_models"] > 1 for v in images.values() for b in v["boxes"] if b["conf"] >= 0.2)
    print(f"{len(images)} images, {nb} fused boxes; boxes (fused conf>=0.2) seen by >1 model: {both}")
    if a.write_labels:
        counts, empty = P.write_draft(images, out, a.conf_draft, a.rider_policy, P.parse_conf_cls(a.conf_cls),
                                      a.dedupe_iou, a.hood_y)
        P.save_json(out / f"merge_meta_r{a.round}.json", dict(
            round=a.round, n_images=len(images), merge=meta, conf_draft=a.conf_draft, conf_cls=P.parse_conf_cls(a.conf_cls),
            rider_policy=a.rider_policy, dedupe_iou=a.dedupe_iou, hood_y=a.hood_y,
            draft_boxes_per_class=counts, draft_empty_images=empty))
        print("labels written:", counts, "empty images:", empty)


if __name__ == "__main__":
    main()