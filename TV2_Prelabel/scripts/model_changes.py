#!/usr/bin/env python3
"""Where did the new model change its mind? Old model's draft vs the new draft labels.

Both sides go through the same draft filters (prelabel.make_draft_boxes: conf_draft, conf_cls,
dedupe, rider policy), so only real changes of the model are reported, not threshold effects.

Per image (greedy class-agnostic IoU matching, default 0.5):
  class_changed     (medium) same object, other class than the old model
  new_model_dropped (medium) the old model saw it with conf >= --dropped-conf, the new draft has nothing
  new_model_added   (low)    the new draft has a box the old model did not see

Writes <out>/model_changes.csv (one row per image; changed=0 means old and new agree, so the
reviewer can go faster there) and appends the findings to qc_candidates.csv (TV3 turns every
row into a CVAT issue), at most --max-per-image per image, most severe first.

  python model_changes.py --old predictions_old.json --merged predictions_merged.json \
      --labels-dir labels --qc qc_candidates.csv --out model_changes.csv --conf-draft 0.2 --conf-cls "4=0.15"
"""
import argparse, csv, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prelabel as P
from auto_qc import SEV, parse_labels

QC_FIELDS = ["image_id", "issue", "severity", "class", "x1", "y1", "x2", "y2", "detail"]
CHANGE_FIELDS = ["image_id", "old_boxes", "new_boxes", "class_changed", "new_model_dropped",
                 "new_model_added", "changed"]


def compare(old, new, iou=0.5, dropped_conf=0.5):
    """old: draft boxes with conf; new: label boxes. -> [(issue, severity, box, detail)]"""
    pairs = sorted(((P._iou(a, b), i, j) for i, a in enumerate(old) for j, b in enumerate(new)), reverse=True)
    used_old, used_new, found = set(), set(), []
    for v, i, j in pairs:
        if v < iou:
            break
        if i in used_old or j in used_new:
            continue
        used_old.add(i); used_new.add(j)
        if old[i]["cls"] != new[j]["cls"]:
            found.append(("class_changed", "medium", new[j],
                          f"old model: {P.M50_NAMES[old[i]['cls']]} (conf {old[i]['conf']:.2f}), new draft: "
                          f"{P.M50_NAMES[new[j]['cls']]}"))
    for i, a in enumerate(old):
        if i not in used_old and a["conf"] >= dropped_conf:
            found.append(("new_model_dropped", "medium", a,
                          f"old model saw {P.M50_NAMES[a['cls']]} (conf {a['conf']:.2f}); not in the new draft"))
    for j, b in enumerate(new):
        if j not in used_new:
            found.append(("new_model_added", "low", b, f"{P.M50_NAMES[b['cls']]}: the old model did not see it"))
    return found


def run(old_images, merged_images, labels_dir, draft, iou=0.5, dropped_conf=0.5, max_per_image=8):
    changes, qc_rows = [], []
    for fn in sorted(merged_images):
        w, h = merged_images[fn]["w"], merged_images[fn]["h"]
        if fn not in old_images:
            raise SystemExit(f"{fn}: no old-model prediction")
        old = P.make_draft_boxes(old_images[fn], **draft)
        new, issues = parse_labels(Path(labels_dir) / f"{Path(fn).stem}.txt", w, h)
        if issues:
            raise SystemExit(f"{fn}: draft label is invalid: {issues[:1]}")
        found = compare(old, new, iou, dropped_conf)
        count = lambda name: sum(1 for f in found if f[0] == name)
        changes.append({"image_id": fn, "old_boxes": len(old), "new_boxes": len(new),
                        "class_changed": count("class_changed"), "new_model_dropped": count("new_model_dropped"),
                        "new_model_added": count("new_model_added"), "changed": int(bool(found))})
        found.sort(key=lambda f: SEV[f[1]])
        for issue, sev, b, detail in found[:max_per_image]:
            qc_rows.append({"image_id": fn, "issue": issue, "severity": sev, "class": P.M50_NAMES[b["cls"]],
                            **{k: round(b[k], 1) for k in ("x1", "y1", "x2", "y2")}, "detail": detail})
    return changes, qc_rows


def append_qc(qc_path, new_rows):
    with open(qc_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows += new_rows
    rows.sort(key=lambda r: (SEV[r["severity"]], r["image_id"], r["issue"]))
    tmp = Path(str(qc_path) + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=QC_FIELDS, extrasaction="ignore")
        wr.writeheader(); wr.writerows(rows)
    tmp.replace(qc_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", required=True); ap.add_argument("--merged", required=True)
    ap.add_argument("--labels-dir", required=True); ap.add_argument("--qc", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf-draft", type=float, default=0.2); ap.add_argument("--conf-cls", default="")
    ap.add_argument("--rider-policy", choices=["keep", "drop"], default="keep")
    ap.add_argument("--dedupe-iou", type=float, default=0.6); ap.add_argument("--hood-y", type=float, default=1.0)
    ap.add_argument("--iou", type=float, default=0.5); ap.add_argument("--dropped-conf", type=float, default=0.5)
    ap.add_argument("--max-per-image", type=int, default=8)
    a = ap.parse_args()

    old = json.loads(Path(a.old).read_text(encoding="utf-8"))["images"]
    merged = json.loads(Path(a.merged).read_text(encoding="utf-8"))["images"]
    draft = dict(conf_draft=a.conf_draft, rider_policy=a.rider_policy, conf_cls=P.parse_conf_cls(a.conf_cls),
                 dedupe_iou=a.dedupe_iou, hood_y=a.hood_y)
    changes, qc_rows = run(old, merged, a.labels_dir, draft, a.iou, a.dropped_conf, a.max_per_image)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=CHANGE_FIELDS); wr.writeheader(); wr.writerows(changes)
    append_qc(a.qc, qc_rows)
    changed = sum(c["changed"] for c in changes)
    print(f"{len(changes)} images: {changed} changed vs the old model, {len(changes) - changed} unchanged; "
          f"{len(qc_rows)} findings added to {a.qc}")


if __name__ == "__main__":
    main()
