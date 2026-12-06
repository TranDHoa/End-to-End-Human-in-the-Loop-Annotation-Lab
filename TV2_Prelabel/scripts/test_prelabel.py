import json, tempfile, zipfile
from pathlib import Path
import prelabel as P

def test_roundtrip():
    x = P.xyxy_to_yolo(100, 50, 300, 250, 1280, 720)
    back = P.yolo_to_xyxy(*x, 1280, 720)
    assert all(abs(a - b) < 1e-6 for a, b in zip(back, (100, 50, 300, 250)))

def test_split_and_clip():
    dets = [(2, .9, -5, 10, 100, 80), (0, .8, 10, 10, 50, 90), (3, .7, 0, 0, 200, 100), (11, .6, 5, 5, 30, 30), (4, .5, 5, 5, 5.2, 5.2)]
    boxes, aux = P.split_detections(dets, 1280, 720)
    assert [b["cls"] for b in boxes] == [0, 5, 3]      # car, pedestrian, stop sign; tiny box dropped
    assert boxes[0]["x1"] == 0.0 and len(aux) == 1

def test_rider():
    boxes = [dict(cls=5, conf=.9, x1=100, y1=100, x2=140, y2=200), dict(cls=5, conf=.9, x1=600, y1=100, x2=640, y2=200)]
    aux = [dict(coco_cls=3, conf=.8, x1=90, y1=120, x2=180, y2=260)]
    assert len(P.apply_rider_policy(boxes, aux, "keep")) == 2
    assert len(P.apply_rider_policy(boxes, aux, "drop")) == 1

def test_draft_and_zip():
    preds = {"a.jpg": dict(w=1280, h=720, boxes=[dict(cls=0, conf=.9, x1=0, y1=0, x2=128, y2=72), dict(cls=5, conf=.1, x1=0, y1=0, x2=10, y2=10)], aux=[]),
             "b.jpg": dict(w=1280, h=720, boxes=[], aux=[])}
    with tempfile.TemporaryDirectory() as d:
        d = Path(d); c, e = P.write_draft(preds, d, .25, "keep"); P.zip_dir(d, d.parent / "t.zip")
        assert c["car"] == 1 and c["pedestrian"] == 0 and e == 1
        assert (d / "labels/a.txt").read_text().split()[0] == "0"
        assert (d / "labels/b.txt").read_text() == ""
        assert "labels/a.txt" in zipfile.ZipFile(d.parent / "t.zip").namelist()
for t in (test_roundtrip, test_split_and_clip, test_rider, test_draft_and_zip): t()
print("ok")
