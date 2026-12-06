#!/usr/bin/env python3
r"""Fill sections 4 and 7 of prelabel_report.md from reports/calibration/*/val_calibration.csv.
Usage: python TV2_Prelabel\scripts\fill_report.py --reports TV2_Prelabel\reports
Section 7 is a MODEL-BASED ESTIMATE (assumed seconds per action), not a measured timing."""
import argparse, csv, re
from pathlib import Path

CFGS = [("YOLO26n 640", "val_cal_640"), ("YOLO26n 1280", "val_cal_1280"),
        ("RT-DETR-L 1280", "val_cal_rtdetr_1280"), ("Merged 1280", "val_cal_merged")]
CLS = ["car", "bus", "truck", "traffic sign", "traffic light", "pedestrian"]
T_DRAW, T_DEL = 8.0, 2.0   # assumed seconds: draw+classify one box / delete one wrong box


def load(d):
    with open(d / "val_calibration.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pick(rows, cls):
    thr = 0.15 if cls == "traffic light" else 0.20
    for r in rows:
        if r["rider_policy"] == "drop" and abs(float(r["conf"]) - thr) < 1e-6 and r["cls"] == cls:
            return r
    raise KeyError(cls)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--reports", required=True)
    a = ap.parse_args(); rep = Path(a.reports); cal = rep / "calibration"
    s4 = ["## 4. Hiệu chỉnh trên val (1000 ảnh, GT BDD100K, IoU 0.5, rider drop, conf 0.2; traffic light 0.15)\n",
          "Mỗi ô: precision / recall.\n",
          "| Cấu hình | " + " | ".join(CLS) + " |", "|---|" + "---|" * len(CLS)]
    tot = {}
    for name, sub in CFGS:
        rows = load(cal / sub); cells = []; tp = fp = fn = 0
        for c in CLS:
            r = pick(rows, c); cells.append(f"{float(r['precision']):.2f} / {float(r['recall']):.2f}")
            tp += int(r["tp"]); fp += int(r["fp"]); fn += int(r["fn"])
        tot[name] = (tp, fp, fn)
        s4.append(f"| {name} | " + " | ".join(cells) + " |")
    s4 += ["", "Kết luận đã quan sát:",
           "- imgsz 1280 > 640; RT-DETR-L mạnh hơn YOLO26n; merged ≈ tốt nhất.",
           "- Rider policy ảnh hưởng nhỏ.",
           "- GT BDD100K ≈ 18 box/ảnh (car ≈ 10, light ≈ 2.7, sign ≈ 3.4, ped ≈ 1.4), gồm vật rất xa/nhỏ nên recall bị giới hạn.", ""]
    s7 = ["## 7. Ước lượng tiết kiệm công (ƯỚC LƯỢNG theo mô hình, chưa đo thực tế)\n",
          f"Giả định: vẽ + gán lớp 1 box = {T_DRAW:.0f} s, xóa 1 box sai = {T_DEL:.0f} s; số TP/FP/FN lấy từ val (1000 ảnh). "
          "Gán tay từ đầu = (TP+FN) × vẽ; sửa nháp = FN × vẽ + FP × xóa.\n",
          "| Cấu hình | Box GT | Cần vẽ thêm (FN) | Cần xóa (FP) | Tay (s/ảnh) | Sửa nháp (s/ảnh) | Tiết kiệm |", "|---|---|---|---|---|---|---|"]
    for name, (tp, fp, fn) in tot.items():
        gt = tp + fn; hand = gt * T_DRAW / 1000; fix = (fn * T_DRAW + fp * T_DEL) / 1000
        s7.append(f"| {name} | {gt} | {fn} | {fp} | {hand:.0f} | {fix:.0f} | {100 * (1 - fix / hand):.0f}% |")
    s7 += ["", "Con số này nhạy với giả định thời gian; cần baseline gán tay 25 ảnh để thay thế. "
           "Traffic sign gần như toàn bộ là FN nên kéo mức tiết kiệm xuống.", ""]
    p = rep / "prelabel_report.md"; t = p.read_text(encoding="utf-8")
    t = re.sub(r"## 4\..*?(?=## 5\.)", "\n".join(s4) + "\n", t, flags=re.S)
    t = re.sub(r"## 7\..*?(?=## 8\.)", "\n".join(s7) + "\n", t, flags=re.S)
    p.write_text(t, encoding="utf-8"); print("updated", p)

if __name__ == "__main__":
    main()
