# Pre-label report — Round 0 (TV2)

## 1. Phạm vi
- Batch: 500 ảnh từ `train_seed`, chọn ngẫu nhiên seed 42, một ảnh/`group_id`, phân tầng theo timeofday rồi weather (`batch_r0.csv`, `batch_r0.summary.json`).
- 6 lớp cố định: car 0, bus 1, truck 2, traffic sign 3, traffic light 4, pedestrian 5.

## 2. Cấu hình cuối
| Tham số | Giá trị |
|---|---|
| Model | YOLO26n (`yolo26n.pt`) + RT-DETR-L (`rtdetr-l.pt`), COCO pretrained |
| imgsz | 1280 |
| conf_raw (lưu thô) | 0.05 |
| conf_draft | 0.2, riêng traffic light 0.15 |
| Hợp nhất | cluster theo từng lớp, IoU ≥ 0.55; conf = trung bình (model vắng mặt tính 0) |
| Khử trùng cross-class car/bus/truck | IoU 0.6 |
| Rider policy | `drop`: bỏ pedestrian có ≥ 40% diện tích nằm trong box bicycle/motorcycle |
| hood_y | tắt (thử nghiệm, tác dụng không đáng kể) |
| Map COCO→M50 | 2→0, 5→1, 7→2, 11 (stop sign)→3, 9→4, 0→5 |

## 3. Kết quả nháp (500 ảnh)
- Box hợp nhất sau lọc: car 3637, bus 58, truck 187, traffic sign 20, traffic light 1687, pedestrian 490.
- 84 184 box thô (conf ≥ 0.05); 5 144 box (conf ≥ 0.2) được cả hai model cùng thấy.
- Ảnh nháp rỗng: 4.
- Thời gian chạy 500 ảnh, CPU, hai model @1280: ~1066 s (YOLO ≈ 0.15 s/ảnh, RT-DETR ≈ 2 s/ảnh).

## 4. Hiệu chỉnh trên val (1000 ảnh, GT BDD100K, IoU 0.5, rider drop, conf 0.2; traffic light 0.15)

Mỗi ô: precision / recall.

| Cấu hình | car | bus | truck | traffic sign | traffic light | pedestrian |
|---|---|---|---|---|---|---|
| YOLO26n 640 | 0.81 / 0.40 | 0.43 / 0.31 | 0.39 / 0.24 | 0.85 / 0.00 | 0.42 / 0.13 | 0.75 / 0.29 |
| YOLO26n 1280 | 0.78 / 0.48 | 0.34 / 0.43 | 0.34 / 0.32 | 0.95 / 0.01 | 0.47 / 0.27 | 0.75 / 0.43 |
| RT-DETR-L 1280 | 0.62 / 0.66 | 0.57 / 0.54 | 0.40 / 0.52 | 0.75 / 0.02 | 0.18 / 0.59 | 0.51 / 0.64 |
| Merged 1280 | 0.80 / 0.60 | 0.54 / 0.51 | 0.48 / 0.43 | 0.81 / 0.01 | 0.40 / 0.48 | 0.76 / 0.54 |

Kết luận đã quan sát:
- imgsz 1280 > 640; RT-DETR-L mạnh hơn YOLO26n; merged ≈ tốt nhất.
- Rider policy ảnh hưởng nhỏ.
- GT BDD100K ≈ 18 box/ảnh (car ≈ 10, light ≈ 2.7, sign ≈ 3.4, ped ≈ 1.4), gồm vật rất xa/nhỏ nên recall bị giới hạn.

## 5. Hạn chế đã biết
- **Traffic sign**: COCO không có lớp này (chỉ stop sign), recall val ≈ 0.00–0.02 (conf 0.2). Nháp gần như không có sign → annotator phải vẽ tay gần toàn bộ (~3.4 box/ảnh). Đề xuất: chấp nhận ở round 0 và đo thời gian; cân nhắc YOLOE text-prompt hoặc bootstrap bằng ~100 ảnh gán tay rồi fine-tune.
- Van/xe tải nhỏ dễ nhầm car/truck/bus; phản chiếu và đèn neon sinh FP traffic light.
- Batch có nhiều ảnh weather `undefined` (65) và `snowy` (73) do chọn mẫu power 0.5.

## 6. Auto-QC (`qc_candidates.csv`)
- 597 dòng nghi vấn trên 284/500 ảnh; `weak_evidence` (mức low) chiếm 320 dòng; `class_conflict` 140.
- Gợi ý cho TV3: ưu tiên lọc `severity` medium/high trước.

## 7. Ước lượng tiết kiệm công (ƯỚC LƯỢNG theo mô hình, chưa đo thực tế)

Giả định: vẽ + gán lớp 1 box = 8 s, xóa 1 box sai = 2 s; số TP/FP/FN lấy từ val (1000 ảnh). Gán tay từ đầu = (TP+FN) × vẽ; sửa nháp = FN × vẽ + FP × xóa.

| Cấu hình | Box GT | Cần vẽ thêm (FN) | Cần xóa (FP) | Tay (s/ảnh) | Sửa nháp (s/ảnh) | Tiết kiệm |
|---|---|---|---|---|---|---|
| YOLO26n 640 | 18145 | 13218 | 1797 | 145 | 109 | 25% |
| YOLO26n 1280 | 18145 | 11765 | 2762 | 145 | 100 | 31% |
| RT-DETR-L 1280 | 18145 | 8693 | 12453 | 145 | 94 | 35% |
| Merged 1280 | 18145 | 9768 | 3996 | 145 | 86 | 41% |

Con số này nhạy với giả định thời gian; cần baseline gán tay 25 ảnh để thay thế. Traffic sign gần như toàn bộ là FN nên kéo mức tiết kiệm xuống.

## 8. Đã chốt và câu hỏi mở

Đã chốt:
1. Dùng **6 class**: car, bus, truck, traffic sign, traffic light, pedestrian.
2. Guideline đặt tên **`labeling_guideline_v1.0.md`** (theo plan).

Còn mở (TV1/TV3):
1. Nháp hợp nhất hai model có được chấp nhận làm pre-label chính thức không?
2. Import `prelabeled_dataset.zip` + `cvat_labels.json` vào CVAT cần chạy thử (5–10 ảnh).
3. `TV2_Prelabel/` có nằm cùng PR không (guard `preflight_dvc.py`)?

> Vị trí file: `qc_candidates.csv` và `calibration/` nằm trong `artifacts/prelabel/round_0/` (DVC) vì `*.csv` bị .gitignore chặn.
