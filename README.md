# End-to-End Human-in-the-Loop Annotation Lab — BDD100K

> **Data-Centric AI · Object Detection · Human-in-the-Loop · Active Learning**
>
> Dự án xây dựng pipeline gán nhãn, kiểm soát chất lượng và cải thiện mô hình nhận diện đối tượng giao thông qua nhiều vòng lặp trên BDD100K.

## 1. Giới thiệu dự án

Thay vì gán nhãn toàn bộ dữ liệu ngay từ đầu, dự án kết hợp mô hình AI để tạo nhãn nháp (pre-label), con người để kiểm tra và sửa nhãn (Human-in-the-Loop), sau đó huấn luyện mô hình và lựa chọn các ảnh khó (Active Learning) cho vòng tiếp theo.

Mục tiêu:

- Giảm khối lượng và thời gian gán nhãn thủ công bằng pre-label và Auto QC.
- Xây dựng dataset Object Detection 6 class có chất lượng và cấu trúc thống nhất.
- Đánh giá sự thay đổi của mô hình trước và sau mỗi vòng Active Learning.
- Xây dựng pipeline có thể tái lập và chạy trên máy local, không cần server riêng.

**Phương thức làm việc:** GitHub quản lý mã nguồn; Google Drive lưu dataset, checkpoint và các gói kết quả. Thành viên chủ động tải dữ liệu cần thiết về máy, thực hiện phần việc của mình rồi bàn giao kết quả. Không bắt buộc cài đặt hoặc cấu hình DVC remote để nhận và chia sẻ dữ liệu. Các công cụ DVC cũ được giữ lại để tương thích với phiên bản trước.

## 2. Repository và dữ liệu

| Tài nguyên | Đường dẫn | Mục đích |
|---|---|---|
| GitHub | [Source code](https://github.com/TranDHoa/End-to-End-Human-in-the-Loop-Annotation-Lab) | Script, config, guideline, báo cáo |
| Google Drive nhóm | [Thư mục chung](https://drive.google.com/drive/folders/1XFNF0XeK9Etuhw58vTPwlxjfh2veIuWb?usp=sharing) | Dữ liệu và kết quả bàn giao |
| BDD100K 2K | [Tải dataset 2.000 ảnh](https://drive.google.com/drive/folders/1B0Xt-qGYysiWKbCEvhTPKXm5h7j-8XMa?usp=drive_link) | Chạy thử, debug pipeline nhanh |
| BDD100K 10K | [Tải dataset 10.000 ảnh](https://drive.google.com/drive/folders/1AXNWoe1MGp2wrHoquZ39JOfBSXvdujtA?usp=sharing) | Thực nghiệm quy mô lớn hơn |
| BDD100K chính thức | [Nguồn dữ liệu](https://bdd-data.berkeley.edu/) | Nguồn gốc và điều khoản sử dụng |

TV1 đã upload dữ liệu lên Drive. Thành viên có quyền truy cập có thể tải trực tiếp bộ phù hợp; không cần đợi TV1 chia lại dữ liệu, không cần tải lại BDD100K gốc, không cần Google Drive for Desktop hoặc `dvc pull`. Nếu Drive báo thiếu quyền hoặc thiếu file, liên hệ TV1. Chỉ sử dụng và chia sẻ dữ liệu theo điều khoản của BDD100K.

### 2.1. Phân chia dataset

Bộ gốc gồm 79.860 ảnh hợp lệ sau khi làm sạch 80.000 ảnh train/val BDD100K. Hai bộ nhỏ được lấy từ dữ liệu đã làm sạch để giảm chi phí thực nghiệm.

| Split | Full | 2K | 10K | Mục đích |
|---|---:|---:|---:|---|
| `train_seed` | 2.000 | 500 | 2.000 | Ảnh đầu vào cho pre-label Round 0 |
| `val` | 1.000 | 300 | 300 | Đánh giá và chọn model trong quá trình phát triển |
| `test` | 2.000 | 500 | 500 | Đánh giá cuối cùng, do TV1 kiểm soát |
| `pool` | 74.860 | 700 | 7.200 | Ảnh chưa gán nhãn dùng cho Active Learning |
| **Tổng** | **79.860** | **2.000** | **10.000** | |

Bảng 2K/10K thể hiện quota đã thống nhất; kiểm tra số ảnh và manifest thực tế của bản tải xuống. Tổng số ảnh bao gồm test; gói chia sẻ chỉ gồm các split được phép sử dụng có thể ít ảnh hơn tổng này.

- Kích thước ảnh gốc: 1280 × 720; seed chia dữ liệu: 42.
- Phiên bản gốc: `data-v1.0.0`, commit `a455c6d55874c123ed9d9bb7532eef81a90ceb49`.
- Audit bản gốc: PASS, 0% leakage phát hiện theo tiêu chí đã kiểm tra; chưa xác minh được leakage cấp video do thiếu sequence ID. Kết quả audit của 2K/10K xem báo cáo riêng, không tự suy ra từ bản Full.
- `train_seed` và `pool` không dùng GT gốc khi pre-label, QC hoặc mining. `val` có nhãn chuẩn. `test` và `gt_labels` chỉ dành cho TV1 đánh giá độc lập. Nếu các thư mục này có trên Drive, TV1 cần giới hạn quyền truy cập hoặc tách sang thư mục riêng trước khi thực nghiệm blind-label.
- 2K và 10K là hai bộ thực nghiệm riêng, có thể trùng ảnh do lấy từ cùng nguồn. Không trộn hai bộ trong một run. Khi so sánh trực tiếp, kiểm tra ID của val/test giống nhau và giữ cùng cấu hình train.

### 2.2. Taxonomy — 6 class

| Class ID | Class name | Ý nghĩa |
|---:|---|---|
| 0 | `car` | Ô tô con |
| 1 | `bus` | Xe buýt |
| 2 | `truck` | Xe tải |
| 3 | `traffic sign` | Biển báo giao thông |
| 4 | `traffic light` | Đèn tín hiệu giao thông |
| 5 | `pedestrian` | Người đi bộ |

Nguồn chuẩn: `config/classes.json`. BDD100K `person` được ánh xạ thành `pedestrian`; không gộp rider, motorcycle hoặc bicycle vào 6 class trên. Tất cả module phải dùng đúng thứ tự ID.

Định dạng YOLO Detection:

```text
class_id x_center y_center width height
```

Tọa độ chuẩn hóa trong [0,1]; tên file TXT phải trùng stem của ảnh JPG. Ảnh âm tính đã QC có file TXT rỗng. Không ghi confidence vào nhãn dùng để train.

## 3. Pipeline tổng thể

```mermaid
flowchart TD
    A[TV1: Chuẩn bị BDD100K và chia dữ liệu] --> B[TV2: Hai model pre-label và Auto QC]
    B --> C[TV3: CVAT review và QC]
    C --> D[TV1: Phát hành batch đã QC]
    D --> E[TV4: Train và đánh giá trên val]
    E --> F[TV5: Hard Case Mining từ pool]
    F -->|Batch ảnh khó vòng tiếp theo| B
    E -->|Sau khi chốt vòng cuối| G[TV1: Đánh giá trên test]
```

## 4. Phân công 5 thành viên

| Thành viên | Vai trò | Công việc | Đầu ra bàn giao |
|---|---|---|---|
| TV1 | Data Engineer | Chuẩn bị dataset, audit leakage, quản lý manifest, phát hành từng round | Dataset, metadata, data report |
| TV2 | Pre-label Engineer | Chạy hai model đã thống nhất, mapping class, merge prediction, viết guideline, Auto QC | YOLO pre-label, prediction JSON, `qc_candidates.csv`, gói CVAT |
| TV3 | Annotation & QC | Import CVAT, review, sửa nhãn, QC chéo, export | YOLO labels đã QC, CVAT export, QC report |
| TV4 | Model Training | Train baseline và retrain trên dữ liệu đã QC, đánh giá validation | `best.pt`, `metrics.json`, cấu hình, training report |
| TV5 | Active Learning | Inference trên pool, xếp hạng và lựa chọn hard cases | `selected_images.csv`, `scores.csv`, mining report |

## 5. Cài đặt và tải dữ liệu về máy

### 5.1. Clone code

Yêu cầu: Git, Python (khuyến nghị 3.12), PowerShell trên Windows. TV3 cần CVAT local; TV2/TV4/TV5 nên có GPU NVIDIA tương thích CUDA nếu muốn chạy nhanh.

```powershell
git clone https://github.com/TranDHoa/End-to-End-Human-in-the-Loop-Annotation-Lab.git
cd End-to-End-Human-in-the-Loop-Annotation-Lab
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Nếu đã clone, chỉ cần cập nhật code từ `main` sau khi lưu thay đổi đang làm:

```powershell
git switch main
git pull --ff-only origin main
```

Kiểm tra GPU (đối với máy có NVIDIA và đã cài PyTorch):

```powershell
nvidia-smi
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

### 5.2. Tải dataset trực tiếp

1. Mở link Drive 2K hoặc 10K ở mục 2, tải các thư mục hoặc ZIP cần thiết bằng trình duyệt.
2. Giải nén dữ liệu trên ổ cứng local (không train trực tiếp trong ổ Drive đồng bộ).
3. Giữ nguyên tên ảnh, tên thư mục và metadata. Không tạo nhãn GT cho seed/pool từ nguồn gốc.
4. Chọn một profile cho mỗi phiên làm việc và thông báo nhóm trước khi bàn giao.

Có thể lưu cả hai bộ trong cùng repository:

```text
End-to-End-Human-in-the-Loop-Annotation-Lab/
├── config/
├── scripts/                   # TV1
├── TV2_Prelabel/
├── TV3_CVAT_QC/
├── TV4_Training/
├── TV5_ActiveLearning/
├── dataset/                   # Dữ liệu đang dùng hoặc bản Full của TV1
├── dataset_2k/
├── dataset_10k/
├── artifacts/                 # Kết quả pipeline đang chạy
├── .work/                     # File tạm
└── README.md
```

Cấu trúc của một dataset:

```text
dataset_2k/                     # Hoặc dataset_10k/
├── train_seed/images/
├── val/images/
├── val/labels/
├── pool/images/
├── metadata/
│   ├── data_manifest.csv
│   ├── split.json
│   └── class_distribution.csv
└── round_0/                    # Có sau khi TV1 phát hành nhãn QC
    ├── images/
    └── labels/
```

TV1 lưu `test/` và `gt_labels/` riêng. Các round tiếp theo có cùng cấu trúc với `round_0/`.

Kiểm tra dữ liệu tải về (ví dụ bộ 2K):

```powershell
$DataRoot = "dataset_2k"
Import-Csv "$DataRoot/metadata/data_manifest.csv" |
    Group-Object base_split | Select-Object Name, Count
foreach ($split in @("train_seed", "val", "pool")) {
    $count = @(Get-ChildItem "$DataRoot/$split/images" -File -Filter *.jpg).Count
    Write-Host "${split}: $count"
}
```

Nếu gói có SHA256 do người phát hành cung cấp, đối chiếu bằng `Get-FileHash -Algorithm SHA256` trước khi giải nén. Kiểm tra dữ liệu có đúng profile, phiên bản và round.

### 5.3. Tương thích với code hiện tại

> **Lưu ý:** Tải dữ liệu từ Drive không cần DVC. Tuy nhiên, một số script tự động phiên bản cũ vẫn có đường dẫn mặc định `dataset/`, `artifacts/` hoặc kiểm tra DVC. README này không thay đổi mã nguồn của các script.

- Nếu script hỗ trợ `--dataset-root` hoặc cấu hình đường dẫn, trỏ tới đúng profile. Dùng `--help` để kiểm tra trước.
- Với script chỉ đọc `dataset/`, thành viên có thể giải nén profile đang chạy vào `dataset/` trong workspace chưa có dữ liệu. Không ghi đè `dataset/` Full của TV1. Sao lưu kết quả cũ khi đổi profile.
- Các lệnh ở mục 6 dùng đường dẫn mặc định `dataset/` và `artifacts/` trừ khi có ghi khác. Không dùng `--pull` hoặc `--dvc-push` trong luồng Drive thủ công.
- TV3 watcher cũ vẫn dựa vào DVC pointer; dùng CVAT thủ công nếu chưa sửa watcher. TV4 `run_round` vẫn kiểm tra DVC khi chạy chính thức; có thể train thử bằng `--allow-unreleased-data`, hoặc train trực tiếp bằng Ultralytics sau khi xác minh bản phát hành (xem mục 6.4).
- Không chạy đồng thời hai profile vào cùng `artifacts/round_N`. Tách kết quả theo profile khi cấu hình hỗ trợ hoặc lưu trữ kết quả trước khi đổi bộ.

## 6. Hướng dẫn thực hiện từng vai trò

### 6.1. TV1 — Data Engineering

Dữ liệu đầu vào đã được chuẩn bị; thành viên khác chỉ tải về sử dụng. TV1 quản lý các công cụ:

| Script | Công việc |
|---|---|
| `scripts/01_validate_and_clean.py` | Làm sạch và chuẩn hóa dữ liệu |
| `scripts/02_split_dataset.py` | Chia train_seed, val, test, pool |
| `scripts/03_check_leakage_and_stats.py` | Kiểm tra leakage, sinh thống kê |
| `scripts/04_update_al_round.py` | Phát hành batch đã QC, cập nhật manifest |
| `scripts/05_build_local_lite.py` | Script bổ sung để tạo bộ nhỏ từ dữ liệu clean, nếu đã có trên máy hoặc đã commit |

TV1 nhận QC export, kiểm tra ảnh/nhãn, đảm bảo round 0 đủ seed và round N>0 đúng selection của TV5, sau đó phát hành dữ liệu mới. Cách chạy script 04 với root mặc định:

```powershell
# Round 0: sau khi nhận nhãn đã QC và selected.csv của TV3
python scripts/04_update_al_round.py --round 0 --selected artifacts/qc/round_0/selected.csv --labels artifacts/qc/round_0/labels

# Round 1: sau khi nhận selection TV5 và nhãn QC tương ứng
python scripts/04_update_al_round.py --round 1 --selected artifacts/hardcases/round_1/selected_images.csv --labels artifacts/qc/round_1/labels
```

Nếu chạy trực tiếp trên `dataset_2k/` hoặc `dataset_10k/`, TV1 kiểm tra tùy chọn đường dẫn bằng `python scripts/04_update_al_round.py --help` rồi chỉ định đúng root theo CLI hiện có. Không chạy lệnh mặc định trên bộ Full nếu đang muốn phát hành 2K/10K.

Sau khi phát hành thành công, upload `round_N/` cùng bản `metadata/` tương ứng lên Drive. Không sửa hoặc ghi đè bản đã công bố. Round là batch mới (delta); khi train cần hợp tất cả round từ 0 đến N. Pool vật lý có thể vẫn chứa ảnh đã chọn; manifest quyết định trạng thái hiện tại. Chỉ TV1 sửa metadata chính thức.

### 6.2. TV2 — Pre-label, Guideline và Auto QC

Đầu vào: `train_seed/images/` cho round 0; từ round 1 trở đi dùng selection của TV5 và ảnh tương ứng trong pool, cùng metadata mới nhất.

```powershell
# Chạy thử 20 ảnh, không phát hành
python TV2_Prelabel/scripts/run_prelabel_round.py --round 0 --limit 20

# Chạy toàn bộ seed đã thống nhất (GPU NVIDIA)
python TV2_Prelabel/scripts/run_prelabel_round.py --round 0 --device 0

# Round 1: sau khi nhận selected_images.csv và metadata cập nhật
python TV2_Prelabel/scripts/run_prelabel_round.py --round 1 --device 0
```

Thay `--device 0` bằng `--device cpu` nếu không có CUDA. Kiểm tra `TV2_Prelabel/configs/prelabel_config.yaml`, đường dẫn weights và CLI `--help` trước khi chạy.

Pipeline: `prelabel.py` → `merge_predictions.py` → `auto_qc.py` → `make_package.py`. Giữ đúng 6 class, lọc prediction trùng, phát hiện nghi ngờ thiếu/thừa/sai lớp và xuất gói cho TV3. Lưu `artifacts/prelabel/round_N/` và upload gói hoàn chỉnh lên Drive; không upload thư mục `.building` hoặc trial.

### 6.3. TV3 — CVAT, Review và QC

Tải gói pre-label từ Drive. Tạo task CVAT local, dùng taxonomy và cấu hình `TV2_Prelabel/configs/cvat_labels.json`, import ảnh và nhãn YOLO bằng định dạng phù hợp với gói TV2.

- Khuyến nghị chia job 50 ảnh, chất lượng ảnh 95; ưu tiên ảnh có cờ `high` trong `qc_candidates.csv`.
- Review: sửa nhãn nháp, thêm object bị bỏ sót, xóa box thừa, sửa class và bbox.
- QC: người khác kiểm tra; lỗi chưa đạt được trả lại để sửa. Chỉ export khi tất cả job đã được chấp nhận.
- Xuất CVAT for images 1.1 để lưu minh chứng và Ultralytics YOLO Detection 1.0 để train. Đảm bảo mỗi ảnh có đúng một TXT, kể cả ảnh âm tính đã xác nhận.

Bàn giao tại `artifacts/qc/round_N/`: `labels/`, `selected.csv`, `cvat_export.zip`, `qc_report.json` hoặc báo cáo tương đương, và thống kê thay đổi nhãn. `selected.csv` có cột `image_id` chứa tên ảnh gốc.

Script `TV3_CVAT_QC/scripts/auto_import_prelabel.py` và `configs/qc_team.yaml` vẫn có thể dùng với luồng DVC cũ; cần bổ sung chế độ đọc gói local trước khi dùng watcher tự động không DVC. Không dùng `install-task`/`run-once` để chờ gói ZIP trên Drive nếu chưa sửa watcher.

### 6.4. TV4 — Training và đánh giá

Tải batch đã QC, `val/` và metadata do TV1 phát hành. Không train trên seed chưa QC, pool hoặc test. Round 0 train trên `round_0/`; Round 1 train trên hợp round 0 và 1; tiếp tục tương tự.

**Chạy thử script hiện có (không DVC pull):**

```powershell
python -m TV4_Training.scripts.run_round --round 0 --model yolo26n --dataset-root dataset_2k --allow-unreleased-data --epochs 5 --imgsz 416 --batch 4 --device 0
```

`--allow-unreleased-data` là chế độ thử nghiệm, không phải chứng nhận phát hành; kết quả của runner cũ ở chế độ này không dùng làm gói chính thức. Kiểm tra `--help` của phiên bản code đang dùng.

**Train trực tiếp không DVC:** sau khi TV1 xác nhận bản phát hành, có thể dùng CLI Ultralytics và tự lưu provenance/metrics. Ví dụ tạo `data_local.yaml` cho Round 0 bộ 2K (thay đường dẫn bằng đường dẫn tuyệt đối trên máy, dùng dấu `/`):

```yaml
path: C:/Projects/End-to-End-Human-in-the-Loop-Annotation-Lab/dataset_2k
train: round_0/images
val: val/images
names:
  0: car
  1: bus
  2: truck
  3: traffic sign
  4: traffic light
  5: pedestrian
```

```powershell
yolo detect train model=yolo26n.pt data=data_local.yaml epochs=20 imgsz=640 batch=4 device=0 workers=2 seed=42 project=artifacts/manual_training/2k name=round_0
```

Cho round tiếp theo, sửa `train` thành danh sách các thư mục `round_0/images`, `round_1/images`, ... (chỉ batch đã QC, không trùng ảnh); dùng tên run mới. Duy trì cùng pretrained weights, seed, epochs, imgsz và chính sách train khi so sánh các vòng. Nếu thiếu GPU, dùng `device=cpu` hoặc giảm batch/imgsz để thử nghiệm; cấu hình chính thức cần được chốt trước.

Xuất `best.pt`, `metrics.json` (tự tổng hợp nếu dùng CLI trực tiếp), `results.csv`, `train_args.yaml` hoặc `args.yaml`, thông tin phiên bản dataset/round và `training_report.md`. Báo cáo Precision, Recall, mAP50, mAP50–95 và AP theo class trên validation có GT. Không gọi confidence trên pool là độ chính xác. Nếu muốn dùng runner chính thức hoàn toàn không DVC, TV4 cần cập nhật kiểm tra phát hành dựa trên manifest/checksum thay vì bỏ qua kiểm tra.

### 6.5. TV5 — Hard Case Mining

Tải `pool/`, metadata mới nhất, `best.pt` và metrics từ TV4. Dùng checkpoint đúng profile, đúng round để inference và xếp hạng ảnh khó theo thuật toán nhóm: uncertainty, model disagreement nếu có model thứ hai tương thích, small object, rare class, context và diversity.

- Cấu hình trong `TV5_ActiveLearning/configs/`; kiểm tra dataset registry, root, checkpoint, output, device và budget trước khi chạy.
- Chỉ chọn ảnh có `active_split == pool` và `label_status == unlabeled`; giữ đủ nhóm `group_id` còn khả dụng, không lặp ảnh đã gán nhãn.
- Không dùng GT gốc của pool hoặc test để chọn ảnh.
- Budget đề xuất: 100 ảnh/vòng cho 2K và 500 ảnh/vòng cho 10K; ghi số thực tế nếu phải điều chỉnh theo nhóm ảnh.

Bàn giao `selected_images.csv` (cột `image_id`), `scores.csv`, mining report và cấu hình/phiên bản checkpoint sử dụng. TV2 tiếp tục pre-label batch này cho vòng mới.

## 7. Kế hoạch Active Learning

| Giai đoạn | 2K: ảnh train tích lũy | 10K: ảnh train tích lũy |
|---|---:|---:|
| Round 0 | 500 | 2.000 |
| Round 1 | 600 (+100) | 2.500 (+500) |
| Round 2 | 700 (+100) | 3.000 (+500) |

Đây là kế hoạch đề xuất, không phải kết quả đã chạy. Nhóm có thể chốt ngân sách thấp hơn theo phần cứng/thời gian; số lượng phát hành thực tế phải ghi trong manifest. Không trộn val/test vào train hoặc pool. Nên giữ một nhánh random sampling cùng ngân sách để đánh giá lợi ích của hard-case mining nếu thời gian cho phép.

Sau mỗi vòng: TV3 hoàn tất QC → TV1 phát hành batch + metadata → TV4 train/retrain → TV5 chọn hard cases → TV2 chạy vòng mới.

TV1 đánh giá test một lần sau khi chốt vòng cuối. Ví dụ nếu đã lưu checkpoint theo cấu trúc runner mặc định và dùng bộ 2K:

```powershell
python -m TV4_Training.scripts.evaluate_final_test --baseline artifacts/models/round_0/best.pt --final artifacts/models/round_2/best.pt --model yolo26n --test-root dataset_2k/test --output .work/final_test_2k --confirm-final
```

Điều chỉnh đường dẫn checkpoint theo nơi lưu thực tế. Không dùng kết quả test để chọn checkpoint, tuning hoặc mining.

## 8. Bàn giao kết quả qua Google Drive

Không cần tạo DVC remote hay chạy `dvc add`, `dvc push`, `dvc pull` để chia sẻ file. Người tạo kết quả upload trực tiếp thư mục hoặc ZIP lên Drive; người nhận tải xuống và kiểm tra.

Cấu trúc lưu kết quả đề xuất (không yêu cầu thay đổi các thư mục dataset đã upload):

```text
Google Drive nhóm/
└── Results/
    ├── 2K/
    │   ├── prelabel/round_0/
    │   ├── qc/round_0/
    │   ├── releases/round_0/
    │   ├── models/round_0/
    │   └── hardcases/round_1/
    └── 10K/
        ├── prelabel/
        ├── qc/
        ├── releases/
        ├── models/
        └── hardcases/
```

Tên gói ví dụ: `BDD100K_2K_prelabel_r00_v1.zip`, `BDD100K_10K_model_r01_v1.zip`. Mỗi gói ghi profile, base version, round, người tạo, cấu hình, Git commit và số ảnh. Gói sửa lỗi dùng version mới (`v2`), không ghi đè version cũ. Bản phát hành dữ liệu và kết quả quan trọng nên kèm SHA256.

Ví dụ tính checksum trước khi upload:

```powershell
Get-FileHash "BDD100K_2K_prelabel_r00_v1.zip" -Algorithm SHA256
```

TV1 cấp quyền tải dữ liệu cho thành viên và quyền upload ở khu vực kết quả; không cấp quyền sửa/xóa base data không cần thiết. Không đưa test, GT pool/seed, token CVAT hoặc credential vào gói chia sẻ chung.

## 9. Quy tắc GitHub

GitHub chỉ lưu mã nguồn, config, guideline, báo cáo và file thông tin phiên bản nhỏ. Ảnh, nhãn GT riêng, ZIP, checkpoint, cache và dataset đã QC lưu trên Drive/local.

Ví dụ cập nhật code của TV2:

```powershell
git switch main
git pull --ff-only origin main
git switch -c tv2-prelabel-update
# Chỉnh sửa code, kiểm tra rồi stage đúng file cần commit
git add TV2_Prelabel/scripts/ TV2_Prelabel/configs/
git diff --cached --stat
git commit -m "prelabel: update local workflow"
git push -u origin tv2-prelabel-update
```

Tạo Pull Request vào `main`. Không force-push main. Không dùng `git add .` khi chưa kiểm tra ignore. Không xóa DVC pointer/tag cũ chỉ vì đổi cách chia sẻ dữ liệu.

Có thể thêm các dòng dưới vào `.git/info/exclude` trên máy local nếu chưa được ignore (không ảnh hưởng Git của người khác; không ngăn file đã track):

```gitignore
/dataset_2k/
/dataset_10k/
/.work/
/release_zip/
/artifacts/
```

Kiểm tra `git status --short` và `git diff --cached --name-only` trước commit. Có thể tiếp tục sử dụng `scripts/preflight_dvc.py --staged` để kiểm tra an toàn nếu phù hợp quy tắc hiện tại, không cần push DVC cho việc bàn giao Drive.

## 10. Đánh giá và đầu ra cuối cùng

| Nhóm chỉ số | Nội dung |
|---|---|
| Data quality | Số ảnh hợp lệ, phân bố class, leakage audit, lỗi nhãn |
| Annotation efficiency | Thời gian gán nhãn/ảnh, thời gian review và QC, tỷ lệ nhãn giữ nguyên/chỉnh/thêm/xóa |
| Model quality | Precision, Recall, mAP50, mAP50–95, AP từng class, độ chênh lệch qua round |
| Active Learning | Số ảnh chọn, ngân sách annotation, so sánh với random nếu có |
| Reproducibility | Dataset version, manifest, checksum, Git commit, weights, config và seed |

Đầu ra cuối: demo pipeline end-to-end; dataset có phiên bản; guideline 6 class; QC report; checkpoint baseline và checkpoint cuối; danh sách hard cases; báo cáo đánh giá trước/sau. Chỉ điền số liệu đã đo thực tế, không mặc định model phải tăng mAP qua mọi vòng.

## 11. Checklist trước khi bàn giao

- [ ] Đúng dataset 2K/10K và đúng round.
- [ ] Đúng taxonomy 6 class, tên ảnh/nhãn và metadata.
- [ ] Kết quả đã kiểm tra, không thiếu file, không chứa dữ liệu bị cấm chia sẻ.
- [ ] Upload Drive hoàn tất, người nhận có quyền tải và mở được file.
- [ ] Lưu báo cáo, cấu hình và thông tin version/checksum cần thiết.
- [ ] Push phần code thay đổi lên GitHub qua branch/PR nếu có.

---

**Tóm tắt:** Clone code từ GitHub → tải dataset trực tiếp từ Google Drive → chạy phần việc trên máy local → upload kết quả lên Drive → cập nhật code/báo cáo lên GitHub → tiếp tục vòng Active Learning.
