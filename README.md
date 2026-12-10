# End-to-End Human-in-the-Loop Annotation Lab — BDD100K

Hướng dẫn sử dụng cho nhóm 5 thành viên. Dự án sử dụng GitHub để quản lý mã nguồn và phiên bản, DVC để quản lý dữ liệu, Google Drive for Desktop để đồng bộ dữ liệu giữa các máy. Không cần server riêng, Google Cloud, OAuth Client hoặc backend `dvc[gdrive]`.

## 1. Thông tin dự án

- GitHub: https://github.com/TranDHoa/End-to-End-Human-in-the-Loop-Annotation-Lab
- Google Drive của nhóm: https://drive.google.com/drive/folders/1XFNF0XeK9Etuhw58vTPwlxjfh2veIuWb?usp=sharing
- Google Drive 2K ảnh: https://drive.google.com/drive/folders/1B0Xt-qGYysiWKbCEvhTPKXm5h7j-8XMa?usp=drive_link
- Phiên bản dữ liệu gốc: `data-v1.0.0`.
- Commit dữ liệu gốc: `a455c6d55874c123ed9d9bb7532eef81a90ceb49`.
- Môi trường đã sử dụng: Windows, PowerShell, Python 3.12.10, Git 2.56.0.windows.4, DVC 3.67.1.
- Random seed: 42; kích thước ảnh: 1280 × 720; leakage audit: PASS (0% leakage phát hiện theo các tiêu chí đã kiểm tra; chưa xác minh được cấp video do không có sequence ID).

### 1.1. Các tập dữ liệu

| Tập | Số ảnh | Nhãn | Nơi lưu trữ |
|---|---:|---|---|
| `train_seed` | 2.000 | Chưa công bố GT | `base_storage` |
| `val` | 1.000 | YOLO GT | `base_storage` |
| `test` | 2.000 | YOLO GT | Riêng, do TV1 kiểm soát |
| `pool` | 74.860 | Chưa công bố GT | `base_storage` |
| **Tổng** | **79.860** | | |
| `metadata` | — | Manifest, thống kê tổng hợp, cấu hình split | `base_storage` (bản gốc), `team_storage` (bản cập nhật AL) |
| `gt_labels` | — | Nhãn gốc của seed và pool | Chỉ TV1 giữ |

Trạng thái ghi nhận khi soạn hướng dẫn: GitHub đã nhận `main` và tag gốc; DVC đã push seed, val, metadata vào ổ Google Drive Desktop; pool đang được push (32% theo log cuối). TV1 phải xác nhận Drive đồng bộ hoàn tất và kiểm thử pull từ máy khác trước khi công bố tập tương ứng sẵn sàng. Bảng trên mô tả cấu hình đích, không khẳng định tất cả tập đã online.

### 1.2. Taxonomy chung

| ID | Tên class | Ý nghĩa |
|---:|---|---|
| 0 | car | Ô tô con |
| 1 | bus | Xe buýt |
| 2 | truck | Xe tải |
| 3 | traffic sign | Biển báo giao thông |
| 4 | traffic light | Đèn tín hiệu giao thông |
| 5 | pedestrian | Người đi bộ |

Nguồn chuẩn: `config/classes.json`. BDD alias `person` được ánh xạ thành `pedestrian`. Không gộp rider, motorcycle, bicycle vào các class trên. Không dùng đầu ra 5 class cũ.

Nhãn YOLO Detection: mỗi dòng có `class_id x_center y_center width height`, tọa độ chuẩn hóa trong [0,1]. Tên file nhãn phải trùng stem của ảnh JPG; ảnh âm tính đã QC có file TXT rỗng, không được thiếu file. Không ghi confidence vào nhãn YOLO dùng để train.

## 2. Cài đặt một lần — tất cả thành viên

### Bước 1 — Nhận quyền truy cập

TV1 mời tài khoản GitHub vào repo (khuyến nghị Private) và chia sẻ Drive qua Gmail cá nhân của từng thành viên:

- `dvc_base`: Viewer cho TV2–TV5, TV1 có quyền ghi.
- `dvc_results`: Editor cho thành viên có nhiệm vụ xuất kết quả.
- Không cấp Editor ở thư mục cha nếu muốn bảo vệ `dvc_base`. Không chia sẻ công khai.

### Bước 2 — Cài Google Drive for Desktop

Tải tại https://www.google.com/drive/download/ và đăng nhập bằng Gmail đã được cấp quyền. Có thể chọn Stream files. Nếu không thấy thư mục nhóm trong ổ Google Drive, vào Drive web → Shared with me → chọn thư mục được chia sẻ → Organize → Add shortcut → My Drive (nếu chỉ được chia sẻ từng thư mục con thì thêm shortcut cho từng thư mục).

Mở File Explorer để xác định đường dẫn thực tế. Ví dụ trên máy TV1:

```powershell
Test-Path "G:/My Drive/BDD100K/dvc_base"
Test-Path "G:/My Drive/BDD100K/dvc_results"
```

Cả hai phải trả về `True`. Nếu không, kiểm tra tài khoản, quyền và đường dẫn. Ký tự ổ đĩa, tên My Drive và vị trí shortcut có thể khác nhau giữa các máy.

### Bước 3 — Clone repository và cài môi trường

Cài Git và Python 3.10+ (khuyến nghị 3.12). Mở PowerShell tại thư mục lưu project, **không đặt repo trong ổ Google Drive đồng bộ**.

```powershell
git clone https://github.com/TranDHoa/End-to-End-Human-in-the-Loop-Annotation-Lab.git
cd End-to-End-Human-in-the-Loop-Annotation-Lab
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install "dvc==3.67.1"
python --version
git --version
dvc --version
```

Nếu PowerShell chặn activate, có thể chạy `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` rồi kích hoạt lại, nếu chính sách máy cho phép. Hoặc gọi Python trực tiếp từ `.venv/Scripts/python.exe`.

Repo đã được khởi tạo Git/DVC. Không chạy `git init`, `dvc init`, `setup_dvc.ps1` hoặc script 01–03 để tải dữ liệu. Các script đó dành cho TV1 xây dựng dữ liệu từ raw, không dành cho người nhận.

### Bước 4 — Cấu hình hai DVC remote trên máy mình

Chạy ở thư mục gốc repo (nơi có `.git`, `.dvc`, `README.md`). Thay đường dẫn nếu khác máy TV1:

```powershell
dvc remote add --local -f base_storage "G:/My Drive/BDD100K/dvc_base"
dvc remote add --local -f team_storage "G:/My Drive/BDD100K/dvc_results"
dvc remote modify --local base_storage verify true
dvc remote modify --local team_storage verify true
dvc remote list
git check-ignore .dvc/config.local
```

Kết quả mong đợi có `base_storage` và `team_storage`; `config.local` được Git ignore. Không đặt remote mặc định. Mọi lệnh push/pull phải chỉ rõ `-r` và target `.dvc`.

- `base_storage`: dữ liệu gốc đã phát hành; TV2–TV5 chỉ pull.
- `team_storage`: kết quả từng thành viên, dữ liệu train đã QC và metadata cập nhật.

DVC lưu file theo hash; không mở/sửa/đổi tên các file hash trên Drive. Khi pull, DVC tự phục hồi tên ảnh và thư mục.

## 3. Tải dữ liệu theo vai trò

Trước khi tải, xác nhận TV1 đã thông báo Drive đồng bộ xong. Làm việc từ branch `main` mới nhất (lưu các thay đổi đang làm trước khi chuyển branch):

```powershell
git switch main
git pull --ff-only origin main
```

### Thành viên 2 — Pre-label và guideline

```powershell
dvc pull -r base_storage dataset/train_seed.dvc dataset/val.dvc -j 2
```

Ở phiên bản ban đầu, tải metadata:

```powershell
dvc pull -r base_storage dataset/metadata.dvc -j 2
```

Nhận 2.000 ảnh seed chưa công bố GT và 1.000 ảnh val. Sử dụng hai mô hình đã thống nhất, ánh xạ class về ID 0–5, viết guideline, xuất YOLO pre-label và JSON prediction cho TV3. Val chỉ dùng calibration/đánh giá phát triển, không trộn vào train seed.

#### Tự động chạy một round pre-label

`TV2_Prelabel/scripts/run_prelabel_round.py` chạy liền các bước `prelabel.py` → `merge_predictions.py --write-labels` → `auto_qc.py` → `make_package.py` với cấu hình `TV2_Prelabel/configs/prelabel_config.yaml`, rồi xuất gói `artifacts/prelabel/round_N/` cho watcher của TV3.

```powershell
# Round 0: toàn bộ seed TV1 đã phát hành (script 04 yêu cầu đủ seed)
python TV2_Prelabel/scripts/run_prelabel_round.py --round 0 --pull --device 0
# Round N>0: đúng danh sách TV5 (artifacts/hardcases/round_N/selected_images.csv)
python TV2_Prelabel/scripts/run_prelabel_round.py --round 1 --pull --device 0
# Chạy thử vài ảnh: ghi vào .work/prelabel_trial, không bao giờ phát hành
python TV2_Prelabel/scripts/run_prelabel_round.py --round 0 --limit 20
```

- Chọn ảnh theo đúng luật script 04: round 0 lấy mọi ảnh `train_seed` chưa gán nhãn; round N lấy đúng ảnh TV5 chọn, phải còn trong pool và đủ nhóm `group_id`. Số round phải bằng số round TV1 đã phát hành trong `split.json`.
- Trước khi xuất, tool kiểm tra: mỗi ảnh một file YOLO hợp lệ (TXT rỗng cho ảnh âm tính), ảnh trong ZIP trùng md5 với manifest TV1, thứ tự lớp khớp `config/classes.json` và `cvat_labels.json`.
- Gói được dựng trong `round_N.building/` và chỉ đổi tên thành `round_N/` khi đầy đủ. Lần chạy bị ngắt sẽ tiếp tục từ dự đoán model đã lưu. Gói đã phát hành chỉ thay khi có `--replace` (bản cũ chuyển sang `round_N.previous-<thời gian>/`, không xóa); thống nhất với TV1 trước vì TV3 sẽ nhập thành task CVAT mới.
- Mặc định tool không đẩy dữ liệu; cuối lệnh in sẵn các lệnh `dvc add`/`dvc push`/Git. `--dvc-push` chỉ chạy `dvc add` và `dvc push -r team_storage`; commit, push nhánh và PR vẫn làm tay.
- Round 0 trên CPU mất khoảng 2,2 giây/ảnh cho hai model ở imgsz 1280 (khoảng 75 phút cho 2.000 ảnh); dùng `--device 0` nếu có GPU. Round N>0 với `--pull` tải toàn bộ pool (khoảng 75.000 ảnh).

### Thành viên 3 — CVAT và QC

```powershell
dvc pull -r base_storage dataset/train_seed.dvc -j 2
```

Sau khi TV2 đã công bố kết quả và PR được merge:

```powershell
git pull --ff-only origin main
dvc pull -r team_storage artifacts/prelabel/round_0.dvc -j 2
```

Import ảnh và pre-label vào CVAT, kiểm tra nhãn sai lớp, thiếu/thừa đối tượng, bbox lỏng/chặt, xuất nhãn YOLO đã QC, CVAT export và báo cáo. Giữ đúng tên ảnh. Một ảnh đã duyệt phải có một file TXT, kể cả ảnh không có đối tượng mục tiêu.

#### Tự động nhập gói TV2 vào CVAT (Windows)

`TV3_CVAT_QC/scripts/auto_import_prelabel.py` theo dõi `origin/main`. Với mỗi pointer
`artifacts/prelabel/round_N.dvc` mới hoặc đổi hash sau khi PR của TV2 được merge, tool
chạy `dvc pull`, kiểm tra gói YOLO và tạo một CVAT task `TV2 prelabel round_N <hash>`
kèm ảnh và pre-label trên CVAT local. Ảnh được chia thành các lô nhỏ khi gửi để hạn chế
timeout ở CVAT local. Nếu bước tải ảnh hoặc import nhãn lỗi, task dở được xóa để lần
quét sau chạy lại sạch.

Luồng QC của mỗi job (lead khai báo người trong `TV3_CVAT_QC/configs/qc_team.yaml`):

```
QC máy (auto_qc của TV2) → REVIEW: người trong `review` sửa nhãn nháp → QC: người trong `qc` kiểm tra
                                  ↑                                         │ ổn → acceptance (xong)
                                  └──────── không ổn: trả lại ──────────────┘
```

- QC máy: ảnh được sắp theo `qc_candidates.csv` (lỗi `high`, rồi `medium`, rồi `low`, rồi
  ảnh không bị đánh dấu), và mỗi lỗi máy tìm thấy được gắn lên ảnh thành một *issue* CVAT
  (`[auto-QC high] possible_missing_box (car)...`) đúng vị trí box, nên người review biết
  chỗ cần xem. Lỗi cấp ảnh (ví dụ ảnh trống nhưng model thấy vật thể) phủ cả ảnh.
- Task chia thành job `segment_size` ảnh (mặc định 50), ảnh giữ chất lượng
  `image_quality` 95 để biển báo/đèn nhỏ vẫn đọc được.
- Review: mỗi job giao cho người trong `review` đang còn ít ảnh mở nhất. Người review sửa
  xong bấm `completed` → job tự sang `validation`, giao cho người QC.
- QC: người trong `qc` ít việc nhất và khác người đã review job đó. Ổn thì bấm `completed`
  (hoặc chuyển sang `acceptance`); không ổn thì đặt `rejected` (nên kèm issue chỉ chỗ sai)
  → job tự quay về đúng người review, được đếm `returned_by_qc`, sửa xong lại sang QC.
- `allow_self_review: true` chỉ dùng khi thử với một người. Để trống cả hai danh sách thì
  job được tạo nhưng không giao. Giao tay trong CVAT ngoài các thời điểm trên được giữ nguyên.
- `status` ghi `%LOCALAPPDATA%\TV3CvatImporter\stats\jobs.csv` (từng job: stage, người
  review, người QC, ảnh bị máy đánh dấu, số issue của máy, số lần bị QC trả) và `people.csv`
  (từng người: số job/ảnh review và QC, ảnh đã được chấp nhận, ảnh đang chờ họ, số lần bị
  trả), và in tiến độ từng round kèm `ready_for_export` khi mọi job đã `acceptance`.

Xuất nhãn sau QC (lead chạy khi `status` báo `ready_for_export=True`):

```powershell
python TV3_CVAT_QC/scripts/auto_import_prelabel.py export --round 0            # xuất, kiểm tra
python TV3_CVAT_QC/scripts/auto_import_prelabel.py export --round 0 --dvc-push # + dvc add/push
```

- Từ chối nếu còn job chưa `acceptance`, hoặc round trên main đã đổi hash so với task CVAT
  (task cũ). Xuất bằng định dạng `Ultralytics YOLO Detection 1.0`, không kèm ảnh; phiên bản
  CVAT server được ghi vào báo cáo.
- Kiểm tra theo đúng luật `validate_yolo` mà script 04 của TV1 dùng (box trong ảnh, không
  trùng, class hợp lệ), thứ tự class khớp gói round, mỗi ảnh đúng một `.txt`. Ảnh CVAT không
  xuất file được ghi file rỗng (ảnh đã duyệt không có đối tượng), nhưng chỉ khi tổng box xuất
  ra bằng số box trong task, để file bị mất không bị coi nhầm là ảnh rỗng.
- Kết quả dựng ở `artifacts/qc/round_N.building/` rồi mới đổi tên thành `round_N/`;
  `--replace` giữ bản cũ ở `round_N.previous-<thời gian>`. Nội dung: `labels/`,
  `selected.csv`, `cvat_export.zip`, `qc_diff_by_image.csv`, `qc_report.json` (người review/QC,
  số lần bị trả, số box theo class, số box giữ nguyên/chỉnh/đổi class/xóa/thêm so với nhãn
  nháp, tỷ lệ ảnh bị sửa trong nhóm máy đánh dấu và nhóm không bị đánh dấu).
- `--dvc-push` chỉ chạy `dvc add` + `dvc push -r team_storage`; commit `artifacts/qc/round_N.dvc`
  vẫn làm tay. Sau đó TV1 phát hành:
  `python scripts/04_update_al_round.py --round N --selected artifacts/qc/round_N/selected.csv --labels artifacts/qc/round_N/labels`.
Mặc định task được tạo độc lập; nếu đã có Project phù hợp, đặt `CVAT_PROJECT_ID`
trong môi trường Windows để tạo task bên trong Project đó. Địa chỉ mặc định là
`http://localhost:8080`; tool từ chối mọi CVAT_URL không trỏ tới loopback (tên host như
`cvat.local` được chấp nhận chỉ khi nó phân giải toàn bộ về 127.0.0.1/::1) nên không
gửi dữ liệu lên CVAT.ai hay máy chủ ngoài.

Đã chạy thử trọn luồng (tạo task → issue QC máy → review → QC trả lại → review sửa →
QC chấp nhận → export qua `validate_yolo` của TV1) trên CVAT **v2.82.0** cài bằng Docker,
truy cập qua Traefik tại `http://cvat.local:5000` (`cvat.local` trỏ về `127.0.0.1` trong
file hosts). Lưu ý:

- Giữ `cvat-sdk` cùng phiên bản với CVAT server (`requirements.txt` ghim `2.82.0`); khi nâng
  CVAT thì nâng SDK theo.
- Username CVAT phải dài 5–150 ký tự, nên tên trong `qc_team.yaml` cũng vậy.
- Tài khoản tạo token cho watcher là admin (cần quyền tạo task, xem user, đổi người
  làm/stage của job, tạo issue).

Thiết lập một lần trong PowerShell tại repo:

```powershell
[Environment]::SetEnvironmentVariable("CVAT_URL", "http://cvat.local:5000", "User")  # cho cả Scheduled Task
$env:CVAT_URL = "http://cvat.local:5000"
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe TV3_CVAT_QC\scripts\auto_import_prelabel.py configure-token
.\.venv\Scripts\python.exe TV3_CVAT_QC\scripts\auto_import_prelabel.py run-once
.\.venv\Scripts\python.exe TV3_CVAT_QC\scripts\auto_import_prelabel.py install-task
.\.venv\Scripts\python.exe TV3_CVAT_QC\scripts\auto_import_prelabel.py status
```

`configure-token` nhập token ẩn và lưu vào Windows Credential Manager; không đưa
token vào Git hoặc chia sẻ qua chat. `run-once` nhập các round chưa có và ghi nhận
hash từng round để tránh nhập lại (trạng thái cũ chỉ có round 0 được tự chuyển đổi). `install-task` khởi chạy watcher ngay và cài Scheduled Task
chạy watcher khi người dùng đăng nhập; máy cần
đang bật, Google Drive Desktop đã mount, và repo phải ở branch `main` với working
tree sạch. Log nằm trong `%LOCALAPPDATA%\TV3CvatImporter\watcher.log`.

### Thành viên 4 — Training và đánh giá

```powershell
dvc pull -r base_storage dataset/val.dvc -j 2
```

Sau khi TV1 phát hành seed đã QC (`al-round-00`):

```powershell
git pull --ff-only origin main
dvc pull -r team_storage dataset/round_0.dvc -j 2
```

Train trên `dataset/round_0/images` và `dataset/round_0/labels`, validation trên `dataset/val/`. Khi có round mới, tải thêm từng round và train trên hợp của các round đã QC, mỗi ảnh chỉ xuất hiện một lần. Lưu checkpoint `.pt`, cấu hình train, seed, metrics Precision/Recall/mAP và báo cáo. Không tính mAP thực tế trên pool chưa có nhãn độc lập.

Test do TV1 cung cấp riêng hoặc cấu hình một remote đánh giá riêng khi được cấp quyền. Không dùng test để chọn checkpoint, tune hyperparameter hoặc lựa chọn hard cases.

#### Chạy tự động train và xuất gói cho TV5

CLI dưới đây tự động train/đánh giá trên `val`, rồi xuất checkpoint và thống kê để TV5 nhận bàn giao. TV5 tự chạy mining theo đúng phạm vi của thành viên 5; CLI này không tạo selection hard cases. Cần cập nhật pointer đã phát hành trước (`git pull --ff-only origin main`). `--pull` tải các round và metadata từ `team_storage`, cùng `val` từ `base_storage`; lệnh không tự đổi branch hay tải pool/test.

```powershell
python -m TV4_Training.scripts.run_round --round 0 --model yolo26n --pull
```

Sau khi TV1 phát hành round 1, pull checkpoint/metrics vòng 0 để dùng làm mốc, rồi chạy lại với `--round 1 --previous-metrics artifacts/models/round_0/metrics.json`. Tool kiểm tra manifest và nhãn QC, train trên hợp các round đã phát hành, rồi đánh giá bằng `val`. Nếu không có metrics vòng trước thì tool vẫn xuất metrics vòng hiện tại, nhưng ghi rõ không tính được độ chênh lệch. Máy cần GPU NVIDIA tương thích; mặc định dùng `device=0`. Với Kaggle, gắn một input private có cấu trúc chung `round_N/`, `val/`, `metadata/` dưới cùng một root, truyền root đó qua `--dataset-root` và bỏ `--pull`.

Mặc định model khởi tạo từ pretrained weights (`yolo26n.pt` hoặc `rtdetr-l.pt`). Có thể đặt `--weights` để dùng checkpoint vòng trước; cần giữ chính sách khởi tạo nhất quán khi so sánh các vòng. Nếu dùng RT-DETR-L, đặt `--batch 4` để phù hợp bộ nhớ GPU. Môi trường train cần `ultralytics==8.4.228`.

Trước khi train, tool kiểm tra dữ liệu đúng là round đã phát hành: có đủ pointer `dataset/round_0..N.dvc`, pointer không bị sửa chưa commit và `dvc status` khớp. Nếu không, tool dừng. `--allow-unreleased-data` chỉ dùng để thử nghiệm; báo cáo khi đó ghi rõ "không bàn giao". Commit, tag và md5 của từng pointer được ghi vào `run_metadata.json` (`data_version`).

Trong lúc chạy, mọi thứ được ghi vào `artifacts/models/round_N.building/`. Chỉ khi đủ file bàn giao, thư mục mới được đổi tên thành `round_N/`, nên không có gói dở dang để `dvc add` nhầm. Nếu lần chạy trước bị dừng, lần sau chuyển thư mục cũ sang `round_N.failed-<thời gian>/` (không xóa) rồi chạy lại. Lịch sử train đầy đủ (`weights/last.pt`, `results.csv`, …) nằm ở `artifacts/models/round_N_training_run/`, chỉ giữ trên máy, không `dvc add`. Ba loại thư mục này đã được Git ignore; chỉ chạy `dvc add artifacts/models/round_N`, không `dvc add artifacts/models`.

Gói bàn giao `artifacts/models/round_N/` gồm `best.pt`, `metrics.json`, `round_metrics.csv`, `top_k_detections.csv`, `run_metadata.json`, `training_report.md`, `results.csv` (loss/mAP theo epoch) và `train_args.yaml` (siêu tham số, đã bỏ đường dẫn máy). Metrics gồm Precision/Recall, mAP50/mAP50–95, AP theo các ngưỡng IoU 0.50–0.95 và AP từng lớp; khi có metrics round trước, báo cáo ghi delta. `top_k_detections.csv` xếp hạng Top-K detection trên `val` theo confidence; confidence chỉ là điểm xếp hạng, không phải độ chính xác hoặc hard-case score. Tool không tự push lên DVC/Git; TV4 kiểm tra và bàn giao gói model/metrics cho TV5 theo quy trình hiện tại.

##### Tự upload dữ liệu và chạy training trên Kaggle

Có thể dùng Kaggle CLI để kéo DVC, tạo phiên bản mới cho một Kaggle Dataset **đã tồn tại và đặt private**, submit kernel GPU, đợi chạy xong rồi tải artifacts về. Cài Kaggle CLI (`pipx install kaggle`) và đăng nhập (`kaggle auth login`) trước. Chỉ dùng dataset private mà tài khoản có quyền cập nhật và đã được nhóm duyệt; lệnh yêu cầu `--confirm-upload`. Không lưu API token trong repo. Lần đầu cần tạo Kaggle Dataset private; kernel sẽ được tạo nếu chưa có hoặc cập nhật theo slug truyền vào. Công cụ chỉ version dataset hiện có.

```powershell
python -m TV4_Training.scripts.run_kaggle_round `
  --round 0 `
  --kaggle-dataset <owner>/<private-dataset-slug> `
  --kaggle-kernel <owner>/<training-kernel-slug> `
  --confirm-upload --enable-internet
```

Mặc định lệnh tự pull round QC/metadata từ `team_storage` và `val` từ `base_storage`. Gói gửi Kaggle chỉ gồm round QC, `val`, manifest đã lọc còn train/val, class config và code cần train; **không** gồm `pool` hay `test`. `--enable-internet` là tùy chọn riêng vì notebook có thể cần tải Ultralytics/pretrained weights. Dùng `--skip-dvc-pull` nếu dữ liệu đã có sẵn tại `dataset/`. `--top-k` (mặc định 100) điều chỉnh số detection confidence cao nhất được xuất. Kaggle cần quyền cập nhật Dataset, GPU quota và đủ thời gian chạy; script dừng với lỗi nếu Kaggle job thất bại hoặc timeout. Khi job thất bại, script thử tải output dở dang về `artifacts/models/round_N.failed-kaggle-<thời gian>/` để xem lỗi. Artifacts được tải qua `round_N.building/` rồi mới thành `artifacts/models/round_N/`; lịch sử train vào `round_N_training_run/`. Kernel tự cài `ultralytics==8.4.228` và nhận thông tin phiên bản dữ liệu (`data_version.json`) từ máy chạy lệnh. Dùng dataset và kernel Kaggle **riêng** cho tool này, vì mỗi lần chạy sẽ ghi đè code kernel và nội dung phiên bản dataset mới nhất. Chưa có quyền truy cập Kaggle trong máy chạy lệnh thì bước upload/run không thể tự thực hiện.

### Thành viên 5 — Hard Case Mining

```powershell
dvc pull -r base_storage dataset/pool.dvc -j 2
# Metadata phiên bản gốc (trước khi có round AL đã QC)
dvc pull -r base_storage dataset/metadata.dvc -j 2
```

Sau khi TV4 công bố model:

```powershell
git pull --ff-only origin main
dvc pull -r team_storage artifacts/models/round_0.dvc -j 2
```

Dùng checkpoint đã công bố chạy inference trên pool, chọn ảnh khó theo thuật toán của nhóm. Chỉ chọn ảnh có `active_split == pool`, `label_status == unlabeled` trong manifest mới nhất. Chọn toàn bộ ảnh còn khả dụng cùng `group_id` để tránh phá nhóm leakage; thống nhất ngân sách ảnh trước QC. Không lấy test hoặc đọc GT gốc để chấm điểm lựa chọn ảnh.

**Metadata từ `al-round-00` trở đi:** sau khi TV1 phát hành round mới và cập nhật main, TV2–TV5 dùng lệnh sau để tải metadata mới nhất thay cho lệnh `base_storage` phía trên:

```powershell
git pull --ff-only origin main
dvc pull -r team_storage dataset/metadata.dvc -j 2
```

`base_storage` giữ nguyên metadata bản gốc; pointer `dataset/metadata.dvc` trên main sẽ đổi theo round. Nếu cần tái lập bản gốc, checkout tag `data-v1.0.0` trong workspace sạch và pull metadata từ `base_storage`.

### Kiểm tra sau khi tải

Ví dụ với seed:

```powershell
(Get-ChildItem dataset/train_seed/images -File -Filter *.jpg).Count
dvc status dataset/train_seed.dvc
```

Kết quả: 2.000 ảnh và dữ liệu không thay đổi. Với val: 1.000; pool: 74.860. Chỉ kiểm tra target đã tải; không cần tải toàn bộ repo để `dvc status` toàn project sạch. Không chạy `dvc add` hoặc `dvc commit` để che lỗi hash của dữ liệu đầu vào.

## 4. Quy ước kết quả và branch

Dùng `artifacts/` làm thư mục phát hành kết quả qua DVC. Đây là quy ước mới thay cho `outputs/` vì `.gitignore` và `scripts/preflight_dvc.py --staged` hiện chặn toàn bộ `outputs/`. Có thể dùng `outputs/` cho file tạm, nhưng chuyển/copy kết quả cần bàn giao sang `artifacts/`. Không ignore cả thư mục `artifacts/`; DVC sẽ tạo ignore riêng cho thư mục dữ liệu được track.

| Thành viên | Branch ví dụ vòng 0 | Thư mục phát hành |
|---|---|---|
| TV1 | `main` (hoặc branch release rồi PR) | `dataset/round_0`, `dataset/metadata` |
| TV2 | `tv2-prelabel-r0` | `artifacts/prelabel/round_0` |
| TV3 | `tv3-qc-r0` | `artifacts/qc/round_0` |
| TV4 | `tv4-training-r0` | `artifacts/models/round_0` |
| TV5 | `tv5-hardcases-r1` | `artifacts/hardcases/round_1` |

Cấu trúc đầu ra thống nhất (tên report có thể điều chỉnh, các thư mục nhãn/checkpoint và selection CSV giữ thống nhất):

```text
artifacts/
├── prelabel/round_0/
│   ├── labels/                 # YOLO TXT theo tên ảnh
│   ├── predictions.json
│   ├── guideline.md
│   └── prelabel_report.md
├── qc/round_0/
│   ├── labels/                 # YOLO TXT đã QC, một file/ảnh
│   ├── cvat_export.zip
│   └── qc_report.md
├── models/round_0/
│   ├── best.pt
│   ├── metrics.json
│   └── training_report.md
└── hardcases/round_1/
    ├── selected_images.csv     # cột image_id, tên JPG gốc
    ├── scores.csv
    └── mining_report.md
```

Mỗi gói nên ghi phiên bản dataset/round đầu vào, model sử dụng, cấu hình, người thực hiện và số lượng ảnh. Không đưa GT riêng, test, token, credential vào gói kết quả dùng chung. Các file nằm trong gói DVC được tải qua DVC, không phải Git trực tiếp.

## 5. Cách push và pull kết quả — áp dụng cho mọi thành viên

Ví dụ TV2 ở vòng 0. Thực hiện trước khi làm việc, tại repo gốc:

```powershell
git switch main
git pull --ff-only origin main
git switch -c tv2-prelabel-r0
New-Item -ItemType Directory -Force artifacts/prelabel/round_0
```

Thực hiện pre-label, lưu đủ kết quả vào thư mục trên. Sau khi kiểm tra:

```powershell
dvc add artifacts/prelabel/round_0
dvc push -r team_storage artifacts/prelabel/round_0.dvc -j 2
dvc status -c -r team_storage artifacts/prelabel/round_0.dvc
```

Kiểm tra Google Drive Desktop đã đồng bộ hoàn toàn lên cloud. `dvc push` hoặc `dvc status -c` thành công chỉ chứng minh dữ liệu ở filesystem remote trên máy này, chưa chứng minh mọi máy đã nhìn thấy dữ liệu. Không công bố pointer khi Drive vẫn đang đồng bộ.

Sau khi đồng bộ xong:

```powershell
git add artifacts/prelabel/round_0.dvc artifacts/prelabel/.gitignore
# Thêm mã nguồn của mình bằng đường dẫn cụ thể nếu có.
python scripts/preflight_dvc.py --staged
if ($LASTEXITCODE -ne 0) { throw "Staged-file guard failed" }
git diff --cached --stat
git commit -m "prelabel: complete round 0"
git push -u origin tv2-prelabel-r0
```

Tạo Pull Request từ `tv2-prelabel-r0` vào `main`, TV1 hoặc người review kiểm tra trước khi merge. Nếu branch đã tồn tại, dùng `git switch <branch>` thay cho `git switch -c <branch>`.

Người nhận (TV3) sau khi PR merge:

```powershell
git switch main
git pull --ff-only origin main
dvc pull -r team_storage artifacts/prelabel/round_0.dvc -j 2
dvc status artifacts/prelabel/round_0.dvc
```

### Lệnh tương ứng cho các thành viên khác

Mỗi thành viên thực hiện cùng quy trình: tạo branch từ main mới nhất trước khi làm, tạo gói thật, DVC add/push, xác nhận Drive sync, Git add pointer và `.gitignore` cùng thư mục, chạy staged guard, commit, push branch và PR.

| Vai trò | DVC add | DVC push/pull target (`team_storage`) |
|---|---|---|
| TV3 | `dvc add artifacts/qc/round_0` | `artifacts/qc/round_0.dvc` |
| TV4 | `dvc add artifacts/models/round_0` | `artifacts/models/round_0.dvc` |
| TV5 | `dvc add artifacts/hardcases/round_1` | `artifacts/hardcases/round_1.dvc` |

Ví dụ lệnh TV3 sau khi QC (đã ở branch `tv3-qc-r0`):

```powershell
dvc add artifacts/qc/round_0
dvc push -r team_storage artifacts/qc/round_0.dvc -j 2
# Kiểm tra Drive đã sync xong rồi mới tiếp tục.
git add artifacts/qc/round_0.dvc artifacts/qc/.gitignore
python scripts/preflight_dvc.py --staged
if ($LASTEXITCODE -ne 0) { throw "Staged-file guard failed" }
git diff --cached --stat
git commit -m "qc: complete round 0"
git push -u origin tv3-qc-r0
```

TV4 và TV5 thay đường dẫn, branch và commit message tương ứng. Nếu gói đã phát hành cần sửa, thống nhất với TV1 và tạo commit/PR mới; không ghi đè hoặc di chuyển tag phát hành cũ.

## 6. Vòng lặp Active Learning — TV1 phát hành dataset mới

```text
TV1: Dataset gốc (data-v1.0.0)
  → TV2: Pre-label seed
  → TV3: CVAT / QC
  → TV1: Đóng gói seed đã QC (al-round-00)
  → TV4: Train / đánh giá trên val
  → TV5: Mining từ pool → selected_images.csv
  → TV2: Pre-label batch được chọn
  → TV3: QC batch mới
  → TV1: Phát hành al-round-01, cập nhật metadata
  → TV4: Retrain trên tất cả round đã QC → lặp lại
```

### 6.1. Round 0: seed đã QC

Chỉ TV1 chạy script 04. Sau khi PR của TV3 đã merge, đồng bộ main và nhận gói QC:

```powershell
git switch main
git pull --ff-only origin main
dvc pull -r team_storage artifacts/qc/round_0.dvc -j 2
New-Item -ItemType Directory -Force .work
Import-Csv dataset/metadata/data_manifest.csv | Where-Object { $_.base_split -eq 'train_seed' } | Select-Object image_id | Export-Csv .work/selected_seed.csv -NoTypeInformation -Encoding UTF8
python scripts/04_update_al_round.py --round 0 --selected .work/selected_seed.csv --labels artifacts/qc/round_0/labels
```

Script kiểm tra seed đầy đủ, nhãn YOLO hợp lệ, hash ảnh và cập nhật manifest. Không tiếp tục nếu script báo lỗi. Sau khi thành công:

```powershell
dvc add dataset/round_0 dataset/metadata
dvc push -r team_storage dataset/round_0.dvc dataset/metadata.dvc -j 2
# Xác nhận Drive Desktop đồng bộ xong.
git add dataset/round_0.dvc dataset/metadata.dvc dataset/.gitignore
python scripts/preflight_dvc.py --staged
if ($LASTEXITCODE -ne 0) { throw "Staged-file guard failed" }
git diff --cached --stat
git commit -m "data: release AL round 0"
git tag -a al-round-00 -m "Reviewed seed dataset"
git push origin main
git push origin al-round-00
```

Nếu main có bảo vệ branch, thực hiện commit qua branch release và PR, tạo tag trên commit đã merge. Không chạy lại lệnh `dvc add`/script 04 nếu round đã tồn tại.

### 6.2. Round 1 và các vòng tiếp theo

TV5 xuất `artifacts/hardcases/round_1/selected_images.csv`:

```csv
image_id
example-0001.jpg
example-0002.jpg
```

Tên trên chỉ là ví dụ; dùng tên ảnh thật từ manifest. TV1 kiểm tra selection, tạo batch ảnh từ pool để TV2/TV3 xử lý (chỉ batch đã chọn, không kèm GT). Hai thành viên xuất `artifacts/prelabel/round_1` và `artifacts/qc/round_1` như vòng 0.

Ví dụ TV1 sau khi đã nhận đủ QC và selection:

```powershell
git pull --ff-only origin main
dvc pull -r team_storage artifacts/hardcases/round_1.dvc artifacts/qc/round_1.dvc -j 2
python scripts/04_update_al_round.py --round 1 --selected artifacts/hardcases/round_1/selected_images.csv --labels artifacts/qc/round_1/labels
dvc add dataset/round_1 dataset/metadata
dvc push -r team_storage dataset/round_1.dvc dataset/metadata.dvc -j 2
# Sau khi Drive đồng bộ xong:
git add dataset/round_1.dvc dataset/metadata.dvc dataset/.gitignore
python scripts/preflight_dvc.py --staged
if ($LASTEXITCODE -ne 0) { throw "Staged-file guard failed" }
git diff --cached --stat
git commit -m "data: release AL round 1"
git tag -a al-round-01 -m "Reviewed hard cases round 1"
git push origin main
git push origin al-round-01
```

Đảm bảo bộ nhãn QC chứa chính xác một TXT cho mỗi ảnh đã chọn và không chứa file thừa. Script yêu cầu các round liên tục và chọn đủ nhóm `group_id` còn khả dụng. Các round là delta (batch mới), không phải toàn bộ train. `dataset/pool/` không bị xóa ảnh vật lý; manifest `active_split` xác định pool còn lại. Chỉ TV1 chỉnh sửa metadata. Không chạy lại script 03 ở chế độ sinh metadata sau khi có round; nếu cần audit base dùng `--audit-only` trên máy TV1 có đủ dữ liệu gốc.

### Đánh giá test cuối cùng

Không chạy test trong từng vòng active learning. Sau khi chốt vòng cuối, TV1 chạy lệnh dưới đây một lần để so baseline round 0 với checkpoint cuối trên cùng test set được bảo vệ:

```powershell
python -m TV4_Training.scripts.evaluate_final_test `
  --baseline artifacts/models/round_0/best.pt `
  --final artifacts/models/round_N/best.pt --model yolo26n `
  --test-root dataset/test --output .work/final_test --confirm-final
```

Thay `round_N` bằng vòng cuối thực tế. Đầu ra báo cáo mAP50–95 tổng thể và AP50–95 của traffic sign. Lệnh này chỉ gọi validation trên test, không train; không dùng kết quả để chọn checkpoint hoặc lập hard cases. Chỉ TV1 chạy khi test đã được cấp quyền và không đưa ảnh/nhãn test vào các gói DVC dùng chung.

## 7. TV1 — Kiểm tra phát hành và quản lý nguồn

TV1 là người duy nhất quản lý raw, ground truth, base data và tag chính thức. Kiểm tra dung lượng Google Drive, điều khoản sử dụng và quyền chia sẻ BDD100K trước khi phát hành.

Kiểm tra base remote sau khi pool push xong:

```powershell
dvc status -c -r base_storage dataset/train_seed.dvc dataset/val.dvc dataset/pool.dvc dataset/metadata.dvc
```

Lệnh trên áp dụng khi metadata pointer vẫn là bản gốc. Sau khi có round, kiểm tra metadata mới với `team_storage`. Kiểm tra trạng thái Google Drive Desktop và yêu cầu ít nhất một thành viên clone/pull seed từ máy riêng, kiểm số ảnh và hash trước khi công bố hoàn thành bàn giao. Kiểm thử pull pool trên máy TV5. Đừng dùng cache có sẵn làm bằng chứng pull từ cloud.

Các script nguồn và báo cáo:

| File | Nhiệm vụ |
|---|---|
| `scripts/01_validate_and_clean.py` | Kiểm tra và làm sạch ảnh, mapping YOLO |
| `scripts/02_split_dataset.py` | Chia 4 tập, nhóm ảnh gần trùng |
| `scripts/03_check_leakage_and_stats.py` | Audit, thống kê, báo cáo |
| `scripts/04_update_al_round.py` | Cập nhật round sau QC |
| `scripts/setup_dvc.ps1` / `.sh` | Khởi tạo base DVC trên máy TV1 |
| `scripts/preflight_dvc.py --staged` | Kiểm tra file trước commit |
| `data_report.md` | Báo cáo chất lượng dữ liệu thực tế |

Nguồn BDD100K: https://bdd-data.berkeley.edu/ ; danh sách archive/checksum: https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst. TV1 lưu nguồn tải, checksum, phiên bản annotation, quyền sử dụng và nhật ký làm sạch. Không cần tải lại hoặc chạy lại pipeline khi chỉ tham gia nhóm. Nếu tái dựng base từ đầu, dùng README chuẩn bị dữ liệu cũ hoặc `--help` của script, kiểm tra quota theo số ảnh hợp lệ thực tế (79.860 ở bản hiện tại), audit lại và phát hành phiên bản mới thay vì ghi đè bản gốc.

## 8. Quy tắc bảo mật và xử lý lỗi

- Không đưa `raw/`, `.work/`, `.dvc/cache/`, `.dvc/config.local`, `dataset/gt_labels/`, nhãn test, thông tin xác thực lên kho dùng chung. File pointer `.dvc` không chứa toàn bộ dữ liệu; Git ignore không ngăn force-add, vì vậy kiểm tra staged files trước commit. BDD100K có nhãn công khai từ nguồn gốc; nhóm phải tuân thủ quy định blind-label, không tra GT seed/pool.
- Không chạy `dvc push` hoặc `dvc pull` không chỉ rõ target và remote. Không chạy `dvc gc --cloud`, không xóa file hash, không xóa cache của mình nếu cần khôi phục phiên bản.
- Không chỉnh sửa base data, val, test; không cho nhiều thành viên push cùng remote đồng thời. Thống nhất thứ tự bàn giao. Google Drive Desktop là cơ chế đồng bộ filesystem trung gian, không phải DVC Google Drive API chính thức; có thể bị chậm, quota hoặc xung đột đồng bộ.
- Không dùng `git push --force` lên main; không tự merge thay đổi metadata của TV1. Nếu có lỗi hash, thiếu file hay xung đột Drive, dừng bàn giao và báo TV1; không dùng `dvc add` để hợp thức hóa dữ liệu lỗi.

| Lỗi | Cách xử lý |
|---|---|
| `Not inside a DVC repo` | `cd` vào thư mục repo, kiểm tra `git rev-parse --show-toplevel` và `Test-Path .dvc` |
| `Test-Path` trả về False | Kiểm tra đường dẫn thực tế, quyền chia sẻ, shortcut và Drive Desktop đang chạy |
| Không tìm thấy remote | Chạy lại cấu hình remote `--local` ở mục 2 |
| Missing cache / failed to pull | Kiểm tra đúng remote/phiên bản, quyền, trạng thái Drive cloud; người gửi push lại target thiếu nếu cần |
| `dvc status` báo không có dữ liệu | Kiểm tra file `.dvc` và `.gitignore`; không dùng wildcard chặn cả dataset/artifacts; hỏi TV1 nếu chưa rõ |
| `git pull --ff-only` thất bại | Có lịch sử phân kỳ; giữ thay đổi, báo người phụ trách Git, không force |
| Drive hết dung lượng | Dừng upload, kiểm tra quota; không xóa dữ liệu remote tùy tiện |

## 9. Checklist thành viên trước khi bàn giao

- [ ] Dữ liệu đầu vào đúng phiên bản/round, đúng 6 class.
- [ ] Kiểm tra kết quả và báo cáo theo nhiệm vụ.
- [ ] `dvc add` đúng thư mục `artifacts/` của mình.
- [ ] `dvc push -r team_storage` đúng target.
- [ ] Drive Desktop báo đồng bộ hoàn tất, không có lỗi.
- [ ] Kiểm tra Git staged guard và không có dữ liệu nặng hoặc bí mật trong Git.
- [ ] Git push branch và tạo PR vào main.
- [ ] Người nhận pull và kiểm tra dữ liệu thành công.

**Tóm tắt:** GitHub lưu code và pointer; Drive lưu dữ liệu theo hash; mỗi máy có DVC cache riêng. Khi nhận: `git pull` → `dvc pull`. Khi gửi: `dvc add` → `dvc push` → xác nhận Drive sync → `git commit` → `git push` → PR.
