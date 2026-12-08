# TV5 — Module 5: Kiến trúc code & luồng chạy

> **Trạng thái tài liệu:** đồng bộ với code ngày **2026-12-07** (sau vòng thử nghiệm
> BDD100K 3.000 ảnh). Xem §0.1 để biết những gì đã thay đổi.

Đặc tả **kiến trúc code** của Mục 5, theo 4 tầng (pillar), kèm hợp đồng Input/Output.

Tài liệu liên quan:
- Đặc tả luồng chạy (file nào / hàm nào / tính năng gì): **file này**
- Đặc tả Input: `TV5-SPEC-input.md`
- Đặc tả Output: `TV5-SPEC-output.md`
- Đặc tả kiến trúc & thuật toán (bản đầy đủ): `Docs/TV5-Active-Learning-kien-truc.html`

---

## 0.1 Những gì đã thay đổi (2026-12-07)

Bản này được đồng bộ lại sau vòng thử nghiệm thực tế trên BDD100K 3.000 ảnh.
Những điểm **khác** so với bản đặc tả đầu tiên:

| # | Thay đổi | Vị trí | Ảnh hưởng |
|---|---|---|---|
| 1 | **Backend RT-DETR riêng** (`framework: rtdetr`) | `pillar_3_core/inference/rtdetr_det.py` | RT-DETR có layout head khác YOLO ⇒ cần backend riêng để giữ **vector xác suất**. |
| 2 | **Export ONNX raw-decoder** | `scripts/export_rtdetr_onnx.py` | Export ONNX chuẩn mất xác suất ⇒ graph riêng với output `dec_bboxes`/`dec_scores`. |
| 3 | **Sửa bug `_map_class`** | `pillar_3_core/inference/ultralytics_det.py` | Lớp COCO ngoài taxonomy **loại bỏ** thay vì fallback về id gốc. Lệch class tối đa **81 pp** trước khi sửa. |
| 4 | **`class_map` theo tên** | §3.1.1 của SPEC-input | Ưu tiên khoá tên; khoá số ghi đè. |
| 5 | **Bộ dataset `bdd100k_3000`** | `configs/datasets.yaml` | Đường dẫn **tuyệt đối** được chấp nhận cho `root`. |
| 6 | **Model thứ hai không nạp được ⇒ không fail** | `pillar_3_core/pipeline.py` | Warning + tắt T2, vòng vẫn chạy. |
| 7 | **5 test mới** (`TestTaxonomyMapping`) | `tests/test_module5.py` | Tổng số test: 19 → **32**. |
| 8 | **Cảnh báo quota class không đạt** | `pillar_3_core/pipeline.py` | `traffic sign` không đạt được với COCO pretrained ⇒ phải báo cáo. |
| 9 | **Chấm điểm đa tiến trình** | `pillar_3_core/parallel_scoring.py` | Pool được chia chunk cho N tiến trình worker. Artefact **không** đổi so với chạy 1 tiến trình. |
| 10 | **Tách 2 giai đoạn theo backend** | `pillar_3_core/parallel_scoring.py` | YOLO scale được với đa tiến trình, RT-DETR-ONNX thì **không** ⇒ phải tách 2 giai đoạn. |
| 11 | **`runtime.secondary_workers`** | `shared/config.py`, `configs/*.yaml` | Số tiến trình cho model thứ hai (mặc định **1**). |
| 12 | **5 test mới** (`TestParallelScoring`) | `tests/test_module5.py` | Tổng số test: 32 → **37**. |

### Hiệu năng đo trên máy thật (i5-1135G7, 4 lõi vật lý, 16 GB, CPU)

**Tốc độ**

| Backend | 1 tiến trình | 4 tiến trình | Kết luận |
|---|---|---|---|
| YOLO26n (PyTorch) | 10,82 img/s | 6,46 img/s **mỗi** tiến trình | **Scale tốt** ⇒ dùng `workers` tiến trình. |
| RT-DETR-l (ONNX) | 1,82 img/s | 1,31 img/s **tổng** | **Không scale** ⇒ giữ `secondary_workers: 1`. |

> Vì sao RT-DETR không scale? ONNX Runtime mở **thread pool riêng trong mỗi tiến trình**.
> 4 tiến trình × 4 luồng = 16 luồng tranh chấp trên 4 lõi ⇒ tổng throughput **giảm**.
> Vì vậy `score_pool()` chạy **2 giai đoạn**: giai đoạn 1 (YOLO, `workers` tiến trình),
> giai đoạn 2 (RT-DETR, 1 tiến trình). Giai đoạn 2 **đọc lại** dự đoán của giai đoạn 1
> từ cache ⇒ model chính **không** bị chạy 2 lần.

**Bộ nhớ — nguyên nhân máy treo (đã sửa 2026-12-08)**

Lần chạy trước đã làm máy **treo**. Nguyên nhân không phải số tiến trình mà là
**memory arena của ONNX Runtime**:

| Arena ONNX | Batch | RSS của tiến trình | Tốc độ |
|---|---|---|---|
| **Bật** (mặc định) | 4 | 904 MB | 0,89 img/s |
| **Bật** | 8 | 1.565 MB | 0,71 img/s |
| **Bật** | 16 | **2.975 MB** | 0,69 img/s |
| **Tắt** | 4 | 256 MB | 0,79 img/s |
| **Tắt** | 8 | 257 MB | 1,07 img/s |
| **Tắt** | 16 | **253 MB** | **1,11 img/s** |

Arena của ONNX Runtime giữ **buffer lớn nhất từng cấp phát** và **không bao giờ
trả lại cho OS**. Với 4 worker ⇒ ~12 GB ⇒ máy 16 GB bắt đầu swap ⇒ treo.
Tắt arena: RAM giảm **12×** và nhanh hơn **60 %**.

Ba quy tắc giữ bộ nhớ có kiểm soát (xem `pillar_3_core/parallel_scoring.py`):

1. **Mỗi worker chỉ nạp detector của giai đoạn đó.** Giai đoạn 1 (YOLO) không
   nạp RT-DETR ⇒ tiết kiệm ~250 MB × số worker.
2. **Tắt ONNX memory arena** (`options.enable_cpu_mem_arena = False`).
3. **Ngân sách bộ nhớ** (`budget_worker_count`): số worker được giảm xuống khi
   RAM khả dụng không đủ. Kết quả **không** phụ thuộc số worker ⇒ giảm worker
   chỉ tốn thời gian, không mất tính đúng đắn.

Kèm theo: `MAX_BATCH` của YOLO giảm 32 → **16**, `runtime.chunk_size` mặc định
250 → **64** (một chunk giữ số dự đoán của 250 ảnh cùng lúc trong RAM).

---

## 0. Tổng quan

```
                 pipeline / app  (TV1..TV4)          TV5 Module 5
                 ┌──────────────────────┐
   request ─────►│ PILLAR 0             │  entrypoint     ← public API
                 │  nhận lệnh chạy      │
                 └──────────┬───────────┘
                            │
                 ┌──────────▼───────────┐
                 │ PILLAR 1             │  input factory  (TEST DOUBLE)
                 │  tạo input giả lập    │  — tự động tắt khi có dữ liệu thật
                 └──────────┬───────────┘
                            │
                 ┌──────────▼───────────┐
                 │ PILLAR 2             │  input loader   ← nơi duy nhất hiểu
                 │  đọc & chuẩn hoá      │                 định dạng upstream
                 └──────────┬───────────┘
                            │  SampleMeta[]  (chuẩn hoá)
                 ┌──────────▼───────────┐
                 │ PILLAR 3 (CORE)      │  inference → scoring → selection
                 │  tính toán hard case  │  → artefacts
                 └──────────┬───────────┘
                            │
                 selected_images.csv · scores.csv · mining_report.md
```

### Nguyên tắc thiết kế

| # | Luật | Hệ quả |
|---|---|---|
| R1 | Code không chứa tên bộ dữ liệu | Không có `"bdd100k"` rải rác trong code. Mọi tên đến từ `configs/datasets.yaml`. |
| R2 | Tầng 2 là nơi duy nhất hiểu về upstream | Đổi định dạng của TV1/TV2/TV3/TV4 ⇒ chỉ sửa adapter, **không** đụng core. |
| R3 | Deterministic | Cùng input + config + seed ⇒ kết quả giống hệt. Mọi vòng lặp `sorted`. |
| R4 | Fail sớm, fail rõ | Validate input trước khi tốn GPU; lỗi phải nêu *vi cái gì*. |
| R5 | Scoring tách khỏi Selection | Đổi thuật toán chọn không cần inference lại. |

---

## 1. Cây thư mục

```
End-to-End-Human-in-the-Loop-Annotation-Lab/
├── config/classes.json                    # dùng chung toàn hệ (KHÔNG copy)
├── scripts/04_update_al_round.py          # ← TV1 đọc file tao ra
├── TV5_ActiveLearning/                    # ═══ SOURCE — được commit ═══
│   ├── configs/
│   │   ├── datasets.yaml                  # đăng ký bộ dữ liệu (N bộ)
│   │   └── active_learning.yaml           # tham số thuật toán cho vòng hiện tại
    ├── shared/                            # kiểu dữ liệu & helper dùng chung
    │   ├── types.py                       # ALRequest, RunResult, Box, SampleMeta, ScoreSignals
    │   ├── config.py                      # loader + validate YAML
    │   ├── io_utils.py                    # CSV/JSON atomic, hash, percentile
    │   ├── hashing.py                     # md5/pixel_md5/phash — công thức GIỐNG TV1
    │   └── paths.py                       # nguồn sự thật duy nhất về đường dẫn
    ├── pillar_0_entrypoint/               # TẦNG 0 — nhận lệnh chạy
    │   └── entrypoint.py                  #   build_request / run / run_from_payload / main
    ├── pillar_1_input_factory/            # TẦNG 1 — tạo input (test double)
    │   └── factory.py                     #   generate_mock_dataset / ensure_mock_inputs
    ├── pillar_2_input_loader/             # TẦNG 2 — đọc & chuyển đổi input
    │   ├── loader.py                      #   load_pool / validate_pool / selection_is_valid
    │   └── adapters/
    │       ├── base.py                    #   Adapter (ABC) + AdapterContext
    │       ├── manifest_csv.py            #   layout production (17 cột)
    │       ├── generic_csv.py             #   CSV phẳng bất kỳ
    │       └── coco.py                    #   instances_*.json
    ├── pillar_3_core/                     # TẦNG 3 — lõi
    │   ├── pipeline.py                    #   run_round() — orchestrator
    │   ├── inference/
    │   │   ├── base.py                    #   Detector (ABC)
    │   │   ├── ultralytics_det.py         #   forward thô + NMS tự quản lý
    │   │   ├── rtdetr_det.py              #   backend RT-DETR (query + logit)
    │   │   └── mock_detector.py           #   backend giả lập deterministic
    │   ├── scoring/
    │   │   ├── signals.py                 #   T1..T6 + normalise + aggregate
    │   │   └── selectors.py               #   guardrail / quota / group / rank
    │   ├── artifacts.py                   #   ghi selected_images.csv, scores.csv, run_meta.json
    │   └── reporting.py                   #   sinh mining_report.md
    ├── scripts/
    │   ├── run_module5.py                 # entrypoint CLI
    │   ├── simulate_pipeline_call.py      # MÔ PHỎNG lệnh gọi từ pipeline/app
    │   ├── validate_selection.py          # kiểm tra contract với script 04
    │   ├── export_rtdetr_onnx.py          # export RT-DETR raw-decoder sang ONNX
    │   └── calibration_report.py          # kiểm chứng ranking trên val
    ├── docs/                              # đặc tả (flow / input / output)
    └── tests/test_module5.py              # 41 unit + contract test
│
└── TV5_ActiveLearning_TMP/                # ═══ RUNTIME — KHÔNG commit ═══
    ├── .gitignore                         #   chặn mọi thứ bên trong
    ├── outputs/
    │   ├── pipeline_request.json          #   payload mô phỏng (tái lập được)
    │   └── round_N/                       #   artefact của vòng chạy
    │       ├── selected_images.csv
    │       ├── scores.csv
    │       ├── mining_report.md
    │       ├── run_meta.json
    │       └── rankings/full.csv
    └── work/                              #   dataset giả, cache, dự đoán thô
        └── mock_<dataset_id>/
```

> **Quy tắc commit.** Chỉ `TV5_ActiveLearning/` được commit. `TV5_ActiveLearning_TMP/`
> chứa toàn bộ thứ sinh ra khi chạy và có `.gitignore` riêng chặn mọi thứ bên
> trong (`*` + `!.gitignore`). Với bộ dữ liệu production, artefact được phát hành
> qua DVC (chỉ file `.dvc` pointer được commit).

---

## 2. TẦNG 0 — Nhận lệnh chạy

**Thư mục**: `pillar_0_entrypoint/`
**File**: `entrypoint.py`
**Vai trò**: public API duy nhất của Module 5. Pipeline/app gọi vào đây sau khi train xong.

### Hàm

| Hàm | Chữ ký | Chức năng |
|---|---|---|
| `build_request` | `(payload: dict\|None, **cli) -> ALRequest` | Gộp payload JSON + tham số CLI thành 1 request. CLI > payload > YAML. |
| `run` | `(request: ALRequest) -> RunResult` | Thực thi 1 vòng AL. Đây là hàm mà pipeline/app gọi. |
| `run_from_payload` | `(payload: dict) -> RunResult` | Wrapper cho app: `run_from_payload({...})`. |
| `main` | `(argv: list\|None) -> int` | CLI của `run_module5.py`. |

### Luồng `run()`

```
run(request)
  ├─ 1. load_al_config(config_path, dataset_config_path, overrides)   → ALConfig
  │      fail ⇒ RunResult(ok=False, errors=["configuration error: ..."])
  ├─ 2. nếu mode == "mock":  ensure_mock_inputs(config, request)      → TẦNG 1
  │      + ép framework = "mock" cho model (vì chưa có checkpoint thật)
  ├─ 3. run_round(config, request)                                   → TẦNG 3
  │      exception ⇒ errors=["core failure: ..."], RunResult(ok=False)
  ├─ 4. ghi run_result.json (receipt cho pipeline/app)
  └─ 5. trả RunResult
```

### Quy tắc
- `request.dataset_id` là **bắt buộc**; mọi trường khác optional → fallback về YAML.
- Lỗi cấu hình ⇒ `ok=False` + `errors[]`, **không** raise (để app không chết).
- Lỗi trong core ⇒ bắt `ValueError/OSError/RuntimeError`, đóng gói thành `errors[]`.

---

## 3. TẦNG 1 — Tạo input (test double)

**Thư mục**: `pillar_1_input_factory/`
**File**: `factory.py`

### Vì sao tồn tại
Các mục 1, 2, 3, 4 chưa có code hoàn chỉnh. Tầng này **mô phỏng** đúng hình dạng đầu vào thật để test tầng lõi.

### Hàm

| Hàm | Chữ ký | Chức năng |
|---|---|---|
| `generate_mock_dataset` | `(root, *, n_images=240, seed=7, pool_size=None, seed_size=24, val_size=24, test_size=24, multi_image_groups=6, image_size=(320,180), taxonomy_path=None, overwrite=False) -> MockDatasetSpec` | Sinh dataset tổng hợp. |
| `ensure_mock_inputs` | `(config, request) -> MockDatasetSpec` | Nếu dataset thật đã tồn tại ⇒ **không** sinh gì, dùng luôn dataset thật. Nếu không ⇒ sinh và **redirect config** sang dataset giả. |

### Sinh ra gì

| Đường dẫn | Nội dung | Mô phỏng TV nào |
|---|---|---|
| `<root>/{train_seed,val,test,pool}/images/*.jpg` | ảnh JPEG tổng hợp có cấu trúc (bầu trời/đường/vật thể) | TV1 (split) |
| `<root>/metadata/data_manifest.csv` | **đúng 17 cột** production | TV1 |
| `<root>/metadata/split.json` | `base_total`, `taxonomy_sha256`, `rounds[]`, `audit.status="PASS"` | TV1 |
| `<root>/metadata/class_distribution.csv` | phân bố class giả | TV1 |
| `<root>/prelabel/prelabel_predictions.csv` | box + **vector xác suất đầy đủ** | TV2 (pre-label) — **chỉ để giả lập, KHÔNG được TV5 đọc** |

### Quy tắc
- **Deterministic**: cùng `seed` ⇒ byte-for-byte giống nhau.
- `sequence_id` **rỗng 100%** — giữ đúng thực tế BDD100K (xem `Docs/TV5-Active-Learning-kien-truc.html` §7.6).
- Có `multi_image_groups` nhóm nhiều ảnh để test ràng buộc leakage của script 04.
- Phân bố class hiếm mô phỏng pool BDD100K (`bus` 12.8%, `pedestrian` 31.7%...).
- **Hash dùng công thức thật của TV1.** `md5`, `pixel_md5`, `phash` được tính
  bởi `shared/hashing.py` — cùng thuật toán, cùng công thức với
  `scripts/common.py` của TV1 — nên manifest giả **verify được bằng chính code
  kiểm toán của TV1**. Xem `TV5-SPEC-input.md` §6.1 để biết chi tiết món nào
  thật, món nào là giá trị ảo.
- **File pre-label không được nối vào đường chấm điểm.** Điểm số của TV5 đến từ
  checkpoint TV4 chạy trực tiếp trên pool. Xem `TV5-SPEC-input.md` §0 để hiểu
  lý do; bất biến này được test ở
  `tests/test_module5.py::TestArchitectureInvariants`.

---

## 4. TẦNG 2 — Đọc & chuyển đổi input

**Thư mục**: `pillar_2_input_loader/`
**File**: `loader.py`, `adapters/*.py`

### Vì sao "tùy biến được"
Các mục 1–4 có thể chưa chốt định dạng. Vì vậy toàn bộ kiến thức về layout upstream nằm trong **adapter**. Đổi layout ⇒ thêm/sửa 1 adapter, core không đổi 1 dòng.

### Adapter

| Adapter | Layout | Dùng khi |
|---|---|---|
| `manifest_csv` | `dataset/metadata/data_manifest.csv` (17 cột) + `split.json` | **production hiện tại** |
| `generic_csv` | CSV phẳng: `image_id,path[,group_id,split,scene,...]` | bộ mới, layout tự do |
| `coco` | `instances_*.json` | bộ COCO-style |

Interface (`adapters/base.py`):

```python
class Adapter(ABC):
    name: str
    def load_candidates(self, ctx) -> list[SampleView]   # tập chưa gán
    def load_evaluation(self, ctx) -> list[SampleView]   # tập có nhãn (calibration)
    def load_taxonomy(self, ctx) -> list[str]            # tên class theo id
    def dataset_info(self, ctx) -> dict                  # metadata cho provenance
```

### Quy tắc lọc pool (giống hệt `04_update_al_round.py`)

```
eligible ⇔ base_split == pool_split
         ∧ active_split == pool_split      (chưa bị chọn ở vòng nào)
         ∧ label_status == "unlabeled"      (chưa có nhãn người)
```

### Hàm

| Hàm | Chức năng |
|---|---|
| `load_pool(config, load_evaluation=False) -> InputBundle` | Đọc + chuẩn hoá + validate. |
| `validate_pool(bundle) -> list[str]` | Kiểm tra lại invariant. |
| `selection_is_valid(selected, bundle) -> (ok, problems)` | Mô phỏng đúng kiểm tra của TV1. |

### Validate (fail fast, trước khi tốn GPU)

| ID | Kiểm tra | Hành động khi fail |
|---|---|---|
| V1 | pool không rỗng | raise `ValueError` |
| V2 | `image_id` unique | raise `ValueError` |
| V3 | mọi ảnh có `group_id` | raise `ValueError` |
| V4 | không ảnh nào thuộc `exclude_splits` (test/val) | raise `ValueError` |
| V5 | file ảnh tồn tại (spot-check 1% ngẫu nhiên) | raise `FileNotFoundError` + hướng dẫn `dvc pull` |
| V6 | `base_total` khớp | **warn** |
| V7 | có nhóm rò rỉ nhiều ảnh | **warn** (nhắc phải chọn trọn nhóm) |

---

## 5. TẦNG 3 — Lõi

**Thư mục**: `pillar_3_core/`

### 5.1 `inference/`

| File | Hàm | Chức năng |
|---|---|---|
| `base.py` | `Detector` (ABC) | `predict(path) -> ImagePrediction`; `info()` |
| `ultralytics_det.py` | `UltralyticsDetector` | Forward thô + NMS tự quản lý (YOLO26) |
| `rtdetr_det.py` | `RTDETRDetector` | Backend RT-DETR: query set + logit, `.pt` hoặc `.onnx` |
| `mock_detector.py` | `MockDetector`, `build_detector` | Backend giả lập deterministic |

#### Bộ nhớ của backend — ràng buộc cứng

| Hạng mục | Giá trị | Vì sao |
|---|---|---|
| `MAX_BATCH` (YOLO) | 16 | RSS của 1 tiến trình: 235 MB (model) + ~280 MB (batch 16). Batch 32 ⇒ +930 MB. |
| ONNX **memory arena** | **tắt** | Arena giữ buffer lớn nhất từng cấp phát và **không** trả lại OS: batch 16 ⇒ **2.975 MB** RSS thay vì **253 MB**. Tắt arena còn **nhanh hơn 60 %**. |
| `intra_op_num_threads` | `device_threads` | ONNX Runtime mở thread pool riêng trong mỗi tiến trình; N×K luồng tranh chấp trên 4 lõi ⇒ throughput **giảm**. |

#### Vấn đề kỹ thuật then chốt
Ultralytics `predict()` trả `boxes.data = [x1,y1,x2,y2,conf,cls]` — **chỉ có xác suất của class được chọn**, mất vector đầy đủ ⇒ **không tính được margin/entropy**, đúng hai chiến lược mà slide bài giảng khuyến nghị. Đường NMS-free của YOLO26 (`nms=False`) cũng chỉ trả `conf`+`cls`.

⇒ `UltralyticsDetector._forward_with_probs()` chạy mạng trực tiếp, softmax trên chiều class, decode box, và **tự chạy NMS** (`torchvision.ops.nms`) để giữ vector xác suất của mọi box sống sót.

#### Ba backend, ba layout head khác nhau

| Backend | Layout head | Box | Class | NMS |
|---|---|---|---|---|
| `ultralytics` | `(B, 4+nc, A)` | pixel canvas | sigmoid / anchor | **TV5 tự chạy** |
| `rtdetr` | `(B, Q=300, 4)` + `(B, Q, nc)` | **chuẩn hoá** `cx,cy,w,h` | **logit** | không (NMS-free) |
| `mock` | — | pixel canvas | vector giả | không |

**Hệ quả bắt buộc của layout RT-DETR:**
- tiền xử lý phải là **kéo căng** (`scale_fill=True`), không letterbox — đúng theo cách
  RT-DETR được huấn luyện;
- box chuẩn hoá phải nhân lại theo kích thước ảnh gốc:
  \(x_1 = (c_x - w/2)\cdot W\), \(y_1 = (c_y - h/2)\cdot H\);
- logit phải đi qua **sigmoid** trước khi chiếu lên taxonomy;
- phép chiếu COCO→taxonomy được viết lại bằng **numpy** (`_project_numpy`) vì ONNX
  dùng phần lớn thời gian trong graph ⇒ numpy nhanh hơn torch ~10× ở cỡ dữ liệu này.

#### Export ONNX raw-decoder

`scripts/export_rtdetr_onnx.py` bọc `model.model` bằng một module trả **2 output thô**:

```
dec_bboxes (B, 300, 4)      # cx, cy, w, h chuẩn hoá
dec_scores (B, 300, 80)     # logit COCO
```

> Export ONNX chuẩn của Ultralytics chỉ trả kết quả **sau NMS** ⇒ mất vector xác suất ⇒
> T1 không dùng được. Đây là lý do có script riêng.

Đo trên CPU: `.pt` ≈ **1,19 img/s** → `.onnx` ≈ **1,63–2,32 img/s**.

#### `build_detector(spec, root, n_classes)`
- `spec.framework == "mock"` ⇒ `MockDetector` (seed derive từ `model_id` bằng `zlib.crc32` ⇒ **hai model mock khác seed ⇒ khác nhau**, để tín hiệu disagreement được test thật).
- `spec.framework in ("rtdetr", "ultralytics_rtdetr")` ⇒ `RTDETRDetector` (chọn `.pt`/`.onnx` theo đuôi file).
- ngược lại ⇒ `UltralyticsDetector`; thiếu file `.pt` ⇒ raise `FileNotFoundError` với hướng dẫn dùng `mode=mock`.

#### Phép chiếu taxonomy — lớp ngoài taxonomy bị loại

`UltralyticsDetector._map_class()` trả **`-1`** cho mọi lớp không có trong `class_map`
⇒ lớp đó **không** được giữ lại trong kết quả.

> **Đây là sửa lỗi quan trọng (2026-12-07).** Bản cũ fallback về `class_id` gốc.
> Vì id COCO trùng id taxonomy M50, `bicycle`(1) bị đọc thành `bus`(1),
> `motorcycle`(3) thành `traffic sign`(3), `airplane`(4) thành `traffic light`(4).
> Đo trên `val` (có GT): `traffic sign` lệch **−81 pp**, `traffic light` **−56 pp**.
> Bất biến được ghim bằng `tests/test_module5.py::TestTaxonomyMapping`.

### 5.2 `scoring/signals.py` — 6 tín hiệu

| ID | Tín hiệu | Hàm | Công thức |
|---|---|---|---|
| T1 | uncertainty | `compute_uncertainty` | `margin = 1-(p1-p2)`; `entropy = -Σp log p`; `leastconf = 1-p_max`. Gộp box→ảnh bằng `max`\|`sum`\|`mean`. |
| T2 | disagreement | `compute_disagreement` | Hungarian matching trên IoU, phạt sai class. Trả `n_missed`, `n_class_mismatch`, `1-mean_IoU`. |
| T3 | small object | `compute_small_object` | `n_small`, `small_ratio`, `min_box_area_px` |
| T4 | rare class | `compute_rare_class` | tổng trọng số class hiếm trong box dự đoán |
| T5 | context | `compute_context` | night / rainy / snowy / foggy / tunnel |
| T6 | diversity | `compute_diversity` | độ hiếm của lát metadata (`scene\|timeofday\|weather`) |

Hàm điều phối:

| Hàm | Chức năng |
|---|---|
| `compute_signals(...) -> dict[str, ScoreSignals]` | Tính mọi tín hiệu thô cho mọi ảnh + `reason` đọc được. |
| `normalise_ranks(signals, keys)` | Chuẩn hoá **theo rank** về [0,1] ⇒ trọng số có nghĩa, robust với over-confidence. |
| `aggregate_scores(signals, weights) -> dict[str, float]` | Tổng có trọng số, chuẩn hoá về [0,1]. |

### 5.3 `scoring/selectors.py` — chọn

| Hàm | Chức năng |
|---|---|
| `apply_guardrails` | drop ảnh rỗng / model chết; flag `needs_senior_review` khi `small_ratio` cao. |
| `apply_quota` | reserve slot cho class hiếm & ngữ cảnh khó; đặt trần cho ngữ cảnh nhiễu (`context_max`). |
| `expand_groups` | **Đóng** selection theo `group_id` — điều kiện pass/fail của script 04. |
| `select_batch` | pipeline đầy đủ: guardrail → quota → rank&cut → group closure → re-check. |
| `check_quotas` | kiểm tra quota **sau** khi cắt. |

**Thứ tự bắt buộc**: `guardrail → quota → rank&cut → group closure → re-check`.
Làm ngược (expand trước, quota sau) sẽ vượt K hoặc lệch quota. Ảnh thêm do group expansion được ghi riêng trong `run_meta.json` (`n_group_expanded`).

### 5.4 `parallel_scoring.py` — chấm điểm đa tiến trình

| Hàm | Chức năng |
|---|---|
| `default_worker_count()` | Số worker khi `runtime.workers = 0`: mỗi lõi **vật lý**, tối đa 4. |
| `available_memory_mb()` | RAM còn trống (MB), `-1` nếu không đọc được (`psutil` thiếu). |
| `budget_worker_count(workers, phase)` | Giảm số worker cho vừa ngân sách RAM. **Không** bao giờ về 0. |
| `score_pool(...)` | Chấm cả pool, 2 giai đoạn (xem bên dưới). |
| `_run_phase(...)` | Chạy 1 giai đoạn với 1 hoặc N tiến trình. |

**Hai giai đoạn**

```
giai đoạn 1: model chính (YOLO26n)   -> workers tiến trình (mặc định 4)
             chỉ nạp detector chính
giai đoạn 2: model thứ hai (RT-DETR) -> secondary_workers tiến trình (mặc định 1)
             đọc lại dự đoán giai đoạn 1 TỪ CACHE -> không chạy lại model chính
```

Giai đoạn 2 **phải** nạp cả detector chính: `predict_batch` đọc cache và trả về
dự đoán đã lưu mà **không** chạy forward pass. Nhờ vậy tín hiệu disagreement (T2)
được tính trên đúng dự đoán của giai đoạn 1, và model chính không bị chạy 2 lần.

**Bất biến**: kết quả **không** phụ thuộc số worker, số chunk, hay số tiến trình
mà ngân sách RAM đã giảm. Lý do: mỗi ảnh được chấm độc lập, chuẩn hoá rank áp
dụng sau trên tập tín hiệu đã gộp, và thứ tự chunk được khôi phục trước khi gộp.

### 5.5 `pipeline.py` — `run_round(config, request) -> RunResult`

Đây là orchestrator, gần như không thay đổi:

```
load_pool (TẦNG 2)
  → inference primary (+ secondary nếu có)
  → compute_signals → normalise_ranks → aggregate_scores
  → select_batch
  → selection_is_valid  (contract TV1)
  → check_quotas
  → ghi artefacts
  → RunResult
```

#### Xử lý khi model thứ hai không dùng được

Trong `_stream_round()`:

| Tình huống | Hành động |
|---|---|
| Model thứ hai nạp lỗi (`FileNotFoundError` / `RuntimeError`) | warning `"secondary model unavailable (...)"`; **trọng số `disagreement` → 0**; vòng vẫn chạy bằng T1/T3/T4/T5/T6 |
| Model thứ hai bị tắt (`enabled: false`) | `disagreement` → 0, không có warning |
| Model **chính** lỗi | `raise ValueError` ⇒ vòng fail (đúng: không có model thính thì không chấm được pool) |

#### Kiểm tra quota sau khi cắt

`check_quotas()` chạy **sau** khi cắt. Nếu quota class không đạt (ví dụ `traffic sign`
khi dùng COCO pretrained — xem SPEC-input §4.6), TV5 ghi **warning**:

```
quota not fully satisfied: class quota 'traffic sign': 65/140 images (target 20%)
```

Đây là hành vi **đúng**: quota là heuristic, không đạt được thì phải báo cáo chứ
không được im lặng.

### 5.6 `artifacts.py` & `reporting.py`
- `write_selection` → `selected_images.csv` (đúng format script 04).
- `build_score_rows` / `write_scores` → `scores.csv` (39 cột).
- `write_rankings` → `rankings/full.csv` (projection 5 cột).
- `write_meta` → `run_meta.json` (provenance).
- `build_report` → `mining_report.md` (9 mục, có giải trình top-5).

---

## 6. Script điều khiển

| Script | Lệnh | Vai trò |
|---|---|---|
| `run_module5.py` | `python TV5_ActiveLearning/scripts/run_module5.py --dataset bdd100k_v1 --round 2 --budget-k 2000` | Entrypoint CLI. Đây là script mà pipeline/app gọi. |
| `simulate_pipeline_call.py` | `python TV5_ActiveLearning/scripts/simulate_pipeline_call.py --dataset mock_v1 --mode mock` | **Mô phỏng lệnh gọi** của pipeline/app: dựng payload JSON → ghi ra `TV5_ActiveLearning_TMP/outputs/pipeline_request.json` → gọi Pillar 0 y hệt. |
| `validate_selection.py` | `python ... --selected TV5_ActiveLearning_TMP/outputs/round_1/selected_images.csv` | Kiểm tra selection khớp contract `04_update_al_round.py`. |
| `calibration_report.py` | `python ... --dataset bdd100k_v1` | Kiểm chứng ranking trên `val` (Spearman score↔error). |
| `export_rtdetr_onnx.py` | `python TV5_ActiveLearning/scripts/export_rtdetr_onnx.py` | Export RT-DETR thành ONNX với **output thô** (`dec_bboxes`/`dec_scores`) để giữ vector xác suất. Chỉ cần chạy 1 lần cho mỗi checkpoint. |

### Payload mà pipeline/app sẽ gửi

```json
{
  "dataset_id": "bdd100k_v1",
  "round": 2,
  "budget_k": 2000,
  "seed": 42,
  "models": {
    "primary":   {"path": "artifacts/models/round_1/best.pt", "id": "yolo26n-bdd100k-r1"},
    "secondary": {"path": "artifacts/models/round_1/rtdetr_best.pt"}
  },
  "pipeline": {"current_round": 2, "previous_round": 1}
}
```

Trường nào không có ⇒ lấy từ `configs/active_learning.yaml`.

> **Lưu ý về `models.secondary`.** Khối `models` trong payload **không** map thẳng vào
> `ALRequest`: `run_module5.py` gom lại thành `primary_model` / `secondary_model`.
> `framework` và `class_map` **không** đi qua payload ⇒ lấy từ YAML. Nếu muốn đổi
> backend (vd `rtdetr`) thì phải sửa YAML hoặc gọi `load_al_config(..., overrides=...)`.

---

## 7. Cấu hình

### `configs/datasets.yaml`
Khai báo bộ dữ liệu: `adapter`, `root`, `pool_split`, `manifest`, cột khóa, `context_columns`, `eval_split`, `image_size`, `small_area_px`, `exclude_splits`.
**Thêm bộ mới = thêm 1 entry, không sửa code.**

### `configs/active_learning.yaml`
- `models.primary` / `models.secondary` — checkpoint, `imgsz`, `conf_thresh`, `iou_thresh`, `device`, `class_map`.
- `budget.k`, `budget.control_random`.
- `scoring.weights` (6 trọng số), `scoring.aggregation`, `scoring.box_measure`, `scoring.rare_classes`, `scoring.hard_contexts`.
- `guardrails.*` — `min_predictions`, `no_signal_conf`, `unlearnable_small_ratio`.
- `quotas.classes` / `quotas.context` / `quotas.context_max`.
- `diversity.mode`, `diversity.max_per_stratum`.
- `output.dir`, `work_dir`.
- `runtime.*` — cấu hình thực thi (xem bảng dưới).

#### Khối `runtime`

| Khoá | Mặc định | Ý nghĩa |
|---|---|---|
| `workers` | `0` | Số tiến trình worker cho **model chính**. `0` = auto (mỗi lõi vật lý, tối đa 4). |
| `secondary_workers` | `1` | Số tiến trình cho **model thứ hai**. Giữ `1`: RT-DETR-ONNX không scale (mỗi tiến trình tự mở thread pool riêng). |
| `chunk_size` | `64` | Số ảnh giao cho 1 worker. Giới hạn RAM của worker (giảm từ 250 → 64 sau sự cố treo máy). |
| `strategy` | `parallel` | `parallel` = 2 model chấm cả pool; `two_tier` = model thứ hai chỉ chấm `tier2_top_m` ảnh đầu bảng xếp hạng. |
| `tier2_top_m` | `20000` | Độ dài short list của chiến lược `two_tier`. |

Ngoài ra còn có **ngân sách bộ nhớ** tự động (`budget_worker_count`): nếu RAM
khả dụng không đủ cho số worker yêu cầu, số worker bị giảm xuống (tối thiểu 1)
và một dòng cảnh báo được in ra. Vì kết quả **không** phụ thuộc số worker, việc
giảm worker chỉ tốn thời gian chứ không mất tính đúng đắn.

**Không có giá trị mặc định ẩn trong code cho tham số quyết định kết quả.**

---

## 8. Kiểm thử

```bash
python -m unittest discover -s TV5_ActiveLearning/tests -t . -v     # 41 test
python -m pytest TV5_ActiveLearning/tests -q                        # 41 test
python TV5_ActiveLearning/scripts/simulate_pipeline_call.py --dataset mock_v1 --mode mock
python TV5_ActiveLearning/scripts/validate_selection.py --dataset mock_v1 --mode mock --selected TV5_ActiveLearning_TMP/outputs/round_1/selected_images.csv
python TV5_ActiveLearning/scripts/calibration_report.py --dataset mock_v1 --mode mock
```

| Nhóm test | Nội dung |
|---|---|
| `TestUncertainty` | margin/entropy đúng số học; 3 chế độ gộp; ảnh rỗng = 0 |
| `TestDisagreement` | 2 model giống nhau / lệch class / thiếu box / không có model thứ hai / deficit IoU phải nằm trong giá trị |
| `TestGuardrails` | drop ảnh rỗng, drop model chết, flag ảnh toàn box nhỏ |
| `TestGroupExpansion` | đóng nhóm; idempotent |
| `TestSelectionContract` | selection phải trọn nhóm; thứ tự deterministic |
| `TestRankNormalisation` | rank trải 0..1 |
| `TestSelectionContractWithTv1` | `canonical_image_ids` khớp `selected_names()` của TV1 |
| `TestEndToEnd` | chạy trọn pipeline mock → 3 file bắt buộc + selection trọn nhóm + `scores.csv` tự tái tạo được score |
| `TestMockFidelityToTV1` | hash/group_id/split.json của mock khớp công thức TV1 |
| `TestArchitectureInvariants` | pre-label **không** được đọc; round 0 bị từ chối; round 1 dùng checkpoint TV4 |
| **`TestTaxonomyMapping`** | *(mới 2026-12-07)* lớp COCO ngoài taxonomy bị loại (`-1`); khoá tên/khoá số; identity khi không có map |
| **`TestParallelScoring`** | *(mới 2026-12-08)* số worker / chunk size **không** ảnh hưởng kết quả; ngân sách RAM giảm số worker nhưng **không** về 0; mỗi worker chỉ nạp detector của giai đoạn đó |

---

## 9. Vận hành thật với BDD100K

### 9.1 Production (dataset do TV1 quản lý)

```bash
# 1) lấy dữ liệu + model vòng trước
dvc pull -r base_storage dataset/pool.dvc -j 2
dvc pull -r team_storage dataset/metadata.dvc artifacts/models/round_0.dvc -j 2

# 2) chạy (không dùng mock)
python TV5_ActiveLearning/scripts/run_module5.py \
    --config TV5_ActiveLearning/configs/active_learning.yaml \
    --dataset bdd100k_v1 --round 1 --budget-k 2000 \
    --output-dir TV5_ActiveLearning_TMP/outputs/round_1

# 3) kiểm tra contract trước khi gửi TV1
python TV5_ActiveLearning/scripts/validate_selection.py \
    --dataset bdd100k_v1 \
    --selected TV5_ActiveLearning_TMP/outputs/round_1/selected_images.csv

# 4) bàn giao (artefact là DATA: phát hành qua DVC, không commit trực tiếp)
dvc add TV5_ActiveLearning_TMP/outputs/round_1
dvc push -r team_storage TV5_ActiveLearning_TMP/outputs/round_1.dvc -j 2
git add TV5_ActiveLearning_TMP/outputs/round_1.dvc TV5_ActiveLearning_TMP/outputs/.gitignore
python scripts/preflight_dvc.py --staged
git commit -m "active-learning: round 1 hard-case selection"
```

> **Lưu ý.** Với BDD100K thật, `models.primary.path` phải trỏ tới checkpoint thật của TV4
> (`artifacts/models/round_0/best.pt`). Nếu chưa có, chạy `mode=mock` chỉ để kiểm tra code,
> **không** được dùng kết quả mock để giao cho TV1.

### 9.2 Thực nghiệm trên `bdd100k_3000` (đã chạy 2026-12-07)

```bash
# cấu hình riêng cho vòng thực nghiệm
python TV5_ActiveLearning/scripts/run_module5.py \
    --config TV5_ActiveLearning/configs/active_learning_bdd100k_extracted.yaml \
    --dataset-id bdd100k_3000 --round 1
```

| Thông số | Giá trị |
|---|---|
| Model chính | `yolo26n.pt` (COCO pretrained, `framework: ultralytics`) |
| Model thứ hai | `rtdetr-l-raw.onnx` (`framework: rtdetr`) |
| Pool | 2.091 ảnh · K = 700 |
| Thời gian (bản tuần tự, 2026-12-07) | 1.554 s (≈ 26 phút, CPU 4 lõi) |
| Thời gian (bản đa tiến trình, 2026-12-08) | xem §9.4 |
| Kết quả | 700 ảnh chọn · 684 ảnh có disagreement > 0 |
| Warning | quota `traffic sign` 65/140 (giới hạn tập nhãn COCO — SPEC-input §4.6) |

Artefact: `TV5_ActiveLearning_TMP/outputs/bdd100k_3000_r1/`
(`selected_images.csv`, `scores.csv`, `mining_report.md`, `run_meta.json`,
`run_result.json`, `rankings/full.csv`).

> **Khác biệt quan trọng với production.** Vòng thực nghiệm dùng **checkpoint COCO
> pretrained**, không phải checkpoint TV4 — vì TV4 chưa có checkpoint trong repo.
> Điều đó làm `traffic sign` không đạt được quota (§4.6). Ở production, TV5 luôn
> dùng checkpoint TV4 (đã huấn luyện trên taxonomy M50) nên giới hạn này không còn.

### 9.4 Vòng đa tiến trình (2026-12-08) — sau sự cố treo máy

Lần chạy đầu tiên với 4 worker đã làm máy **treo**. Sau khi sửa (tắt ONNX
memory arena, mỗi worker chỉ nạp detector của giai đoạn đó, thêm ngân sách RAM):

```bash
python TV5_ActiveLearning/scripts/run_module5.py \
    --config TV5_ActiveLearning/configs/active_learning_bdd100k_extracted.yaml \
    --dataset-id bdd100k_3000 --round 1 --budget-k 700
```

| Giai đoạn | Cấu hình | Tốc độ | RSS |
|---|---|---|---|
| 1 — YOLO26n | 4 worker | **12 img/s** | 4 × ~250 MB |
| 2 — RT-DETR-l ONNX | 1 worker | 1 img/s | ~1.016 MB (1 tiến trình) |

> **Bộ nhớ là ràng buộc cứng.** Đo được: 1 tiến trình RT-DETR dùng **1.016 MB**
> (trước khi sửa: ~3 GB ⇒ 4 worker ⇒ ~12 GB ⇒ swap ⇒ treo máy).
> Ngân sách RAM tự động giảm số worker nếu máy không đủ dung lượng.

### 9.5 Cache dự đoán

`work_dir/cache/<model_id>/<image_id>.json` lưu box + vector xác suất của từng ảnh.
Nhờ đó, đổi trọng số hay đổi quota thì **chấm lại** pool gần như tức thì, không phải
chạy lại inference. Cache **không** commit.
