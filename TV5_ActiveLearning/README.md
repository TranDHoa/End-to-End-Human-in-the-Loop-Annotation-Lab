# TV5 — Module 5: Active Learning / Hard Case Mining

> **Cập nhật 2026-12-08:** chấm điểm chạy **đa tiến trình** và được giới hạn bộ nhớ
> (sự cố máy treo do ONNX memory arena — xem `docs/TV5-SPEC-flow.md` §0.1). 41 test.
>
> **Cập nhật 2026-12-07:** tài liệu đã đồng bộ với code sau vòng thực nghiệm
> BDD100K 3.000 ảnh (backend RT-DETR + ONNX raw-decoder, sửa phép chiếu taxonomy,
> 32 test). Xem `docs/TV5-SPEC-flow.md` §0.1 để biết chi tiết thay đổi.

Chọn ảnh pool nào để con người gán nhãn tiếp theo, nhằm tối đa hoá giá trị học được
từ mỗi ảnh — thay vì gán ngẫu nhiên.

Module này chạy **cuối mỗi vòng**, **sau khi TV4 huấn luyện xong mô hình**, và
**trước khi** TV1 release batch để TV2/TV3 xử lý.

Một vòng của M50 đi như sau:

```
TV1 tách dữ liệu -> TV2 pre-label -> TV3 người rà soát -> TV4 huấn luyện
                                                        │
                                                        ▼
                        TV5: lấy mô hình đó chấm điểm toàn bộ pool,
                             tìm hard case, đưa thành vòng mới
```

Kể cả vòng đầu tiên cũng đúng như vậy: TV4 vẫn huấn luyện và cho ra mô hình,
TV5 vẫn lấy mô hình đó để chấm điểm pool.

---

## Cấu trúc (4 tầng)

| Tầng | Thư mục | Trách nhiệm |
|---|---|---|
| **0** | `pillar_0_entrypoint/` | Nhận lệnh chạy từ pipeline/app. Public API duy nhất. |
| **1** | `pillar_1_input_factory/` | Tạo input giả lập (test double) khi mục 1–4 chưa xong. |
| **2** | `pillar_2_input_loader/` | Đọc & chuẩn hoá input; nơi duy nhất hiểu định dạng upstream. |
| **3** | `pillar_3_core/` | Lõi: inference → scoring → selection → artefacts. |

`shared/` chứa kiểu dữ liệu và helper dùng chung.

### Source vs Runtime — cái gì được commit

```
End-to-End-Human-in-the-Loop-Annotation-Lab/
├── TV5_ActiveLearning/          ← SOURCE, được commit
│   ├── configs/  shared/  pillar_0..3/  scripts/  docs/  tests/
└── TV5_ActiveLearning_TMP/      ← RUNTIME, KHÔNG commit (có .gitignore riêng)
    ├── outputs/round_N/         ← artefact của vòng chạy
    └── work/                    ← dataset giả, cache
```

> **Nguyên tắc:** `TV5_ActiveLearning/` chỉ chứa **code**. Mọi thứ sinh ra khi
> chạy đều nằm ở `TV5_ActiveLearning_TMP/`, thư mục này có `.gitignore` chặn
> toàn bộ nội dung nên `git status` luôn sạch. Với dữ liệu production, artefact
> được phát hành qua DVC (chỉ file `.dvc` pointer được commit).

Mọi đường dẫn tương đối trong YAML được phân giải theo **project root** (thư mục
cha của `TV5_ActiveLearning/`), nên TV5 chạy được từ bất kỳ thư mục làm việc nào.

---

## Chạy thử ngay (không cần dataset, không cần GPU)

```bash
python TV5_ActiveLearning/scripts/simulate_pipeline_call.py --dataset mock_v1 --mode mock
```

Script này **mô phỏng lệnh gọi** của pipeline/app: dựng payload JSON → ghi ra
`TV5_ActiveLearning_TMP/outputs/pipeline_request.json` → gọi Pillar 0 đúng như
app sẽ gọi. Tầng 1 sinh dataset giả lập, tầng 3 chạy thật, và bạn có đủ 3 file
output.

Replay lại đúng payload đó:

```bash
python TV5_ActiveLearning/scripts/run_module5.py \
    --payload TV5_ActiveLearning_TMP/outputs/pipeline_request.json
```

---

## Chạy thật với BDD100K

### Production (dataset do TV1 quản lý)

```bash
dvc pull -r base_storage dataset/pool.dvc -j 2
dvc pull -r team_storage dataset/metadata.dvc artifacts/models/round_0.dvc -j 2

python TV5_ActiveLearning/scripts/run_module5.py \
    --dataset bdd100k_v1 --round 1 --budget-k 2000 \
    --output-dir TV5_ActiveLearning_TMP/outputs/round_1

python TV5_ActiveLearning/scripts/validate_selection.py \
    --dataset bdd100k_v1 \
    --selected TV5_ActiveLearning_TMP/outputs/round_1/selected_images.csv
```

Kết quả nằm trong `TV5_ActiveLearning_TMP/outputs/round_1/`:

| File | Vai trò |
|---|---|
| `selected_images.csv` | Bàn giao cho TV1 (`scripts/04_update_al_round.py`) |
| `scores.csv` | Điểm + lý do của **mọi** ảnh pool (39 cột) |
| `mining_report.md` | Giải trình phương pháp + lý do top-5 |
| `run_meta.json` | Provenance đầy đủ |

### Thực nghiệm trên `bdd100k_3000` (đã chạy 2026-12-07)

```bash
python TV5_ActiveLearning/scripts/run_module5.py \
    --config TV5_ActiveLearning/configs/active_learning_bdd100k_extracted.yaml \
    --dataset-id bdd100k_3000 --round 1
```

3.000 ảnh (pool 2.091 · val 451 · test 317 · train_seed 141) lấy từ archive
BDD100K đã giải nén, cân bằng class theo pre-label YOLO26n **đã hiệu chỉnh**.
Hai model: **YOLO26n** (chính) + **RT-DETR-L ONNX** (đối chiếu T2).
Kết quả: 700 hard-case trong 1.554 s, warning duy nhất là quota `traffic sign`
— do COCO pretrained không có lớp này (xem SPEC-input §4.6).

### Backend RT-DETR

RT-DETR có layout head khác YOLO (query set + logit, không NMS) nên cần backend
riêng. Export ONNX chuẩn **mất vector xác suất** ⇒ cần graph raw-decoder:

```bash
python TV5_ActiveLearning/scripts/export_rtdetr_onnx.py
```

Đo trên CPU: `.pt` ≈ 1,19 img/s → `.onnx` ≈ 1,63–2,32 img/s.

---

## Gọi từ code (pipeline / app)

```python
from TV5_ActiveLearning.pillar_0_entrypoint import run_from_payload

result = run_from_payload({
    "dataset_id": "bdd100k_v1",
    "round": 2,
    "budget_k": 2000,
    "models": {"primary": {"path": "artifacts/models/round_1/best.pt"}},
})
if not result.ok:
    raise RuntimeError(result.errors)
print(result.selected_count, result.selected_file)
```

Chỉ `dataset_id` là bắt buộc; mọi thứ khác lấy từ `configs/active_learning.yaml`.

---

## Thuật toán (ngắn)

```
guardrail → quota → rank & cut → đóng nhóm rò rỉ → kiểm tra lại
```

6 tín hiệu, mỗi tín hiệu độc lập và đều ghi lý do:

| Tín hiệu | Nội dung |
|---|---|
| T1 `uncertainty` | margin `1-(p1-p2)` (mặc định), entropy, least-confidence |
| T2 `disagreement` | khác biệt giữa 2 detector (Hungarian trên IoU) |
| T3 `small_object` | rủi ro vật thể không thể học |
| T4 `rare_class` | class hiếm trong pool |
| T5 `context` | night / mưa / tuyết / sương mù |
| T6 `diversity` | độ hiếm của lát metadata |

Điểm tổng hợp = tổng có trọng số của các tín hiệu đã **chuẩn hoá theo rank**
(robust với detector over-confidence). Mặc định gộp box→ảnh bằng `max`.

> **Vì sao phải tự forward + tự NMS?** `ultralytics.predict()` chỉ trả xác suất của
> class được chọn ⇒ **không tính được margin/entropy**. Xem `pillar_3_core/inference/ultralytics_det.py`.

> **Phép chiếu taxonomy phải loại lớp ngoài taxonomy.** Nếu fallback về `class_id`
> gốc, các id COCO trùng id taxonomy sẽ làm hỏng kết quả (`bicycle` → `bus`,
> `motorcycle` → `traffic sign`, `airplane` → `traffic light`); đo được lệch tới
> **81 pp** ở `traffic sign`. Xem `ultralytics_det.py::_map_class` và test
> `TestTaxonomyMapping`.

---

## Hiệu năng & bộ nhớ

Chấm điểm chạy **đa tiến trình** (`pillar_3_core/parallel_scoring.py`): pool được
chia chunk cho N worker, mỗi worker nạp detector một lần rồi xử lý chunk.

**Bộ nhớ là ràng buộc cứng, không phải tuỳ chọn.** Lần chạy trước đã làm máy
16 GB **treo**. Nguyên nhân: *memory arena* của ONNX Runtime giữ buffer lớn nhất
từng cấp phát và **không bao giờ trả lại cho OS**.

| | Batch 16 | Tốc độ |
|---|---|---|
| Arena **bật** (mặc định ONNX) | **2.975 MB** RSS | 0,69 img/s |
| Arena **tắt** (bản hiện tại) | **253 MB** RSS | **1,11 img/s** |

Ba biện pháp trong code:

1. **Tắt ONNX memory arena** ⇒ RAM giảm **12×**, nhanh hơn **60 %**.
2. **Mỗi worker chỉ nạp detector của giai đoạn đó** ⇒ giai đoạn YOLO không tốn
   ~250 MB × số worker cho session RT-DETR.
3. **Ngân sách bộ nhớ tự động** (`budget_worker_count`): số worker bị giảm khi
   RAM khả dụng không đủ. Kết quả **không** phụ thuộc số worker nên không mất
   tính đúng đắn.

Cấu hình liên quan trong `configs/active_learning.yaml`:

```yaml
runtime:
  workers: 0            # 0 = auto (mỗi lõi vật lý, tối đa 4)
  secondary_workers: 1  # RT-DETR-ONNX không scale đa tiến trình
  chunk_size: 64        # ảnh / chunk (giới hạn RAM của worker)
```

> **Vì sao RT-DETR không scale đa tiến trình?** ONNX Runtime mở thread pool riêng
> trong *mỗi* tiến trình ⇒ 4 tiến trình × 4 luồng tranh chấp trên 4 lõi ⇒ tổng
> throughput **giảm** (1,82 → 1,31 img/s). Vì vậy model thứ hai chạy 1 tiến trình.

---

## Kiểm thử

```bash
python -m unittest discover -s TV5_ActiveLearning/tests -t . -v     # 41 test
python -m pytest TV5_ActiveLearning/tests -q                        # 41 test
```

---

## Tài liệu

| Tài liệu | Nội dung |
|---|---|
| [`docs/TV5-SPEC-flow.md`](docs/TV5-SPEC-flow.md) | Đặc tả luồng chạy: file nào, hàm nào, tính năng gì |
| [`docs/TV5-SPEC-input.md`](docs/TV5-SPEC-input.md) | Đặc tả INPUT (3 cấp: lệnh gọi / cấu hình / dữ liệu) |
| [`docs/TV5-SPEC-output.md`](docs/TV5-SPEC-output.md) | Đặc tả OUTPUT (3 cấp: trả về / file / bàn giao) |
| [`docs/TV5-Active-Learning-kien-truc.html`](docs/TV5-Active-Learning-kien-truc.html) | Đặc tả kiến trúc & thuật toán đầy đủ |
| [`docs/TV5-HardCase-Formula.html`](docs/TV5-HardCase-Formula.html) | Chấm điểm pool & công thức tìm hard case (số liệu từ lần chạy thật trên 74.860 ảnh) |
| [`docs/TV5-SPEC-input.md`](docs/TV5-SPEC-input.md) §4.6 | **Giới hạn tập nhãn COCO trên BDD100K** (recall từng class, vì sao `traffic sign` không cân bằng được) |

---

## Ranh giới trách nhiệm

**TV5 làm:** chọn ảnh, chấm điểm, xuất batch + lý do, kiểm chứng ranking trên `val`.

**TV5 không làm:** gán nhãn, sửa manifest, sửa `split.json`, train model, đo mAP,
đọc `dataset/gt_labels/`, dùng `test` để chọn ảnh.

---

## Cấu hình

| File | Nội dung |
|---|---|
| `configs/datasets.yaml` | Đăng ký bộ dữ liệu. **Thêm bộ mới = thêm 1 entry, không sửa code.** |
| `configs/active_learning.yaml` | Tham số thuật toán cho vòng hiện tại (production). |
| `configs/active_learning_bdd100k_extracted.yaml` | Tham số cho vòng thực nghiệm `bdd100k_3000`. |

Không có giá trị mặc định ẩn trong code cho tham số quyết định kết quả.

### `class_map` — khoá theo tên

`class_map` ánh xạ class của model → id taxonomy M50. **Khoá theo tên** là cách
khuyến nghị; khoá số (`"2": 0`) chỉ dùng khi checkpoint không có tên đọc được:

```yaml
class_map:
  car: 0
  bus: 1
  truck: 2
  traffic sign: 3
  traffic light: 4
  pedestrian: 5
  person: 5        # COCO "person" -> M50 "pedestrian"
  stop sign: 3     # COCO "stop sign" -> M50 "traffic sign"
```

Lớp **không** có trong `class_map` sẽ bị **loại bỏ** khỏi kết quả — không phải giữ
lại id gốc (xem ghi chú ở §Thuật toán).

### Các bộ dữ liệu đã đăng ký

| `id` | Mô tả |
|---|---|
| `bdd100k_v1` | Production — BDD100K do TV1 tách (74.860 pool). |
| `bdd100k_3000` | Thực nghiệm — 3.000 ảnh cân bằng từ archive đã giải nén. |
| `mock_v1` | Fixture offline cho test/demo. |
