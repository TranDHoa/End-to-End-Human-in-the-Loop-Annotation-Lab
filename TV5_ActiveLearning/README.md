# TV5 — Module 5: Active Learning / Hard Case Mining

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

---

## Kiểm thử

```bash
python -m unittest discover -s TV5_ActiveLearning/tests -t . -v     # 27 test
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
| `configs/active_learning.yaml` | Tham số thuật toán cho vòng hiện tại. |

Không có giá trị mặc định ẩn trong code cho tham số quyết định kết quả.
