# TV5 — Module 5: Đặc tả OUTPUT

> **Trạng thái tài liệu:** đồng bộ với code ngày **2026-12-08** (sau vòng thực nghiệm
> BDD100K 3.000 ảnh và bản sửa bộ nhớ cho chấm điểm đa tiến trình).

Tài liệu này đặc tả **mọi thứ Module 5 xuất ra**, ở ba cấp:

1. **Cấp trả về** — `RunResult` (tầng 0)
2. **Cấp file** — gói `TV5_ActiveLearning_TMP/outputs/round_N/` (tầng 3)
3. **Cấp bàn giao** — TV1 (`04_update_al_round.py`) và TV3 (QC)

Liên quan: [`TV5-SPEC-flow.md`](TV5-SPEC-flow.md) · [`TV5-SPEC-input.md`](TV5-SPEC-input.md)

---

## 1. Cấp trả về — `RunResult`

Định nghĩa tại `shared/types.py`. Đây là thứ pipeline/app nhận lại ngay sau khi gọi.

```python
@dataclass
class RunResult:
    ok: bool
    round: int
    dataset_id: str
    output_dir: str
    selected_count: int = 0
    selected_file: str | None = None     # TV5_ActiveLearning_TMP/outputs/.../selected_images.csv
    scores_file: str | None = None       # TV5_ActiveLearning_TMP/outputs/.../scores.csv
    report_file: str | None = None       # TV5_ActiveLearning_TMP/outputs/.../mining_report.md
    manifest_file: str | None = None     # TV5_ActiveLearning_TMP/outputs/.../run_meta.json
    stats: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
```

| Trường | Ý nghĩa |
|---|---|
| `ok` | `True` chỉ khi không có `errors`. App nên kiểm tra trường này. |
| `round`, `dataset_id` | Echo lại request để app đối chiếu. |
| `output_dir` | Thư mục chứa toàn bộ kết quả. |
| `selected_count` | Số ảnh được chọn (có thể > `budget_k` do group closure). |
| `selected_file` / `scores_file` / `report_file` / `manifest_file` | Đường dẫn 4 file chính. |
| `stats` | Provenance đầy đủ (xem §3.4). |
| `errors` | Lỗi chặn — batch **không** dùng được. |
| `warnings` | Cảnh báo — batch vẫn dùng được nhưng cần biết. |

Ngoài ra `run()` ghi thêm `run_result.json` vào `output_dir` (receipt cho app đọc lại sau).

---

## 2. Cây thư mục output

```
TV5_ActiveLearning_TMP/outputs/round_1/
├── selected_images.csv          # BẮT BUỘC — file bàn giao cho TV1
├── scores.csv                   # BẮT BUỘC — điểm của MỌI ảnh pool + lý do
├── mining_report.md             # BẮT BUỘC — giải trình phương pháp
├── run_meta.json                # provenance đầy đủ
├── run_result.json              # receipt cho pipeline/app
├── calibration.json             # (tuỳ chọn) kết quả kiểm chứng trên val
└── rankings/
    └── full.csv                 # (tuỳ chọn) xếp hạng đầy đủ, 5 cột
```

> **Quy tắc commit.** Toàn bộ cây `TV5_ActiveLearning_TMP/` là **runtime**:
> nó được sinh ra mỗi vòng chạy và **không** được commit. Thư mục đó có
> `.gitignore` riêng chặn mọi thứ bên trong, nên `git status` luôn sạch.
> Với bộ dữ liệu production, artefact được phát hành qua DVC (chỉ file
> `.dvc` pointer được commit).

### 2.1 Cây thực tế của vòng `bdd100k_3000_r1` (2026-12-07)

```
TV5_ActiveLearning_TMP/outputs/bdd100k_3000_r1/
├── selected_images.csv          # 700 dòng, 1 cột
├── scores.csv                   # 2.091 dòng, 39 cột
├── mining_report.md             # 8 mục (không có mục Errors ⇒ không có lỗi)
├── run_meta.json
├── run_result.json
├── rankings/full.csv            # 2.091 dòng, 5 cột
└── visuals/                     # (ngoài contract) ảnh chú thích cho quan sát
    └── rank001_....jpg          #   YOLO26n viền đậm, RT-DETR viền đứt
```

> **`visuals/` không phải artefact chính thức.** Nó là thư mục **quan sát** do
> script phụ trợ sinh ra, để con người đối chiếu trực tiếp pre-label của 2 model
> trên ảnh. Không có trong contract, không được TV1 đọc, không commit.

---

## 3. File bắt buộc

### 3.1 `selected_images.csv` — bàn giao cho TV1

**Đây là file quan trọng nhất.** `scripts/04_update_al_round.py` đọc nó qua
`selected_names()` và áp các ràng buộc sau (vi phạm ⇒ `ValueError` ⇒ release fail):

| Ràng buộc | Nguồn |
|---|---|
| Không rỗng | `if not names` |
| Không trùng lặp | `len(names) != len(set(names))` |
| Chỉ là **tên file trần** (không có `/` hay `\`) | `Path(n).name != n` |
| Kết thúc bằng `.jpg` | `not n.endswith('.jpg')` |
| Chuẩn hoá lowercase (`casefold`) | `v.strip().casefold()` |

**Schema:**

| Cột | Kiểu | Bắt buộc | Quy tắc |
|---|---|---|---|
| `image_id` | str | ✅ | tên file ảnh gốc, chữ thường, đuôi `.jpg`, không đường dẫn, unique |

Ví dụ:

```csv
image_id
0000f77c-6257be58.jpg
0000f77c-62c2a288.jpg
```

**Ngoài ra, TV5 tự đảm bảo (đã test):**

| # | Điều kiện | Nơi kiểm tra |
|---|---|---|
| C1 | `selected ⊆ {active_split=='pool' ∧ label_status=='unlabeled'}` | `selection_is_valid()` |
| C2 | Chọn **TRỌN** mọi ảnh còn khả dụng cùng `group_id` | `selection_is_valid()` + `expand_groups()` |
| C3 | Không image_id nào thuộc `test`/`val` | `load_pool()` V4 |

> **Ảnh thêm do group closure.** Batch có thể **vượt K** vì phải lấy trọn nhóm rò rỉ.
> Số ảnh thêm được ghi ở `run_meta.json: n_group_expanded` và trong `mining_report.md`.
> TV1 không có giới hạn cứng về K, nên đây là hành vi đúng, không phải lỗi.

### 3.2 `scores.csv` — điểm của **mọi** ảnh pool

Không chỉ ảnh được chọn. Lý do: (a) tái lập thứ hạng, (b) đo "model đòi ở chỗ mới" giữa các vòng,
(c) mỗi dòng đều có lý do đọc được ⇒ không phải "một con số vô danh".

**Schema — 39 cột, 6 nhóm:**

#### Nhóm định danh

| Cột | Nội dung |
|---|---|
| `image_id` | khóa chính, khớp manifest |
| `group_id` | nhóm rò rỉ |
| `scene`, `timeofday`, `weather` | metadata ngữ cảnh |

#### Nhóm T1 — uncertainty

| Cột | Nội dung |
|---|---|
| `unc_margin_max` | `max` margin trong ảnh — **tín hiệu chính** |
| `unc_margin_sum` | tổng margin các box (chẩn đoán mật độ) |
| `unc_margin_mean` | trung bình margin (tham chiếu) |
| `unc_entropy_max` | entropy lớp nhất (tham chiếu) |
| `unc_leastconf_max` | `1 - p_max` |
| `n_pred` | số box sau NMS (0 = ảnh không có tín hiệu) |
| `max_conf` | confidence cao nhất trong ảnh |

#### Nhóm T2 — disagreement

| Cột | Nội dung |
|---|---|
| `disagree_box` | số box của model A không khớp box nào của model B |
| `disagree_cls` | số box khớp vị trí nhưng **sai class** |
| `disagree_iou` | `1 - mean IoU` của các cặp khớp |
| `disagree_available` | 0/1 — **0 nghĩa là không có model thứ hai**, không phải "bằng 0" |

> **Ghi chú quan trọng về `disagree_available`.** Cột này phải là **0** khi model thứ hai
> không dùng được (checkpoint lỗi, `enabled: false`, hoặc không cấu hình) — khi đó
> TV5 **tắt** trọng số `disagreement` và báo warning. Nếu `disagree_available = 1` mà
> `disagree_box = 0` với `disagree_cls = 0`, đó là kết quả **thật**: hai model khớp
> nhau hoàn toàn.
>
> Trong vòng `bdd100k_3000_r1`: **684/700** ảnh được chọn có `disagree_box > 0`.

#### Nhóm T3 — vật thể nhỏ

| Cột | Nội dung |
|---|---|
| `n_small` | số box có diện tích < `small_area_px` |
| `small_ratio` | `n_small / n_pred` |
| `min_box_area_px` | diện tích box nhỏ nhất |

#### Nhóm T4 — class hiếm

| Cột | Nội dung |
|---|---|
| `classes_pred` | danh sách class id dự đoán (pipe-separated) |
| `n_rare_class` | số box thuộc class hiếm |
| `rare_weight` | trọng số class hiếm đã dùng để tính điểm |

#### Nhóm T5 — ngữ cảnh

| Cột | Nội dung |
|---|---|
| `context_hard` | 0/1 — thuộc lát ngữ cảnh khó |
| `context_score` | điểm ngữ cảnh đã chuẩn hoá |

#### Nhóm T6 — diversity

| Cột | Nội dung |
|---|---|
| `diversity` | độ hiếm của lát metadata |
| `stratum_size` | số ảnh trong lát đó |

#### Nhóm kết quả

| Cột | Nội dung |
|---|---|
| `score` | **điểm tổng hợp cuối cùng** (0–1) |
| `rank` | thứ hạng toàn pool (1 = cao nhất) |
| `selected` | 0/1 — có nằm trong batch vòng này không |
| `reason` | **chuỗi lý do đọc được** |

Ví dụ `reason`:

```
margin=0.910(n=4) | disagree=2miss,1cls | small=0.29 | rare=2 | ctx=1 | cls=pedestrian,bus
```

#### Nhóm provenance

| Cột | Nội dung |
|---|---|
| `model_id`, `model2_id` | model nào đã sinh điểm |
| `score_def_version` | phiên bản định nghĩa điểm (vd `al-score-v1.0`) |
| `config_sha256` | hash file cấu hình |
| `taxonomy_sha256` | hash file taxonomy |
| `seed`, `imgsz`, `conf_thresh`, `nms_iou` | tham số chạy |

> **Vì sao provenance nằm trong file, không nằm trong báo cáo.**
> Slide "Model Coupling" cảnh báo "annotated data often outlives models".
> Sau vài tháng, khi TV4 đổi `yolo26n → yolo26s`, không ai giải thích được vì sao ảnh đó được chọn.
> `score_def_version + model_id + config_sha256` là câu trả lời, và là điều kiện để **re-rank** batch cũ bằng model mới mà không cần gán lại.

### 3.3 `mining_report.md` — 9 mục

| # | Mục | Nội dung tối thiểu |
|---|---|---|
| 1 | **Method** | Bảng 6 tín hiệu + trọng số; box measure; chuỗi selection pipeline; guardrail & quota |
| 2 | **Round statistics** | pool / eligible / rejected / flagged / reserved / selected / group-expanded / overflow |
| 3 | **Why the top 5** | **BẮT BUỘC** — mỗi ảnh: score, uncertainty, disagreement, small objects, classes, context, lý do, guardrail |
| 4 | **Top 50** | bảng rank / image_id / score / margin / disagreement / small_ratio / classes / context |
| 5 | **Coverage** | phân bố class trong batch + phân bố timeofday |
| 6 | **Limitations and risks** | AL chỉ là giả thuyết; không có model thứ hai; model coupling; leakage hash không tuyệt đối; quota là heuristic |
| 7 | **Reproduction** | lệnh chạy lại, config digest, score_def_version |
| 8 | **Warnings** | (nếu có) |
| 9 | **Errors** | (nếu có) |

> **Mục 8 và 9 chỉ xuất hiện khi có nội dung.** Vòng sạch sẽ có **8 mục** (không có
> mục 9). Vòng `bdd100k_3000_r1` có mục 8 với 1 warning về quota `traffic sign`.

Mẫu mục 3:

```markdown
### #1 - 0000f77c-6257be58.jpg
- **Score**: 0.8734 (rank 1 of 2000)
- **Uncertainty**: max margin 0.910 (top-1 vs top-2 class), 4 predicted boxes, max confidence 0.610
- **Model disagreement**: 2 unmatched box(es), 1 class mismatch(es), IoU deficit 0.240
- **Small objects**: 2 box(es) below 32px (ratio 0.29)
- **Classes predicted**: pedestrian, bus
- **Context**: city street / night / rainy
- **Why it is a hard case**: margin=0.910(n=4) | disagree=2miss,1cls | small=0.29 | rare=2 | ctx=1 | cls=pedestrian,bus
- **Guardrail**: pass
```

### 3.4 `run_meta.json` — provenance

```json
{
  "run_id": "bdd100k_r1",
  "dataset_id": "bdd100k_v1",
  "round": 1,
  "score_def_version": "al-score-v1.0",
  "seed": 42,
  "config_sha256": "…",
  "taxonomy_sha256": "…",
  "models": {
    "primary":   {"id": "yolo26n-bdd100k-r0", "path": "artifacts/models/round_0/best.pt"},
    "secondary": {"id": "rtdetr-bdd100k-r0", "path": "artifacts/models/round_0/rtdetr_best.pt"}
  },
  "primary_model": "yolo26n-bdd100k-r0",
  "primary_model_path": "artifacts/models/round_0/best.pt",
  "secondary_model": "rtdetr-bdd100k-r0",
  "budget_k": 2000,
  "n_pool_candidates": 74860,
  "n_scored": 74860,
  "n_selected": 2000,
  "n_group_expanded": 37,
  "n_eligible": 71034,
  "n_rejected": 3826,
  "n_flagged": 51,
  "n_reserved": 640,
  "overflow_vs_budget": 0,
  "scoring_weights": {"uncertainty": 0.35, "disagreement": 0.3, "small_object": 0.15,
                      "rare_class": 0.1, "context": 0.05, "diversity": 0.05},
  "scoring": {"aggregation": "max", "box_measure": "margin", "normalise": "rank",
              "rare_classes": ["bus", "truck", "pedestrian"], "hard_contexts": [...],
              "small_area_px": 32},
  "runtime_sec": 4213.7,
  "runtime": {"strategy": "parallel", "workers": 4, "secondary_workers": 1,
              "chunk_size": 64, "tier2_top_m": null},
  "dataset_info": {"adapter": "manifest_csv", "base_total": 79860, "rounds": 1, "audit_status": "PASS"},
  "selection_stats": {…},
  "flags": {"0000abc-…jpg": "needs_senior_review"},
  "warnings": ["…"],
  "errors": [],
  "output_dir": "TV5_ActiveLearning_TMP/outputs/round_1"
}
```

> **`models` (object) và `primary_model`/`secondary_model` (string) cùng tồn tại.**
> Object `models` đến từ `config.provenance()` (dùng cho app đọc lại), còn hai
> string là bản phẳng để tìm bằng `grep` nhanh. Cả hai cùng chứa `id` + `path`
> ⇒ **không** có nguy cơ lệch nhau.

#### Bốn lớp version bắt buộc gắn vào mỗi vòng

| Lớp | Khóa | Vi phạm hậu quả |
|---|---|---|
| Model | `primary_model` + `model_id` trong `scores.csv` | Không giải thích được vì sao ảnh được chọn |
| Định nghĩa điểm | `score_def_version` | Không so sánh được giữa 2 vòng |
| Dataset | `taxonomy_sha256` + `dataset_info` | Điểm không còn tái lập sau khi pool thay đổi |
| Code | `config_sha256` | "Chạy lại cho ra kết quả khác" |

### 3.5 `rankings/full.csv` (tuỳ chọn)

Projection 5 cột của `scores.csv`: `rank`, `image_id`, `score`, `selected`, `reason`.
Dùng để tra cứu nhanh và cho Lab #08.

---

## 4. Bảng tổng hợp: Output ↔ Người nhận

| Output | Đi vào | Chủ sở hữu tiếp theo | Bắt buộc |
|---|---|---|---|
| `selected_images.csv` | TV1 (`04_update_al_round.py`) → TV2/TV3 | TV1 | ✅ |
| `scores.csv` | TV3 (QC ưu tiên review), báo cáo cuối, tái lập | TV5 + TV1 | ✅ |
| `mining_report.md` | Ban giám khảo, báo cáo M50 | TV5 | ✅ |
| `run_meta.json` | Tái lập, audit, re-rank | TV5 | ✅ |
| `run_result.json` | pipeline/app đọc lại | app | ✅ |
| `rankings/full.csv` | Tra cứu, Lab #08 | TV5 | ⭕ |
| `calibration.json` | Báo cáo (chứng minh ranking có ý nghĩa) | TV5 | ⭕ |
| `flags` (trong `run_meta.json`) | TV3 (ưu tiên review `needs_senior_review`) | TV5 → TV3 | ⭕ |

---

## 5. Output mà Module 5 **không** tạo ra

| Không tạo | Vì sao |
|---|---|
| File nhãn / GT | Module 5 chỉ *chọn ảnh*, không gán nhãn. Nhãn là của người / CVAT. |
| File ảnh trong gói kết quả | Gói bàn giao chỉ chứa **con trỏ + số + lý do**. |
| mAP / ΔmAP | Việc của TV4. TV5 chỉ cung cấp batch để đo. |
| Bản sửa manifest | Chỉ TV1 (`04_update_al_round.py`) được sửa manifest. |
| Bản sửa `split.json` | Như trên. |
| `run_meta` cho round đã phát hành | Ghi đè gói đã có ⇒ cần số vòng mới. |
| **Ảnh chú thích (visualisation)** | Là **công cụ quan sát**, không phải artefact hợp đồng. Sinh bởi script phụ trợ, đặt ở `visuals/` (ngoài `run_meta`), **không** TV1 đọc, **không** commit. |
| **Ảnh chụp có vẽ pre-label** | TV5 không sinh ảnh; nó chỉ sinh **danh sách** ảnh cần gán. Phần "dự đoán" là của TV2. |

---

## 6. Kiểm tra output trước khi bàn giao

```bash
# 1) contract với TV1
python TV5_ActiveLearning/scripts/validate_selection.py \
    --dataset bdd100k_v1 \
    --selected TV5_ActiveLearning_TMP/outputs/round_1/selected_images.csv
#    → [validate] PASS - the selection satisfies the contract of 04_update_al_round.py

# 2) cổng chặn staged file của repo
git add TV5_ActiveLearning_TMP/outputs/round_1.dvc TV5_ActiveLearning_TMP/outputs/.gitignore
python scripts/preflight_dvc.py --staged

# 3) không có file dữ liệu nặng trong staged
git diff --cached --stat
```

| Kiểm tra | Đạt |
|---|---|
| `selected_images.csv` đúng 1 cột `image_id`, unique, `.jpg`, không path | ☐ |
| Chọn trọn `group_id` | ☐ |
| Không image_id nào thuộc test/val | ☐ |
| `scores.csv` có `rank`, `score`, `reason`, `selected` + provenance | ☐ |
| `mining_report.md` có giải trình top-5 + giới hạn + cách tái lập | ☐ |
| `run_meta.json` đủ 4 lớp version | ☐ |
| **Mọi warning đã được đọc và hiểu** (đặc biệt: quota class không đạt) | ☐ |
| `preflight_dvc.py --staged` PASS | ☐ |
| Google Drive đã đồng bộ xong trước khi push pointer lên `main` | ☐ |

---

## 7. Ví dụ thực tế — vòng `bdd100k_3000_r1` (2026-12-07)

| Metric | Giá trị |
|---|---|
| Pool ứng viên | 2.091 |
| Chấm điểm | 2.091 (1.554 s ≈ 26 phút, CPU 4 lõi) |
| Bị guardrail loại | 0 |
| Được reserve bởi quota | 413 |
| **Được chọn** | **700** |
| Thêm do đóng nhóm rò rỉ | 0 |
| Vượt K | 0 |

**Phân bố class trong batch (coverage):**

| class | ảnh | tỉ lệ |
|---|---|---|
| car | 700 | 100,0% |
| bus | 246 | 35,1% |
| truck | 431 | 61,6% |
| traffic sign | 65 | 9,3% ⚠️ (dưới quota 20%) |
| traffic light | 569 | 81,3% |
| pedestrian | 494 | 70,6% |

**Warning duy nhất:**
```
quota not fully satisfied: class quota 'traffic sign': 65/140 images (target 20%)
```
Nguyên nhân: checkpoint COCO pretrained **không nhận ra** lớp `traffic sign` của
BDD100K (COCO chỉ có "stop sign") — xem SPEC-input §4.6. Ở production, TV5 dùng
checkpoint TV4 đã huấn luyện trên taxonomy M50 nên vấn đề này không tồn tại.
