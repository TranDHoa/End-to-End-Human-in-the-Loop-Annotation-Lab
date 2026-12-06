# TV5 — Module 5: Đặc tả INPUT

Tài liệu này đặc tả **mọi thứ Module 5 nhận vào**, ở ba cấp độ:

1. **Cấp lệnh gọi** — `ALRequest` (tầng 0)
2. **Cấp cấu hình** — `configs/*.yaml` (tầng 0 + tầng 3)
3. **Cấp dữ liệu** — manifest / checkpoint / nhãn (tầng 2)

Liên quan: [`TV5-SPEC-flow.md`](TV5-SPEC-flow.md) · [`TV5-SPEC-output.md`](TV5-SPEC-output.md)

---

## 0. Bản chất: TV5 đo độ khó bằng mô hình của TV4

> **Đây là điều quan trọng nhất của toàn bộ Module 5, và là lý do TV5 không đọc
> pre-label của TV2.**

### Một vòng chạy gồm nhiều công đoạn, TV5 luôn ở cuối vòng

```
Vòng N:

  TV1  tách dữ liệu, kiểm tra rò rỉ
  TV2  pre-label (dự đoán sơ bộ để con người rà soát)
  TV3  con người gán nhãn + kiểm duyệt chất lượng
  TV4  huấn luyện mô hình  --->  output: MO HINH (checkpoint)
                                    |
                                    v
  TV5  lay mo hinh do cham diem TOAN BO POOL
       (nhung anh chua tung duoc gan nhan)  --->  tim hard case
                                    |
                                    v
       selected_images.csv  --->  dua hard case nay thanh vong moi (Vong N+1)
```

**TV5 luôn ở cuối vòng chạy — kể cả vòng đầu tiên.** Vòng đầu tiên vẫn có
đầy đủ: TV4 huấn luyện và cho ra mô hình, TV5 lấy chính mô hình đó để chấm
điểm pool.

**Hard case là độ khó *đối với mô hình vừa huấn luyện*.** Một ảnh chỉ "hard"
khi mô hình đang chạy **chưa làm được** nó.

### Vì sao không lấy pre-label của TV2 làm điểm số

| # | Lý do | Chi tiết |
|---|---|---|
| 1 | **Phạm vi không khớp** | Pre-label của TV2 chỉ chạy trên batch đang xử lý (để người rà soát sửa). TV5 phải xếp hạng **toàn bộ pool** (74.860 ảnh) — nơi TV2 chưa và không nên chạy inference. |
| 2 | **Sai mô hình** | Pre-label là output của mô hình *trước đó*. Dùng nó để chọn dữ liệu cho vòng sau ⇒ đo độ khó của sai mô hình. |
| 3 | **Mất khả năng học** | Nếu chấm điểm bằng pre-label: ảnh nào pre-label đã đúng sẽ có điểm thấp ⇒ **không bao giờ được chọn** ⇒ vòng lặp AL đứng yên. |

**Vì vậy:**
- Nguồn điểm số = **inference trực tiếp** bằng checkpoint của TV4
  (`models.primary.path`), chạy trên toàn bộ pool, với **vector xác suất đầy
  đủ** (softmax trên class logits) — không dùng export NMS-free của TV2 vì
  export đó chỉ trả `conf`/`cls`.
- Tín hiệu **disagreement (T2)** cần *hai* mô hình ⇒ dùng checkpoint thứ hai
  (VD: RT-DETR của TV4), **không** dùng pre-label.
- File pre-label **vẫn được sinh ra trong mock** chỉ để giả lập "TV2 đã chạy"
  và kiểm tra tính bất biến của kiến trúc — **không** được đọc bởi bất kỳ
  đường chạy production nào.

> **Bất biến được kiểm chứng bằng test.**
> `tests/test_module5.py::TestArchitectureInvariants` fail nếu có bất kỳ thay
> đổi nào khiến TV5 bắt đầu đọc pre-label.

---

## 1. Cấp lệnh gọi — `ALRequest`

Định nghĩa tại `shared/types.py`. Đây là hợp đồng giữa pipeline/app và Module 5.

```python
@dataclass
class ALRequest:
    dataset_id: str                     # BẮT BUỘC
    round: int = 1
    budget_k: int | None = None
    seed: int | None = None
    primary_model: str | None = None
    secondary_model: str | None = None
    output_dir: str | None = None
    mode: str = "full"                  # full | mock | score_only | select_only
    config_path: str | None = None
    dataset_config_path: str | None = None
    weights_override: dict[str, float] | None = None
    limit_images: int | None = None
    manifest_path: str | None = None
    split_path: str | None = None
    classes_path: str | None = None
    work_dir: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
```
| Trường | Kiểu | Bắt buộc | Mặc định | Ý nghĩa |
|---|---|---|---|---|
| `dataset_id` | str | ✅ | — | Khóa tra cứu trong `datasets.yaml`. Duy nhất là bắt buộc. |
| `round` | int | | `1` | Vòng chọn hiện tại. Phải = vòng tiếp theo mà TV1 sẽ release. |
| `budget_k` | int | | `budget.k` trong YAML | Số ảnh cần gán trong vòng này. |
| `seed` | int | | `seed` trong YAML | Seed để tái lập kết quả. |
| `primary_model` | str | | `models.primary.path` | Đường dẫn checkpoint chính. |
| `secondary_model` | str | | `models.secondary.path` | Checkpoint thứ hai (cho tín hiệu disagreement). |
| `output_dir` | str | | `output.dir` trong YAML | Nơi ghi kết quả. |
| `mode` | str | | `full` | `full` = chạy đủ; `mock` = sinh dữ liệu giả để test; `score_only`/`select_only` = cắt bớt bước. |
| `config_path` | str | | `configs/active_learning.yaml` | File cấu hình thuật toán. |
| `dataset_config_path` | str | | `configs/datasets.yaml` | Registry bộ dữ liệu. |
| `weights_override` | dict | | — | Ghi đè trọng số scoring tại lúc chạy (vd. thử nghiệm). |
| `limit_images` | int | | — | Chỉ chấm điểm N ảnh đầu (debug / benchmark). |
| `work_dir` | str | | `TV5_ActiveLearning_TMP/work` | Nơi làm việc tạm (cache, dataset giả). **Không commit.** |
| `extra` | dict | | `{}` | Trường tự do cho app (ví dụ `mock_images`). |

### Quy tắc phân giải (precedence)

```
CLI flags  >  JSON payload  >  configs/active_learning.yaml  >  giá trị mặc định trong code
```

`dataset_id` **luôn** phải có — không có default (tránh chạy nhầm dataset).

### Payload JSON mẫu (do pipeline/app sinh)

```json
{
  "dataset_id": "bdd100k_v1",
  "round": 2,
  "budget_k": 2000,
  "seed": 42,
  "mode": "full",
  "models": {
    "primary":   {"path": "artifacts/models/round_1/best.pt", "id": "yolo26n-bdd100k-r1"},
    "secondary": {"path": "artifacts/models/round_1/rtdetr_best.pt", "id": "rtdetr-bdd100k-r1"}
  },
  "pipeline": {
    "current_round": 2,
    "previous_round": 1,
    "trained_model": "artifacts/models/round_1/best.pt",
    "pool_images": 74860,
    "seed_images": 2000
  }
}
```

> `models` là khối đặc biệt: `build_request` không map thẳng nó vào `ALRequest`,
> mà `run_module5.py` gom lại thành `primary_model` / `secondary_model`.
> Khối `pipeline` đi vào `extra` (Module 5 không dùng, nhưng app có thể đọc lại từ `run_result.json`).

---

## 2. Cấp cấu hình — `configs/datasets.yaml`

Khai báo bộ dữ liệu. **Thêm bộ mới = thêm 1 entry, không sửa code.**

```yaml
datasets:
  - id: bdd100k_v1
    adapter: manifest_csv
    root: dataset
    pool_split: pool
    images_dir: images
    manifest: metadata/data_manifest.csv
    manifest_key: image_id
    split_config: metadata/split.json
    taxonomy: config/classes.json

    id_column: image_id
    group_column: group_id
    md5_column: md5
    context_columns: [scene, timeofday, weather]

    eval_split: val
    eval_labels_dir: labels

    image_size: [1280, 720]
    small_area_px: 32
    exclude_splits: [test, val]
```
| Trường | Bắt buộc | Mặc định | Ý nghĩa |
|---|---|---|---|
| `id` | ✅ | — | Định danh bộ dữ liệu, khớp `ALRequest.dataset_id`. |
| `adapter` | ✅ | — | `manifest_csv` \| `generic_csv` \| `coco`. |
| `root` | | `.` | Thư mục gốc của dataset. |
| `pool_split` | | `pool` | Giá trị `base_split`/`active_split` của tập ứng viên. |
| `images_dir` | | `images` | Thư mục con chứa ảnh. |
| `manifest` | | `metadata/data_manifest.csv` | Đường dẫn manifest (relative to `root`). |
| `manifest_key` | | `image_id` | Cột dùng làm khóa chính. |
| `split_config` | | `None` | `split.json` (dùng cho provenance + kiểm tra audit). |
| `taxonomy` | | `config/classes.json` | File định nghĩa class. |
| `id_column` | | `image_id` | Cột định danh ảnh. |
| `group_column` | | `group_id` | Cột nhóm rò rỉ. |
| `md5_column` | | `md5` | Cột hash ảnh. |
| `context_columns` | | `[]` | Cột metadata ngữ cảnh dùng cho T5/T6. |
| `eval_split` | | `None` | Split có nhãn dùng để calibration (không dùng `test`). |
| `eval_labels_dir` | | `None` | Thư mục nhãn YOLO của split eval. |
| `image_size` | | `[]` | `[W, H]` — tham chiếu cho ngưỡng. |
| `small_area_px` | | `32` | Ngưỡng "vật thể nhỏ" (px²). **Phải scale theo kích thước ảnh.** |
| `exclude_splits` | | `[]` | Split **cấm** xuất hiện trong pool (test/val). |

### Adapter khả dụng
| `adapter` | Layout mong đợi | Ghi chú |
|---|---|---|
| `manifest_csv` | `<root>/<split>/images/<id>.jpg` + `<root>/metadata/data_manifest.csv` (17 cột) | **Production hiện tại** |
| `generic_csv` | CSV phẳng: `image_id`, `path`/`image_path`, `split`, `group_id`, `md5`, `scene`... | Bộ mới layout tự do |
| `coco` | `<root>/instances_*.json` | COCO-style detection |

---

## 3. Cấp cấu hình — `configs/active_learning.yaml`

### 3.1 `models`

```yaml
models:
  primary:
    path: artifacts/models/round_0/best.pt
    id: yolo26n-bdd100k-r0
    framework: ultralytics      # ultralytics | mock
    imgsz: 640
    conf_thresh: 0.05
    iou_thresh: 0.50
    device: cpu
  secondary:
    path: artifacts/models/round_0/rtdetr_best.pt
    id: rtdetr-bdd100k-r0
    enabled: true
    class_map: {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}
```
| Trường | Mặc định | Ràng buộc |
|---|---|---|
| `path` | — | **Bắt buộc** nếu model được dùng. Phải tồn tại. |
| `id` | tên file | Định danh ghi vào `scores.csv` (provenance). |
| `framework` | `ultralytics` | `mock` = dùng detector giả lập (chỉ để test). |
| `imgsz` | `640` | Kích thước inference. |
| `conf_thresh` | `0.05` | **Phải thấp** — cần box yếu để tính margin. |
| `iou_thresh` | `0.5` | Ngưỡng NMS (TV5 tự chạy NMS). |
| `device` | `cpu` | `cpu` \| `cuda:0` (tự nhảy lên CUDA nếu có). |
| `enabled` | `true` | Tắt ⇒ bỏ qua model thứ hai. |
| `class_map` | `{}` | Map id class của model → id taxonomy. **Bắt buộc nếu khác thứ tự.** |

> **Cảnh báo quan trọng về `class_map`.** Nếu model thứ hai dùng taxonomy khác (ví dụ COCO 80 class),
> mọi "mismatch" sẽ do khác hệ thống nhãn chứ không phải mơ hồ mô hình.
> Luôn kiểm tra `model.names` khớp 6 class theo cùng thứ tự trước khi bật tín hiệu disagreement.

### 3.2 `budget`
| Trường | Mặc định | Ý nghĩa |
|---|---|---|
| `k` | `2000` | Số ảnh gán trong vòng. Phải > 0. |
| `control_random` | `0` | Số ảnh nhóm đối chứng random (cần cho ΔmAP). |

### 3.3 `scoring`

```yaml
scoring:
  weights:
    uncertainty: 0.35
    disagreement: 0.30
    small_object: 0.15
    rare_class: 0.10
    context: 0.05
    diversity: 0.05
  aggregation: max
  box_measure: margin
  normalise: rank
  rare_classes: [bus, truck, pedestrian]
  hard_contexts: [night, dawn/dusk, rainy, snowy, foggy, tunnel]
```
| Trường | Giá trị hợp lệ | Mặc định | Ý nghĩa |
|---|---|---|---|
| `weights.*` | số thực | xem bảng | Trọng số 6 tín hiệu. Tổng phải > 0. |
| `aggregation` | `max` \| `sum` \| `mean` | `max` | Gộp box→ảnh. **`max` là mặc định** (Probst 2022; `SUM` bị lệch do mật độ ở BDD100K). |
| `box_measure` | `margin` \| `entropy` \| `leastconf` | `margin` | Phép đo uncertainty cấp box. |
| `normalise` | `rank` | `rank` | Chuẩn hoá theo thứ hạng (robust với over-confidence). |
| `rare_classes` | list[str] | `[]` | Class được coi là hiếm → tín hiệu T4 + quota. |
| `hard_contexts` | list[str] | `[]` | Giá trị ngữ cảnh khó → tín hiệu T5. |
| `small_area_px` | int | kế thừa từ dataset spec | Ngưỡng vật thể nhỏ. |

### 3.4 `guardrails`
| Trường | Mặc định | Ý nghĩa |
|---|---|---|
| `min_predictions` | `1` | Dưới ngưỡng này ⇒ ảnh không có tín hiệu ⇒ **drop**. |
| `no_signal_conf` | `0.05` | Max conf toàn ảnh thấp hơn ⇒ model "chết" ⇒ **drop**. |
| `unlearnable_small_ratio` | `0.60` | Tỉ lệ box quá nhỏ vượt ngưỡng ⇒ **flag** `needs_senior_review`. |
| `drop_empty` | `true` | Bật/tắt việc drop ảnh không có dự đoán. |
| `max_small_box_px` | `8` | Ngưỡng "vô nghĩa" cho box nhỏ (px). |

### 3.5 `quotas`

```yaml
quotas:
  classes:  {bus: 0.15, traffic sign: 0.20, traffic light: 0.15, pedestrian: 0.10}
  context:  {night: 0.20, bad_weather: 0.15}
  context_max: {undefined: 0.15}
```
| Trường | Ý nghĩa |
|---|---|
| `classes` | Tỉ lệ **tối thiểu** của batch có class này. |
| `context` | Tỉ lệ **tối thiểu** theo lát ngữ cảnh. Hỗ trợ `field=value` (`weather=rainy`) và nhóm (`night`, `bad_weather`, `difficult`). |
| `context_max` | Tỉ lệ **tối đa** — chặn lát nhiễu (vd `weather=undefined` chiếm 11,6% pool) chiếm hết batch. |
| `max_per_stratum` | Trần số ảnh mỗi lát `scene\|timeofday\|weather`. |

### 3.6 `diversity`, `output`, `work_dir`
| Trường | Mặc định | Ý nghĩa |
|---|---|---|
| `diversity.mode` | `metadata_strata` | `metadata_strata` \| `fiftyone_uniqueness` |
| `diversity.strata` | `[]` | Các cột metadata tạo thành lát. |
| `diversity.max_per_stratum` | `None` | Trần mỗi lát. |
| `output.dir` | `TV5_ActiveLearning_TMP/outputs/round_N` | Nơi ghi output. **Không commit.** |
| `output.write_rankings` | `true` | Ghi thêm `rankings/full.csv`. |
| `output.write_raw_cache` | `true` | Ghi cache điểm thô (cho re-rank). |
| `work_dir` | `TV5_ActiveLearning_TMP/work` | Nơi làm việc tạm. **Không commit.** |

> **Phân giải đường dẫn.** Mọi đường dẫn tương đối trong YAML được phân giải theo
> **PROJECT ROOT** (thư mục cha của `TV5_ActiveLearning/`), không theo thư mục làm
> việc hiện tại. Nhờ vậy pipeline có thể gọi TV5 từ bất kỳ đâu.

---

## 4. Cấp dữ liệu — tầng 2 đọc gì

### 4.1 Manifest (bắt buộc)

Đường dẫn: `<root>/<manifest>`. Adapter `manifest_csv` yêu cầu các cột:
| Cột | Bắt buộc | Dùng để |
|---|---|---|
| `image_id` | ✅ | khóa chính, tên file ảnh (phải là **tên file trần**, đuôi `.jpg`) |
| `base_split` | ✅ | xác định split gốc |
| `active_split` | ✅ | xác định ảnh còn trong pool hay chưa |
| `label_status` | ✅ | `unlabeled` = chưa gán ⇒ ứng viên |
| `group_id` | ✅ | nhóm rò rỉ ⇒ **phải chọn trọn nhóm** |
| `md5` | | kiểm tra toàn vẹn ảnh |
| `width`, `height` | | tham chiếu |
| `scene`, `timeofday`, `weather` | | tín hiệu T5/T6 + quota |
| `selected_round`, `image_path`, `label_path`, `pixel_md5`, `phash`, `sequence_id` | | mang từ TV1; TV5 chỉ đọc `sequence_id` để báo cáo |

> Manifest production hiện tại có **đúng 17 cột** — xem `docs/SECURITY_AND_CONTRACT.md`.

### 4.2 `split.json` (khuyến nghị)

Đường dẫn: `<root>/<split_config>`. TV5 đọc để ghi provenance:
| Trường | Dùng để |
|---|---|
| `base_total` | đối chiếu số dòng manifest |
| `taxonomy_sha256` | đảm bảo taxonomy không đổi giữa các vòng |
| `audit.status` | phải là `PASS` (kiểm tra ở `04_update_al_round.py`) |
| `rounds[]` | biết đang ở vòng nào |

### 4.3 Taxonomy

Đường dẫn: `<root>/../<taxonomy>` (mặc định `config/classes.json`).

Yêu cầu: `status == "CONFIRMED"`, danh sách `classes[]` mỗi phần tử có `name` và `aliases[]` không trùng nhau. Số class **không** hard-code trong code TV5 — nó đọc từ đây.

### 4.4 Checkpoint — nguồn điểm số duy nhất

| Loại | Đường dẫn | Nguồn | Yêu cầu |
|---|---|---|---|
| Chính | `models.primary.path` | **TV4** — mô hình vừa huấn luyện trong vòng này | File `.pt` tồn tại; nạp được; `model.names` khớp taxonomy |
| Thứ hai | `models.secondary.path` | **TV4** — mô hình thứ hai (VD: RT-DETR) | Như trên; **cùng taxonomy 6 class** nếu bật tín hiệu disagreement |

> Model thiếu file ⇒ `FileNotFoundError` với hướng dẫn dùng `mode=mock`.
> (Chỉ dùng mock để kiểm tra code — **không** dùng kết quả mock để giao TV1.)

> **Không có pre-label trong danh sách này.** Xem §0 để hiểu vì sao TV5 chấm
> điểm bằng checkpoint TV4 chứ không dùng output của TV2. Tín hiệu
> disagreement (T2) cũng lấy từ checkpoint thứ hai, không lấy từ pre-label.

### 4.5 Nhãn của split đánh giá (tuỳ chọn, chỉ để calibration)

`<root>/<eval_split>/labels/<stem>.txt`, định dạng YOLO 5 cột: `class x_center y_center width height`.
Dùng cho `calibration_report.py`. **Không bao giờ** dùng split `test`.

---

## 5. Bảng kiểm tra đầu vào (V1–V7)
| ID | Kiểm tra | Nơi thực hiện | Khi fail |
|---|---|---|---|
| V1 | pool không rỗng | `pillar_2_input_loader/loader.py::load_pool` | raise `ValueError` |
| V2 | `image_id` unique | `loader.py` | raise `ValueError` |
| V3 | mọi ảnh có `group_id` | `loader.py` | raise `ValueError` |
| V4 | không ảnh nào thuộc `exclude_splits` | `loader.py` | raise `ValueError` |
| V5 | file ảnh tồn tại (spot-check 1%) | `loader.py` | raise `FileNotFoundError` |
| V6 | `base_total` khớp | `loader.py` | warn |
| V7 | có nhóm rò rỉ nhiều ảnh | `loader.py` | warn |
| V8 | config hợp lệ (seed, budget, weights, quota) | `shared/config.py::load_al_config` | raise `ConfigError` |
| V9 | taxonomy `CONFIRMED` | `shared/config.py::taxonomy_from` | raise `ConfigError` |
| V10 | checkpoint nạp được, `names` khớp | `pillar_3_core/inference/ultralytics_det.py` | raise `FileNotFoundError` / `ValueError` |

---

## 6. Input từ tầng 1 (chỉ khi `mode=mock`)

Khi `mode=mock` **và** dataset thật chưa tồn tại, tầng 1 sinh ra:
| Đường dẫn | Nội dung |
|---|---|
| `<work_dir>/mock_<dataset_id>/{train_seed,val,test,pool}/images/*.jpg` | ảnh JPEG tổng hợp |
| `<...>/metadata/data_manifest.csv` | 17 cột, `active_split == base_split`, `selected_round` rỗng |
| `<...>/metadata/split.json` | `audit.status="PASS"`, `rounds[]` có round 0 |
| `<...>/metadata/class_distribution.csv` | phân bố class giả |
| `<...>/prelabel/prelabel_predictions.csv` | box + vector xác suất đầy đủ (mô phỏng TV2) |

Đặc biệt: `sequence_id` **rỗng 100%** và `group_id` có các nhóm nhiều ảnh — đúng thực tế BDD100K.

> **File pre-label trong mock KHÔNG được TV5 đọc.** Nó chỉ tồn tại để giả lập
> "TV2 đã chạy" và để test bất biến kiến trúc (§0). Muốn xác nhận:
> `TestArchitectureInvariants::test_prelabel_file_does_not_influence_scoring`
> sẽ fail nếu ai đó nối file này vào đường chấm điểm.

### 6.1 Mức độ trung thực của dữ liệu giả

Không phải mọi thứ trong mock đều "giống thật" tuyệt đối. Bảng dưới phân biệt rõ
**cái nào là công thức thật** và **cái nào là giá trị ảo**:

| Hạng mục | Mock sinh ra | Mức độ trung thực |
|---|---|---|
| `md5` | md5 byte thật của file | ✅ **Trùng khớp 100%** với TV1 (`scripts/common.py::file_md5`) |
| `pixel_md5` | md5 của pixel RGB đã giải mã | ✅ **Trùng khớp 100%** — `shared/hashing.py` dùng đúng công thức TV1 |
| `phash` | pHash DCT 64-bit thật | ✅ **Trùng khớp 100%** — cùng thuật toán, cùng cách loại DC khỏi median |
| `width`, `height` | kích thước ảnh thật | ✅ Trùng khớp |
| `group_id` | sha256 trên tên ảnh sort | ✅ **Trùng khớp 100%** — cùng công thức với TV1 |
| 17 cột manifest | đúng tên, đúng thứ tự | ✅ Trùng khớp schema |
| `split.json` | đủ mọi khoá TV1 dùng (`audit`, `rounds`, `taxonomy_sha256`, `classes`, `slices`…) | ✅ Trùng khớp *cấu trúc* |
| `audit.*` | `status="PASS"`, leakage 0% | ⚠️ **Giá trị ảo** — khai báo, không đo. TV1 thật sẽ chạy kiểm tra hash + pHash |
| `rounds[0].instances` | toàn 0 | ⚠️ **Giá trị ảo** — round 0 thật có số instance do TV3 đếm |
| Nội dung ảnh | trời + mặt đường + khối màu | ❌ **Không thực tế** — không phải ảnh giao thông, detector thật sẽ cho kết quả vô nghĩa |
| `class_distribution.csv` | suy ra từ box giả | ❌ **Không thực tế** — phản ánh đồ giả, không phải BDD100K |
| `prelabel_predictions.csv` | box ngẫu nhiên có vector xác suất | ⚠️ Hình thức đúng (TV2 cũng vậy), **phân bố là giả** — và **không được đọc** bởi TV5 (§0) |
| `sequence_id` | rỗng 100% | ✅ Đúng thực tế BDD100K |

> **Kết luận.** Mock dùng để **kiểm thử contract** (schema, hash, thuật toán, giao tiếp
> với TV1) — và ở những chỗ đó nó giờ **khớp 100%** với công thức của TV1. Nó
> **không** dùng để đánh giá chất lượng: điểm hard-case trên ảnh giả không có ý nghĩa
> thống kê. Muốn đo chất lượng thật, `mode=full` với dataset + checkpoint thật.
>
> **Bằng chứng.** `TV5_ActiveLearning/tests/test_module5.py` có test
> `test_mock_manifest_hashes_match_tv1_formula` dùng chính code của TV1
> (`scripts/common.py`) làm chuẩn đối chiếu.
