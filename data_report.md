# BÁO CÁO CHẤT LƯỢNG DỮ LIỆU — BDD100K

**Dự án:** End-to-End Human-in-the-Loop Annotation Lab  
**Họ và tên:** Trần Đức Hòa  
**Mã học viên:** 2A202603181  
**Vai trò:** Thành viên 1 – Data Engineer  
**Phiên bản dữ liệu dự kiến:** `data-v1.0.0`  
**Giai đoạn:** Chuẩn bị dữ liệu ban đầu trước vòng gán nhãn.

Báo cáo được tổng hợp từ kết quả thực tế của pipeline xử lý dữ liệu trên máy cá nhân.

## 1. Thu thập và làm sạch dữ liệu

### 1.1. Thông tin nguồn dữ liệu

- Nguồn dữ liệu: BDD100K – Berkeley DeepDrive.
- Trang chủ: https://bdd-data.berkeley.edu/
- Loại dữ liệu: Ảnh giao thông đường bộ và annotation Object Detection.
- Dữ liệu nguồn: 70.000 ảnh train và 10.000 ảnh validation.
- Tổng số ảnh: 80.000.
- Tổng số bản ghi annotation: 79.863.
- Mã checksum của gói dữ liệu nguồn: [Bổ sung].
- Điều khoản sử dụng dữ liệu: [Bổ sung sau khi xác minh].
- Ngày tải dữ liệu: [Bổ sung].
- Môi trường thực hiện: Windows, Visual Studio Code, PowerShell, Python Virtual Environment.
- Công cụ quản lý phiên bản: Git + DVC Local.
- Phiên bản Python/Git/DVC: [Bổ sung].

### 1.2. Kết quả kiểm tra và làm sạch

| Chỉ số | Kết quả |
|---|---:|
| Tổng số ảnh đầu vào | 80.000 |
| Tổng số bản ghi annotation | 79.863 |
| Số ảnh hợp lệ sau làm sạch | 79.860 |
| Số ảnh bị loại | 140 |
| Số ảnh không có annotation | 137 |
| Số ảnh trùng lặp | 3 |
| Số ảnh lỗi (corrupt) được phát hiện | 0 |
| Số annotation không có ảnh tương ứng | 0 |
| Tỷ lệ ảnh hợp lệ | 99,825% |
| Tỷ lệ ảnh bị loại | 0,175% |

### 1.3. Nguyên nhân loại bỏ dữ liệu

| Mã lỗi | Mô tả | Số lượng |
|---|---|---:|
| `missing_annotation` | Ảnh không có bản ghi annotation tương ứng | 137 |
| `exact_duplicate_label_conflict` | Ảnh trùng nội dung nhưng có annotation không nhất quán | 3 |
| **Tổng cộng** | | **140** |

Nhật ký chi tiết các ảnh bị loại được lưu riêng tại `.work/clean/rejections.csv`, không công bố cho thành viên thực hiện pre-label.

### 1.4. Kết quả xử lý annotation

| Hạng mục | Số lượng |
|---|---:|
| Annotation đối tượng ngoài taxonomy được loại bỏ | 765.028 |
| Bounding box trùng lặp được loại bỏ | 1 |

Việc loại bỏ annotation ngoài taxonomy nhằm đảm bảo bộ dữ liệu chỉ chứa các nhãn thuộc 6 class đã thống nhất. Đây là thao tác lọc nhãn, không phải loại bỏ 765.028 ảnh.

### 1.5. Chuẩn hóa dữ liệu

| Thuộc tính | Giá trị |
|---|---|
| Định dạng ảnh | JPEG |
| Không gian màu | RGB |
| Chiều rộng | 1280 pixel |
| Chiều cao | 720 pixel |
| Chất lượng JPEG | 95 |
| Định dạng annotation đầu ra | YOLO Detection |
| Phương pháp kiểm tra trùng lặp | MD5, Pixel MD5 và Perceptual Hash |

### 1.6. Taxonomy của dự án

| Class ID | Tên class | Ý nghĩa |
|---:|---|---|
| 0 | car | Ô tô con |
| 1 | bus | Xe buýt |
| 2 | truck | Xe tải |
| 3 | traffic sign | Biển báo giao thông |
| 4 | traffic light | Đèn tín hiệu giao thông |
| 5 | pedestrian | Người đi bộ |

**Nhận xét:** Sau khi kiểm tra và làm sạch, bộ dữ liệu còn 79.860 ảnh hợp lệ, đạt tỷ lệ 99,825%. Các ảnh thiếu annotation và ảnh trùng lặp có xung đột nhãn đã được loại bỏ, đảm bảo dữ liệu đầu vào đáp ứng yêu cầu cho bước phân chia.

## 2. Phân chia bộ dữ liệu

### 2.1. Kết quả phân chia

| Tập dữ liệu | Số lượng ảnh | Tỷ lệ | Trạng thái nhãn |
|---|---:|---:|---|
| Train seed | 2.000 | 2,50% | Ẩn nhãn gốc |
| Validation | 1.000 | 1,25% | Có nhãn |
| Test | 2.000 | 2,50% | Có nhãn, kiểm soát truy cập |
| Pool | 74.860 | 93,74% | Ẩn nhãn gốc |
| **Tổng cộng** | **79.860** | **100%** | |

Tỷ lệ từng tập được làm tròn đến hai chữ số thập phân.

So với kế hoạch ban đầu là 79.863 ảnh, tổng số ảnh hợp lệ giảm 3 ảnh do phát hiện ảnh trùng lặp có xung đột annotation. Vì vậy, số lượng pool được điều chỉnh từ 74.863 xuống 74.860 ảnh. Kích thước train seed, validation và test được giữ nguyên.

### 2.2. Phương pháp phân chia

- Thuật toán: Multi-label Group Stratified Split.
- Tên thuật toán triển khai: `greedy_multilabel_group_v1`.
- Random seed: `42`.
- Ngưỡng khoảng cách Hamming của pHash: ≤ 4.
- Tổng số nhóm ảnh: 79.644.
- Số nhóm chứa nhiều hơn một ảnh: 145.
- Kích thước nhóm lớn nhất: 17 ảnh.

Thuật toán được sử dụng nhằm bảo toàn tương đối phân bố của 6 class giữa các tập dữ liệu, đồng thời đảm bảo những ảnh thuộc cùng nhóm gần trùng không bị phân chia sang các tập khác nhau.

Việc cố định random seed, cấu hình thuật toán và dữ liệu đầu vào giúp đảm bảo khả năng tái lập kết quả phân chia trong cùng môi trường thực thi.

### 2.3. Mục đích sử dụng từng tập

- **Train seed:** Cung cấp 2.000 ảnh ban đầu cho quá trình pre-label, gán nhãn, kiểm duyệt chất lượng và huấn luyện mô hình vòng đầu tiên.
- **Validation:** Sử dụng để đánh giá trong quá trình huấn luyện, lựa chọn checkpoint và tinh chỉnh tham số.
- **Test:** Sử dụng để đánh giá độc lập hiệu suất mô hình, không tham gia huấn luyện hoặc lựa chọn hard cases.
- **Pool:** Cung cấp dữ liệu chưa được công bố nhãn gốc để thực hiện inference, tìm kiếm hard cases và lựa chọn ảnh cho các vòng Active Learning tiếp theo.

Nhãn gốc của train seed và pool được lưu riêng tại `dataset/gt_labels/`, phục vụ đối chiếu nội bộ khi cần thiết.

## 3. Kiểm tra rò rỉ dữ liệu (Data Leakage)

### 3.1. Kết quả kiểm tra

| Tiêu chí | Kết quả |
|---|---|
| Trạng thái kiểm tra | **PASS** |
| Số nhóm ảnh giao nhau giữa các tập | 0 |
| Số ảnh bị ảnh hưởng | 0 |
| Tỷ lệ Data Leakage phát hiện được | 0,00% |
| Số sai lệch so với kế hoạch phân nhóm | 0 |
| Tỷ lệ ảnh có sequence ID tường minh | 0,00% |

### 3.2. Phương pháp kiểm tra

| Phương pháp | Mục đích | Kết quả |
|---|---|---|
| Filename Casefold | Kiểm tra tên ảnh trùng giữa các tập, không phân biệt chữ hoa/thường | PASS |
| Source MD5 | Kiểm tra ảnh trùng nội dung tại nguồn | PASS |
| File MD5 | Kiểm tra nội dung file ảnh sau chuẩn hóa | PASS |
| Pixel MD5 | Kiểm tra ảnh có nội dung pixel giống nhau | PASS |
| pHash Connected Components | Kiểm tra nhóm ảnh gần trùng xuất hiện ở nhiều tập | PASS |
| Explicit Sequence ID | Kiểm tra các ảnh thuộc cùng chuỗi dữ liệu | Không đủ metadata để xác minh |

### 3.3. Giới hạn của phương pháp

Các thuộc tính `scene` và `timeofday` trong BDD100K chỉ mô tả loại bối cảnh và thời điểm ghi hình, không phải mã định danh duy nhất của một cảnh quay hoặc video.

Do dữ liệu hiện tại không cung cấp sequence ID tường minh cho các ảnh, pipeline chưa thể xác minh đầy đủ sự trùng lặp ở cấp độ video nguồn.

Ngoài ra, Perceptual Hash không đảm bảo phát hiện được mọi trường hợp tương đồng về mặt ngữ nghĩa hoặc bối cảnh giao thông.

**Kết luận:** Không phát hiện Data Leakage giữa train seed, validation, test và pool theo các tiêu chí kiểm tra hiện có. Tỷ lệ leakage phát hiện được là 0,00%. Bộ dữ liệu vượt qua cổng kiểm tra chất lượng trước khi được quản lý phiên bản và bàn giao.

## 4. Thống kê phân bố 6 class

Các số liệu trong phần này được tổng hợp từ annotation gốc của BDD100K sau khi làm sạch và ánh xạ taxonomy. Đây không phải kết quả pre-label hoặc QC của nhóm.

### 4.1. Phân bố trong tập Train seed

Tổng số ảnh: 2.000.

| Class | Số ảnh chứa class | Số đối tượng | Tỷ lệ xuất hiện | Độ lệch (pp) |
|---|---:|---:|---:|---:|
| car | 1.971 | 20.146 | 98,55% | -0,31 |
| bus | 257 | 325 | 12,85% | +0,03 |
| truck | 535 | 878 | 26,75% | -0,27 |
| traffic sign | 1.635 | 6.850 | 81,75% | -0,11 |
| traffic light | 1.111 | 5.492 | 55,55% | -0,66 |
| pedestrian | 638 | 2.581 | 31,90% | +0,22 |
| **Tổng số đối tượng** | — | **36.272** | — | — |

### 4.2. Phân bố trong tập Validation

Tổng số ảnh: 1.000.

| Class | Số ảnh chứa class | Số đối tượng | Tỷ lệ xuất hiện | Độ lệch (pp) |
|---|---:|---:|---:|---:|
| car | 992 | 10.041 | 99,20% | +0,34 |
| bus | 130 | 160 | 13,00% | +0,18 |
| truck | 269 | 438 | 26,90% | -0,12 |
| traffic sign | 819 | 3.443 | 81,90% | +0,04 |
| traffic light | 560 | 2.698 | 56,00% | -0,21 |
| pedestrian | 313 | 1.365 | 31,30% | -0,38 |
| **Tổng số đối tượng** | — | **18.145** | — | — |

### 4.3. Phân bố trong tập Test

Tổng số ảnh: 2.000.

| Class | Số ảnh chứa class | Số đối tượng | Tỷ lệ xuất hiện | Độ lệch (pp) |
|---|---:|---:|---:|---:|
| car | 1.972 | 20.345 | 98,60% | -0,26 |
| bus | 251 | 350 | 12,55% | -0,27 |
| truck | 540 | 862 | 27,00% | -0,02 |
| traffic sign | 1.631 | 6.930 | 81,55% | -0,31 |
| traffic light | 1.127 | 5.304 | 56,35% | +0,14 |
| pedestrian | 636 | 2.577 | 31,80% | +0,12 |
| **Tổng số đối tượng** | — | **36.368** | — | — |

### 4.4. Phân bố trong tập Pool

Tổng số ảnh: 74.860.

| Class | Số ảnh chứa class | Số đối tượng | Tỷ lệ xuất hiện | Độ lệch (pp) |
|---|---:|---:|---:|---:|
| car | 74.013 | 765.151 | 98,87% | +0,01 |
| bus | 9.597 | 12.434 | 12,82% | +0,00 |
| truck | 20.233 | 32.030 | 27,03% | +0,01 |
| traffic sign | 61.287 | 257.358 | 81,87% | +0,01 |
| traffic light | 42.091 | 199.504 | 56,23% | +0,02 |
| pedestrian | 23.709 | 98.088 | 31,67% | -0,00 |
| **Tổng số đối tượng** | — | **1.364.565** | — | — |

### 4.5. Tổng hợp số lượng đối tượng

| Class | Train seed | Validation | Test | Pool | Tổng cộng |
|---|---:|---:|---:|---:|---:|
| car | 20.146 | 10.041 | 20.345 | 765.151 | 815.683 |
| bus | 325 | 160 | 350 | 12.434 | 13.269 |
| truck | 878 | 438 | 862 | 32.030 | 34.208 |
| traffic sign | 6.850 | 3.443 | 6.930 | 257.358 | 274.581 |
| traffic light | 5.492 | 2.698 | 5.304 | 199.504 | 212.998 |
| pedestrian | 2.581 | 1.365 | 2.577 | 98.088 | 104.611 |
| **Tổng cộng** | **36.272** | **18.145** | **36.368** | **1.364.565** | **1.455.350** |

### 4.6. So sánh tỷ lệ xuất hiện của từng class

| Class | Train seed | Validation | Test | Pool |
|---|---:|---:|---:|---:|
| car | 98,55% | 99,20% | 98,60% | 98,87% |
| bus | 12,85% | 13,00% | 12,55% | 12,82% |
| truck | 26,75% | 26,90% | 27,00% | 27,03% |
| traffic sign | 81,75% | 81,90% | 81,55% | 81,87% |
| traffic light | 55,55% | 56,00% | 56,35% | 56,23% |
| pedestrian | 31,90% | 31,30% | 31,80% | 31,67% |

### 4.7. Nhận xét và đánh giá

Kết quả cho thấy thuật toán Multi-label Group Stratified Split đã bảo toàn tốt phân bố của 6 class giữa các tập dữ liệu.

- Độ lệch lớn nhất so với phân bố toàn bộ dataset là 0,66 điểm phần trăm, thuộc class traffic light trong tập train seed.
- Class car có số lượng đối tượng lớn nhất, với 815.683 bounding box trên toàn bộ dataset.
- Class bus có số lượng đối tượng thấp nhất, với 13.269 bounding box.
- Train seed chứa trung bình khoảng 18,14 đối tượng trên mỗi ảnh.
- Các class bus và truck cần được quan tâm trong các vòng Active Learning tiếp theo do có số lượng đối tượng tương đối thấp.

Do một ảnh có thể chứa nhiều class khác nhau, tổng tỷ lệ xuất hiện của các class không nhất thiết bằng 100%.

Độ lệch được tính bằng điểm phần trăm (percentage point – pp) so với tỷ lệ ảnh chứa class trên toàn bộ dataset.

Thuật toán phân chia giúp duy trì tính đại diện giữa các tập, không đảm bảo số lượng đối tượng bằng nhau giữa các class.

## 5. Quản lý phiên bản dữ liệu bằng Git + DVC

### 5.1. Phương thức quản lý

Dự án sử dụng Git kết hợp DVC để quản lý mã nguồn, cấu hình và các phiên bản dữ liệu trực tiếp trên máy cá nhân.

Không sử dụng server lưu trữ, SSH, S3 hoặc dịch vụ cloud trong giai đoạn hiện tại.

- **Git:** Quản lý mã nguồn Python, tài liệu hướng dẫn, cấu hình taxonomy, báo cáo và các file tham chiếu `.dvc`.
- **DVC:** Quản lý nội dung dữ liệu dung lượng lớn, annotation và metadata thông qua cache local.
- **Git tag:** Đánh dấu các phiên bản dataset và các vòng Active Learning.

### 5.2. Các tập dữ liệu được quản lý độc lập

| Thư mục | File DVC tương ứng | Mục đích |
|---|---|---|
| `dataset/train_seed/` | `train_seed.dvc` | Dữ liệu seed ban đầu |
| `dataset/val/` | `val.dvc` | Dữ liệu validation |
| `dataset/test/` | `test.dvc` | Dữ liệu đánh giá độc lập |
| `dataset/pool/` | `pool.dvc` | Dữ liệu phục vụ Active Learning |
| `dataset/gt_labels/` | `gt_labels.dvc` | Nhãn gốc được lưu riêng |
| `dataset/metadata/` | `metadata.dvc` | Manifest và thống kê dữ liệu |

### 5.3. Thông tin phiên bản dữ liệu

| Hạng mục | Thông tin |
|---|---|
| Phiên bản dữ liệu | `data-v1.0.0` |
| Tổng số ảnh hợp lệ | 79.860 |
| Số class | 6 |
| Random seed | 42 |
| Leakage Audit | PASS |
| Tỷ lệ leakage phát hiện được | 0,00% |
| Git branch | `main` |
| Git commit hash của bản phát hành | `a455c6d55874c123ed9d9bb7532eef81a90ceb49` |
| Git tag | `data-v1.0.0` |
| Python | 3.12.10 |
| Git | 2.56.0.windows.4 |
| DVC | 3.67.1 |
| Hệ điều hành | Windows |
| Môi trường phát triển | Visual Studio Code, PowerShell, Python Virtual Environment |
| Phương thức lưu trữ | Local DVC Cache |
| Trạng thái Git | Working tree clean |
| Trạng thái DVC | Data and pipelines are up to date |

Quá trình quản lý phiên bản dữ liệu bằng Git kết hợp DVC đã được thực hiện thành công trên máy cá nhân. Sáu thư mục dữ liệu được quản lý độc lập thông qua các file tham chiếu `.dvc`.

Phiên bản `data-v1.0.0` đánh dấu bộ dữ liệu ban đầu gồm 79.860 ảnh hợp lệ, đã được làm sạch, chuẩn hóa taxonomy, phân chia bằng thuật toán Multi-label Group Stratified Split và kiểm tra Data Leakage.

Kết quả kiểm tra Git và DVC xác nhận mã nguồn đã được commit và dữ liệu không có thay đổi so với phiên bản được quản lý tại thời điểm kiểm tra.

Bộ dữ liệu đã hoàn thành các bước kiểm tra kỹ thuật và quản lý phiên bản, sẵn sàng bàn giao sau khi hoàn tất xác minh nguồn dữ liệu và phê duyệt nội bộ.

## 6. Danh sách sản phẩm đầu ra

| Sản phẩm | Mô tả | Trạng thái |
|---|---|---|
| `dataset/train_seed/` | 2.000 ảnh chưa công bố nhãn gốc | Hoàn thành |
| `dataset/val/` | 1.000 ảnh và annotation | Hoàn thành |
| `dataset/test/` | 2.000 ảnh và annotation | Hoàn thành |
| `dataset/pool/` | 74.860 ảnh chưa công bố nhãn gốc | Hoàn thành |
| `dataset/gt_labels/` | Ground truth được lưu riêng | Hoàn thành theo pipeline |
| `data_manifest.csv` | Danh sách và trạng thái từng ảnh | Hoàn thành |
| `class_distribution.csv` | Thống kê phân bố 6 class | Hoàn thành |
| `split.json` | Cấu hình chia tập và kết quả kiểm tra leakage | Hoàn thành |
| `data_report.md` | Báo cáo chất lượng dữ liệu | Chờ bổ sung thông tin release |
| `README.md` | Tài liệu hướng dẫn sử dụng | Đã chuẩn bị |
| Các script Python | Pipeline xử lý và quản lý dữ liệu | Hoàn thành bước 01–03 |
| Git + DVC Local | Quản lý phiên bản dữ liệu | Chờ xác nhận |
| Bàn giao dữ liệu | Cung cấp dữ liệu theo từng vai trò | Chờ thực hiện |

## 7. Kế hoạch bàn giao dữ liệu

| Thành viên | Vai trò | Dữ liệu bàn giao |
|---|---|---|
| Thành viên 1 | Data Engineer | Quản lý toàn bộ dữ liệu, metadata và phiên bản |
| Thành viên 2 | Pre-label Engineer | Train seed, validation, metadata và taxonomy |
| Thành viên 3 | Annotation & QC | Batch ảnh và nhãn pre-label từ Thành viên 2 |
| Thành viên 4 | Model Training | Dữ liệu đã QC, validation và test khi đánh giá |
| Thành viên 5 | Hard Case Mining | Pool, metadata và checkpoint mô hình từ Thành viên 4 |

Tất cả thành viên sử dụng chung cấu hình `config/classes.json` để đảm bảo nhất quán về tên class và class ID.

Không bàn giao nhãn gốc của train seed và pool cho người thực hiện pre-label hoặc gán nhãn. Tập test chỉ được cung cấp cho người phụ trách đánh giá theo quy trình đã thống nhất.

## 8. Phê duyệt phát hành dữ liệu

- [x] Kiểm tra số lượng ảnh nguồn.
- [x] Đối chiếu ảnh và annotation.
- [x] Kiểm tra và làm sạch dữ liệu.
- [x] Chuẩn hóa ảnh và taxonomy.
- [x] Phân chia dữ liệu đúng số lượng.
- [x] Kiểm tra phân bố 6 class.
- [x] Kiểm tra Data Leakage.
- [x] Tạo manifest và metadata.
- [ ] Kiểm tra thủ công 3 ảnh trùng có xung đột annotation.
- [ ] Xác minh nguồn, checksum và điều khoản sử dụng dữ liệu.
- [ ] Hoàn thành Git + DVC Local.
- [ ] Kiểm tra trạng thái DVC.
- [ ] Commit và tạo Git tag.
- [ ] Xác nhận không công bố ground truth và test cho người gán nhãn.
- [ ] Bàn giao dữ liệu cho các thành viên.
- [ ] Người kiểm duyệt xác nhận phát hành.

**Người phụ trách dữ liệu:** Trần Đức Hòa.

**Người kiểm duyệt:** [Bổ sung].

**Trạng thái cổng kiểm tra kỹ thuật:** PASS.

**Trạng thái phát hành:** Chờ hoàn tất quản lý phiên bản và phê duyệt bàn giao.

## 9. Kết luận

Pipeline Data Engineering đã thực hiện thành công quá trình thu thập, kiểm tra, làm sạch, chuẩn hóa và phân chia dữ liệu BDD100K.

Từ 80.000 ảnh đầu vào, hệ thống thu được 79.860 ảnh hợp lệ, tương ứng tỷ lệ 99,825%, với tổng cộng 1.455.350 bounding box thuộc 6 class mục tiêu.

Phương pháp Multi-label Group Stratified Split giúp duy trì phân bố class ổn định giữa các tập, với độ lệch lớn nhất chỉ 0,66 điểm phần trăm. Kết quả kiểm tra không phát hiện Data Leakage theo các tiêu chí filename, MD5 và Perceptual Hash.

Bộ dữ liệu đã vượt qua cổng kiểm tra chất lượng kỹ thuật và sẵn sàng chuyển sang bước quản lý phiên bản bằng Git + DVC Local.

Sau khi hoàn tất phê duyệt và bàn giao, đây sẽ là bộ dữ liệu nền tảng cho toàn bộ quy trình Human-in-the-Loop, bao gồm pre-label, kiểm duyệt annotation trên CVAT, huấn luyện mô hình, đánh giá hiệu suất và lựa chọn hard cases trong các vòng Active Learning tiếp theo.