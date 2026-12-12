# Hướng dẫn review và QC nhãn trên CVAT (v2)

Dành cho: reviewer và QC của nhóm, khi sửa nhãn nháp trên CVAT (bộ BDD100K 2K, 6 lớp).
Thay cho: `TV2_Prelabel/guideline/labeling_guideline_v1.0.md`. Bản v1 còn nhiều chỗ "[CẦN XÁC NHẬN]"; v2 chốt hết thành quy tắc.

**Mục tiêu:** nhãn của mình phải khớp cách BDD100K gán nhãn, vì model được chấm trên tập test bằng nhãn gốc của BDD. Gán "đẹp hơn BDD" mà khác quy ước vẫn bị tính là sai.

**Ba điều quan trọng nhất:**
1. **Phóng to hết cỡ ở nửa trên ảnh.** Đèn giao thông và biển báo trong nhãn gốc rất nhỏ (mục 4).
2. **Vẽ thêm biển báo.** Model nháp gần như không nhận ra biển báo: round 0 chỉ có 27 box biển báo cho 500 ảnh, trong khi nhãn gốc có khoảng 1.700.
3. **Mỗi vật đúng một box, đúng một lớp.** Không gán thứ ngoài 6 lớp.

---

## 1. Sáu lớp (id cố định)

| id | lớp | gán cho |
|---|---|---|
| 0 | car | xe con, SUV, taxi, xe van, minivan, xe cảnh sát/cứu thương cỡ xe con |
| 1 | bus | xe buýt, xe khách lớn, xe đưa đón học sinh |
| 2 | truck | xe tải mọi cỡ, xe bán tải (pickup), xe bồn, xe đầu kéo (chỉ phần đầu kéo) |
| 3 | traffic sign | mặt biển báo giao thông: biển cấm, biển hiệu lệnh, biển chỉ dẫn, biển tên đường |
| 4 | traffic light | từng hộp đèn giao thông, kể cả đèn cho người đi bộ |
| 5 | pedestrian | người đứng, đi bộ, chạy, ngồi ngoài đường |

## 2. Không bao giờ gán

Nếu nhãn nháp có box cho các trường hợp dưới đây thì **xoá box đó**.

| Nhóm | Ví dụ |
|---|---|
| Phương tiện ngoài 6 lớp | xe đạp, xe máy, tàu hoả, tàu điện, **rơ-moóc** (BDD có lớp trailer riêng), máy xúc, xe lu, xe nâng, máy kéo |
| Người đang đi xe | người đi xe đạp hoặc xe máy (BDD gọi là rider). Xoá luôn box pedestrian của họ |
| Người trong xe | tài xế, hành khách nhìn qua kính |
| Hình giả | người, xe, biển, đèn in trên áp phích, màn hình, thân xe buýt; tượng, ma-nơ-canh |
| Phản chiếu | bóng phản chiếu trên kính, mặt đường ướt, nắp capo (rất hay gặp ban đêm) |
| Xe gắn camera | nắp capo hoặc bảng điều khiển ở mép dưới ảnh |
| Đèn không phải đèn giao thông | đèn phanh, đèn xi-nhan, đèn đường, đèn trang trí, biển neon |
| Không phải biển giao thông | biển quảng cáo, bảng hiệu cửa hàng, biển số xe, vạch sơn trên mặt đường |

## 3. Quy tắc vẽ box

| # | Quy tắc |
|---|---|
| B1 | Box **ôm sát phần nhìn thấy được**: mép box chạm mép vật, lệch không quá khoảng 2 px khi phóng to. |
| B2 | Vật bị che một phần thì **chỉ vẽ phần nhìn thấy**, không đoán phần bị che. |
| B3 | Vật bị mép ảnh cắt thì vẽ đến sát mép ảnh. |
| B4 | **Một vật, một box, một lớp.** Thấy hai box chồng lên cùng một xe thì giữ box đúng lớp, xoá box kia. |
| B5 | Các vật chồng lên nhau thì box của chúng được chồng lên nhau. Đám đông: tách được người nào thì vẽ một box cho người đó. |
| B6 | Biển báo: box ôm **mặt biển**, không ôm cột. Nhiều biển trên một cột: mỗi biển một box. |
| B7 | Đèn giao thông: box ôm **hộp đèn**, không ôm cần đèn. Cụm nhiều hộp đèn: mỗi hộp một box. |
| B8 | Nhóm không dùng thuộc tính `occluded`, `truncated`, `light_color`. Để mặc định, **không bấm**. |

## 4. Vật nhỏ và xa: ngưỡng cụ thể

Số đo trên 300 ảnh val của nhãn gốc. "Cạnh ngắn" là cạnh nhỏ hơn của box, tính trên ảnh 1280×720.

| lớp | cạnh ngắn trung vị | box có cạnh ngắn < 15 px | box nhỏ nhất thường gặp |
|---|---|---|---|
| traffic light | 12,5 px | 63% | khoảng 6 px |
| traffic sign | 16,5 px | 43% | khoảng 7 px |
| pedestrian | 20 px | 29% | khoảng 9 px |
| car | 31 px | 19% | khoảng 10 px |
| truck | 59 px | 4% | khoảng 18 px |
| bus | 79 px | 2% | khoảng 22 px |

Từ đó có các quy tắc sau:
- **S1.** Vật còn **nhận ra được lớp khi phóng to** và có cạnh ngắn **≥ 6 px** thì **phải gán**, dù nhỏ đến đâu.
- **S2.** Dưới 6 px, hoặc phóng to vẫn không nhận ra lớp, thì không gán và không mất thời gian tìm.
- **S3.** Mỗi ảnh có trung bình khoảng 17 box. Ảnh của bạn có ít hơn 10 box ở cảnh phố đông thì nhiều khả năng đang sót: xem lại nửa trên ảnh.

## 5. Ca khó đã chốt

| Ca | Quyết định v2 |
|---|---|
| Xe bán tải (pickup) | truck |
| Xe van, minivan | car |
| Xe tải nhỏ dạng thùng (giống van, có cabin tách thùng) | truck |
| Xe đầu kéo + rơ-moóc | 1 box truck cho đầu kéo; rơ-moóc không gán |
| Xe khách nhỏ 12–16 chỗ | car nếu dáng van; bus nếu dáng xe buýt |
| Xe cảnh sát, cứu thương, cứu hoả | theo dáng: cỡ xe con → car; cỡ lớn → truck |
| Xe ban đêm chỉ thấy đèn | gán nếu còn thấy được đường viền thân xe; chỉ thấy 2 chấm đèn thì không gán |
| Người dắt xe đạp hoặc xe máy | pedestrian (box chỉ ôm người) |
| Người đi ván trượt, xe scooter đẩy chân, xe lăn, đẩy xe nôi | pedestrian |
| Người ngồi trên vỉa hè hoặc ghế đá | pedestrian |
| Đèn tắt, đèn chói, đèn nhấp nháy vàng | traffic light nếu thấy hộp đèn |
| Mặt bên hoặc mặt sau hộp đèn | traffic light nếu chắc chắn là hộp đèn giao thông |
| Đồng hồ đếm ngược ở đèn | không gán riêng |
| Biển tên đường, biển chỉ dẫn lớn trên giá long môn | traffic sign |
| Mặt sau biển báo | không gán |

Gặp ca không có trong bảng thì chọn lớp gần nhất theo hình dáng, rồi ghi vào kênh nhóm (ảnh + lý do). Lead bổ sung vào guideline và báo cho cả nhóm.

## 6. Quy trình của reviewer (stage annotation)

1. Mở job được giao trên CVAT. Job xếp sẵn ảnh có nhiều cảnh báo lên đầu.
2. Mỗi ảnh, làm **theo đúng thứ tự**:
   1. Đọc các **issue** do auto-QC gắn trên ảnh (bảng mục 8).
   2. **Xoá** box sai: thứ ngoài 6 lớp, phản chiếu, box trùng (mục 2, B4).
   3. **Đổi lớp** cho box sai lớp (mục 5).
   4. **Kéo lại** box lệch hoặc lỏng (B1–B3).
   5. **Vẽ thêm** box bị sót. Quét theo thứ tự: nửa trên ảnh (đèn, biển), hai bên đường (người, xe đỗ), xa đường chân trời (xe nhỏ).
3. Ảnh không có vật nào thì để trống.
4. Lưu thường xuyên (Ctrl+S). Xong cả job thì bấm **Finish the job** để chuyển sang QC.
5. Job bị QC trả về thì sửa đúng các issue QC ghi, rồi bấm Finish lại.

**Hiệu chuẩn trước khi làm thật (bắt buộc):** mỗi reviewer làm 10 ảnh đầu tiên của job rồi báo lead. Lead so 10 ảnh đó với nhãn gốc. Bạn chỉ làm tiếp khi không còn lỗi nặng (mục 7) lặp lại. Lead không gửi nhãn gốc cho reviewer, chỉ chỉ ra lỗi.

## 7. QC (stage validation): khi nào trả về

QC kiểm tra **mọi ảnh** trong job, không xem lướt. Với mỗi lỗi, tạo một **issue** trên đúng vị trí và ghi mã lỗi.

| Mã lỗi | Mức | Ví dụ |
|---|---|---|
| `missing_box` | nặng | sót vật thuộc 6 lớp có cạnh ngắn ≥ 6 px và nhận ra được |
| `wrong_class` | nặng | van gán truck, pickup gán car, rider gán pedestrian |
| `false_positive` | nặng | box cho phản chiếu, hình in, xe máy, rơ-moóc |
| `duplicate` | nặng | hai box trên một vật |
| `loose_box` | nặng nếu lệch > 1/4 cạnh vật, nhẹ nếu ít hơn | box thừa lề hoặc hụt |
| `missing_tiny` | nhẹ | sót vật gần ngưỡng 6 px hoặc rất mờ |

**Quyết định cho cả job:**
- **Trả về (Reject):** có **bất kỳ lỗi nặng nào**, hoặc có **từ 5 lỗi nhẹ trở lên** trong job.
- **Chấp nhận (Accept):** không có lỗi nặng và ít hơn 5 lỗi nhẹ. QC có thể tự sửa lỗi nhẹ trước khi Accept.
- Job bị trả lần thứ 2 cho cùng một loại lỗi: QC báo lead để kèm reviewer.

QC không được QC job do chính mình review (cấu hình đã chặn sẵn).

## 8. Cảnh báo của auto-QC: xử lý thế nào

Auto-QC chỉ **gợi ý**: phải nhìn ảnh rồi mới quyết.

| Cảnh báo | Nghĩa | Việc cần làm |
|---|---|---|
| `possible_missing_box` | model thấy một vật mà nhãn chưa có | kiểm tra; đúng vật thì vẽ thêm |
| `empty_but_model_sees` | ảnh trống nhưng model thấy nhiều vật | gần như chắc chắn đang sót: xem kỹ cả ảnh |
| `class_conflict` | model nghĩ là lớp khác | đối chiếu mục 5 |
| `overlap_diff_class` | hai box xe khác lớp chồng nhau | giữ một, xoá một (B4) |
| `duplicate_same_class` | hai box cùng lớp gần trùng | xoá một |
| `implausible_shape` | hình dạng vô lý (người nằm ngang, box quá to) | sửa hoặc xoá |
| `weak_evidence` | box chỉ có một model thấy, độ tin cậy thấp | kiểm tra kỹ, hay là phản chiếu |
| `tiny_box` | box rất nhỏ | giữ nếu đúng quy tắc S1 |

### Máy tự trả job về reviewer

Khi bạn bấm Finish, và cả khi QC Accept, máy kiểm tra lại cả job. Gặp các lỗi dưới đây thì job **tự quay về reviewer**, mỗi box lỗi có một issue `[auto-QC high]`. Sửa xong thì bấm Finish lại.

| Issue | Lỗi |
|---|---|
| `rotated_box` | box bị xoay (bản xuất YOLO sẽ âm thầm bỏ box này) |
| `tiny_box` | box có cạnh < 4 px, thường do bấm nhầm |
| `duplicate_box` | hai box cùng lớp gần trùng nhau (IoU ≥ 0,9) |
| `one_vehicle_two_classes` | car, bus, truck chồng lên nhau trên một xe (IoU ≥ 0,7) |

## 9. Kiểm tra nhanh trước khi bấm Finish

- [ ] Đã phóng to quét nửa trên ảnh tìm đèn và biển?
- [ ] Không còn box cho xe máy, xe đạp, rider, phản chiếu, rơ-moóc?
- [ ] Mỗi vật đúng một box?
- [ ] Pickup là truck, van là car?
- [ ] Đã xử lý hết issue của auto-QC trên ảnh?

## 10. Nhật ký thay đổi

- **v2 (11/12/2026):**
  - Chốt mọi mục "[CẦN XÁC NHẬN]" của v1, gom vào bảng mục 5.
  - Thêm ngưỡng kích thước đo từ nhãn gốc (mục 4).
  - Thêm tiêu chí trả về hoặc chấp nhận job cho QC (mục 7).
  - Thêm bảng xử lý cảnh báo auto-QC (mục 8) và vòng hiệu chuẩn 10 ảnh.
  - Máy tự trả job khi có box trùng, một xe hai lớp, hoặc box < 4 px (mục 8).
  - Bỏ dùng thuộc tính.
- v1: bản của TV2 (`TV2_Prelabel/guideline/labeling_guideline_v1.0.md`).
