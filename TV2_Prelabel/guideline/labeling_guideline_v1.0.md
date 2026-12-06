# M50 – Guideline gán nhãn bbox (v1)

Phạm vi: sửa và duyệt nhãn nháp trên CVAT cho BDD100K, 6 class. Mục tiêu: nhãn của người **khớp quy ước ground truth (GT) của BDD100K**, vì test được chấm bằng GT đó.

> Các quy tắc đánh dấu **[GT]** được rút ra từ việc xem khoảng 30 ảnh GT của tập val, nên chưa phải số liệu thống kê đầy đủ. Mục **[CẦN XÁC NHẬN]** vẫn còn mở.

## 1. Class (thứ tự cố định, không đổi)
| id | class | gán khi |
|---|---|---|
| 0 | car | xe con, SUV, taxi, **van** [GT] |
| 1 | bus | xe buýt |
| 2 | truck | xe tải, xe chở hàng, xe đầu kéo |
| 3 | traffic sign | biển báo giao thông |
| 4 | traffic light | mỗi hộp đèn giao thông (kể cả đèn cho người đi bộ) |
| 5 | pedestrian | người đi bộ (BDD "person") |

## 2. Không gán (ngoài 6 class hoặc không phải vật thật)
Nguyên tắc: chỉ gán vật **thật, nằm trong 6 class, và còn nhận ra được**. Gặp trường hợp dưới đây thì **không vẽ box**; nếu nháp đã có box thì **xoá**.

| Nhóm | Không gán | Ghi chú |
|---|---|---|
| Ngoài class | xe đạp, xe máy, xe scooter, xích lô, xe ba bánh, tàu hoả, tàu điện | BDD gán riêng (rider, bike, motor, train), nhóm không dùng |
| Người đi xe | **rider** (người ngồi hoặc đạp xe đạp, xe máy): **xoá box pedestrian** | Người dắt xe hoặc đứng cạnh xe vẫn là pedestrian. **[CẦN XÁC NHẬN]** người đi scooter, ván trượt, xe lăn |
| Người trong xe | tài xế, hành khách nhìn thấy qua kính | không phải pedestrian |
| Hình giả | tượng, ma-nơ-canh, người trên áp phích, màn hình LED, hình dán trên thân xe | cả xe, biển, đèn vẽ hoặc in trên vật khác |
| Phản chiếu | bóng xe, người, đèn trên kính cửa hàng, kính chắn gió, mặt đường ướt, nắp capo | thường là box thừa ban đêm |
| Xe của mình | nắp capo, bảng điều khiển của xe gắn camera | không phải xe khác |
| Xe không có class | máy xúc, xe lu, xe nâng, máy kéo | **[CẦN XÁC NHẬN]** có coi là truck không |
| Vật bị che gần hết | chỉ còn lộ một phần quá nhỏ, không đoán nổi class | phần lộ rõ vẫn gán, xem mục 3 |
| Vật không thấy gì | phóng to vẫn không thấy gì và nháp không có dấu hiệu | xem mục 4 |
| Đèn không phải đèn giao thông | đèn phanh, đèn xi-nhan, đèn đường, đèn trang trí, biển neon, đèn báo đường sắt | **[CẦN XÁC NHẬN]** mặt sau hộp đèn giao thông, đèn nhấp nháy vàng, đèn đếm ngược |
| Không phải biển giao thông | biển quảng cáo, bảng hiệu cửa hàng, vạch sơn trên mặt đường, biển số xe, mặt sau biển | **[CẦN XÁC NHẬN]** biển tên đường và biển chỉ dẫn lớn trên cổng chui |

Khi nghi ngờ: nếu phóng to vẫn không chắc đó là vật thuộc 6 class thì **không gán** (mục 3, quy tắc 6) và đánh dấu `uncertain` nếu vẫn quyết định giữ.

## 3. Quy tắc vẽ box
1. Box sát vật thể nhìn thấy, không chừa lề thừa.
2. Mỗi vật một box và một class. Khi nháp có hai box lên cùng một vật (ví dụ car + truck), giữ box đúng class và xoá box còn lại.
3. Vật bị che một phần: vẽ phần nhìn thấy. **[CẦN XÁC NHẬN: hay ước đoán cả phần bị che? Chọn một quy tắc và thống nhất.]**
4. Vật bị cắt ở mép ảnh: vẽ đến mép ảnh.
5. Các vật chồng nhau thì box được phép chồng.
6. Không gán vật không chắc chắn là class nào.

## 4. Vật nhỏ và xa [GT]
- GT của BDD gán **cả xe và vật rất nhỏ ở xa**. Vì vậy **không bỏ vật nhỏ** chỉ vì nhỏ: nếu còn nhận ra là xe, người hay đèn thì gán.
- GT đôi khi có box mà **phóng to lên cũng không thấy rõ**. Với trường hợp này **không cần đoán và không mất thời gian tìm**. Nếu nháp đã có box ở đó và còn dấu hiệu của vật thể, giữ lại. Nếu không thấy gì, xoá.
- Hệ quả cần ghi vào báo cáo: GT chứa các box mà người và model đều khó thấy, nên recall tối đa bị chặn trên. Nên báo cáo mAP theo cỡ vật (nhỏ, vừa, lớn) bên cạnh mAP tổng.

## 5. Quy tắc riêng từng class
Bảng ghi: **gán**, **không gán**, **ca khó**. `[GT]` nghĩa là suy ra từ GT val.

### car (id 0)
- **Gán**: xe con, SUV, taxi, **van** [GT], xe đậu bên đường, xe ngược chiều, xe ở xa.
- **Không gán**: xe chỉ thấy phản chiếu; hình xe in trên vật khác.
- **Ca khó**: bán tải (pickup) tạm coi là car **[CẦN XÁC NHẬN]**; xe cứu thương, xe cảnh sát theo hình dáng (xe con thì car, xe lớn thì truck hoặc bus); xe ban đêm chỉ thấy đèn thì gán nếu còn đoán được thân xe.

### bus (id 1)
- **Gán**: xe buýt chở khách, xe buýt nhỏ trông như bus, xe đưa đón học sinh.
- **Không gán**: hình trên bảng quảng cáo.
- **Ca khó**: xe buýt hai tầng vẫn là một box; xe khách nhỏ giống van thì là car.

### truck (id 2)
- **Gán**: xe tải, xe chở hàng, xe đầu kéo, xe bồn, xe thùng.
- **Ca khó**: xe đầu kéo kèm rơ-moóc, box xe kéo là truck còn rơ-moóc **[CẦN XÁC NHẬN]** (một box chung hay hai box); xe tải nhỏ kiểu van là car.

### traffic sign (id 3)
- **Gán**: biển báo giao thông trên cột hoặc treo, nhìn thấy mặt biển. Box ôm mặt biển, không ôm cột.
- **Không gán**: mặt sau biển, biển quảng cáo, biển cửa hàng, vạch sơn trên đường, biển in trên xe.
- **Ca khó**: nhiều biển cùng một cột thì **một biển một box**; biển rất nhỏ ở xa theo mục 4; biển STOP là biển model hay nhận ra nhất nhưng vẫn phải thêm các biển còn lại.

### traffic light (id 4)
- **Gán** [GT]: mỗi hộp đèn là **một box riêng**; cụm nhiều đèn đứng gần nhau thì nhiều box; **đèn cho người đi bộ cũng gán**. Không gán theo màu, màu ghi ở thuộc tính (nếu job yêu cầu).
- **Không gán**: đèn xe, đèn đường, đèn trang trí, đèn neon, đèn báo đường sắt.
- **Ca khó**: đèn tắt hoặc quá sáng nhưng còn thấy hộp đèn thì gán; mặt sau hộp đèn và đèn nhấp nháy vàng **[CẦN XÁC NHẬN]**.

### pedestrian (id 5)
- **Gán** [GT]: người đứng, đi bộ, ngồi bệt, người dắt xe (chỉ box người), người kéo vali, đẩy xe nôi.
- **Không gán**: rider (xoá box), người trong xe, tượng, hình người trên áp phích.
- **Ca khó**: đám đông chặt thì gán từng người nhìn thấy rõ, người còn lại gán nếu tách được; **[CẦN XÁC NHẬN]** người đi scooter, ván trượt, xe lăn.

### Chung cho car / truck / bus
- Khi hai class cùng hợp lý, chọn class có đặc điểm thị giác rõ hơn và ghi lại ca khó để bổ sung guideline.

## 6. Thuộc tính (attributes) và quy trình với nhãn nháp trên CVAT
Chỉ dùng thuộc tính khi thật sự cần, vì mỗi lần bấm tốn thời gian và ảnh hưởng chỉ số "annotation time saved".

| Thuộc tính | Áp dụng | Khi nào bật |
|---|---|---|
| `occluded` (có sẵn trong CVAT) | mọi class | vật bị che đáng kể, theo quy tắc mục 3 |
| `truncated` | car, bus, truck, pedestrian | vật bị cắt bởi mép ảnh |
| `uncertain` | mọi class | box dựa trên dấu hiệu mờ, xa, phóng to vẫn không chắc; dùng để thống kê `missing_tiny` |
| `light_color` | traffic light | chỉ khi job yêu cầu; mặc định `unknown` |

Mặc định mọi thuộc tính là tắt, nên **chỉ bấm khi đúng**. Nhãn nháp từ model luôn có mặc định này. Lưu ý: xuất YOLO của CVAT **không giữ thuộc tính**; muốn giữ phải xuất định dạng "CVAT for images" (hoặc COCO). **[CẦN XÁC NHẬN với TV3/TV4]** có dùng thuộc tính ở downstream không; nếu không thì dùng `cvat_labels_minimal.json` (không thuộc tính).

Quy trình mỗi ảnh: (1) xoá box sai class hoặc không có vật thể, (2) kéo lại box lệch, (3) thêm box bị sót, (4) đổi class nếu sai, (5) bật thuộc tính nếu đúng điều kiện. Ảnh không có vật thể thì để trống.

## 7. Lỗi hay gặp của nháp (quan sát trên 20 ảnh thử)
- **Không có traffic sign nào**: model COCO không có class này, nên phải thêm tay toàn bộ biển. Đây là phần tốn thời gian nhất.
- **Hai box lên cùng một xe với class khác nhau** (car + truck, bus + truck): xoá box thừa. Script đã tự loại phần lớn, nhưng vẫn kiểm tra.
- **Sót traffic light**: đèn nhỏ, đèn quá sáng, ban đêm, cụm đèn đứng gần nhau, và đèn cho người đi bộ. Kiểm tra kỹ phần trên của ảnh.
- **Sót xe**: xe xa, xe ban đêm tối nhưng vẫn nhìn thấy, xe ở rìa ảnh.
- **Sót pedestrian** ở xa hoặc vùng đông người.
- **Nhầm class phương tiện**: van bị gán truck hoặc bus (phải là car), xe lớn bị gán lẫn bus và truck, xe tải nhỏ bị gán car.
- **Box thừa do phản chiếu và ánh sáng** (rất hay gặp ban đêm): phản chiếu trên kính chắn gió hoặc nắp capo (thường thành `car` nhỏ ở sát đáy ảnh), cửa kính cửa hàng và biển hiệu neon (thành `bus`, `light` hoặc `car`). Xoá các box này.
- **Box chưa ôm hết xe**: kéo rộng cho khớp vật thể, đặc biệt với xe đậu sát nhau.
- **Xe ngược chiều ở xa** hoặc xe ban đêm chỉ thấy đèn: hay bị bỏ sót, kiểm tra kỹ.
- **Cụm đèn giao thông** đôi khi bị gộp thành một box: tách theo từng hộp đèn (mục 5).
- **Biển STOP** thường là biển duy nhất model nhận được. Vẫn kiểm tra và thêm các biển khác.

## 8. Rubric review (người thứ hai)
Mỗi ảnh ghi `error_type` nếu có lỗi:
- Lỗi nặng (chặn duyệt): `missing_box`, `wrong_class`, `false_positive`, `rule_violation`.
- Lỗi nhẹ (ghi nhận, vẫn duyệt): `loose_box`, `duplicate`, `missing_tiny` (sót vật rất nhỏ hoặc không thấy rõ dù đã phóng to, xem mục 4).
Ảnh được duyệt khi không còn lỗi nặng.

## 9. Ghi thời gian (cho chỉ số "annotation time saved")
Mỗi người ghi `time_sec` cho mỗi ảnh hoặc mỗi job. Thống nhất cách đo trước khi bắt đầu.

## 10. Nhật ký thay đổi
- v0: bản nháp đầu tiên.
- v1.1: chi tiết hoá mục 2 (không gán), mục 5 (từng class) và thêm thuộc tính (mục 6).
- v1: cập nhật theo GT của val (đèn nhiều box, đèn người đi bộ được gán, van là car, vật nhỏ xa vẫn gán) và 20 ảnh nháp thử (các lỗi hay gặp, rubric thêm `missing_tiny`).