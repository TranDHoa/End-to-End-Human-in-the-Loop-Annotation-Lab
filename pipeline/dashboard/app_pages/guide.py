import streamlit as st

st.title("Hướng dẫn sử dụng", anchor=False)

left, right = st.columns(2, gap="large")
with left:
    with st.container(border=True):
        st.subheader(":material/desktop_windows: Mở và tắt UI", anchor=False)
        st.markdown(
            "- **Mở:** nhấp đúp biểu tượng **Pipeline dashboard** (dữ liệu thật) hoặc **Pipeline dashboard (ban thu)** "
            "trên Desktop. Một cửa sổ đen thu nhỏ chạy máy chủ, rồi UI mở thành một cửa sổ riêng toàn màn hình.\n"
            "- **Tắt:** đóng cửa sổ UI, rồi đóng cửa sổ đen *Pipeline dashboard server* ở thanh taskbar.\n"
            "- **Toàn màn hình hẳn:** nhấn `F11` trong cửa sổ UI.\n"
            "- **Đổi dữ liệu đang xem:** nút **Thư mục** ở góc trên.\n"
            "- UI chỉ mở được trên máy này (127.0.0.1), không lộ ra mạng hay tunnel.")
    with st.container(border=True):
        st.subheader(":material/view_quilt: Các trang", anchor=False)
        st.markdown(
            "- **Tổng quan:** vòng lặp đang ở đâu, **việc cần làm tiếp theo** (kèm lệnh để chép), tiến độ và điều kiện dừng.\n"
            "- **Tiến trình:** mỗi round một hàng theo thời gian, bước nào lâu, thời gian GPU trên Kaggle.\n"
            "- **Model:** mAP mỗi round, mức tăng so với ngưỡng dừng, AP từng lớp, round tốt nhất, final test.\n"
            "- **Dữ liệu:** ảnh đi từ pool tới tập train ra sao, người sửa nhãn máy bao nhiêu, vì sao chọn ảnh khó, "
            "các phiên bản dữ liệu (tag `al-round-NN`).")
    with st.container(border=True):
        st.subheader(":material/palette: Màu trong biểu đồ vòng lặp", anchor=False)
        st.markdown(
            ":green-badge[Xong] bước đã làm xong · :blue-badge[Đang chạy] máy đang làm · "
            ":yellow-badge[Chờ người] chờ review/QC hoặc lead approve · :orange-badge[Chờ lệnh] không có `watch` "
            "nào chạy · :red-badge[Lỗi] xem khung *Việc cần làm tiếp theo* · :gray-badge[Chưa tới]")

with right:
    with st.container(border=True):
        st.subheader(":material/terminal: Lệnh của lead", anchor=False)
        st.caption("Chạy trong PowerShell, ở thư mục pipeline (thật: thư mục repo; thử: .work\\pipeline_trial), "
                   "sau khi bật .venv. Trang Tổng quan luôn ghi sẵn lệnh cần chạy lúc đó.")
        st.code("python pipeline/run_pipeline.py watch", language="powershell")
        st.caption("Để máy tự chạy cả vòng lặp; tự chờ khi cần người. Để cửa sổ này mở.")
        st.code("python pipeline/run_pipeline.py approve --round N", language="powershell")
        st.caption("Duyệt export sau khi QC chấp nhận hết round N.")
        st.code("python pipeline/run_pipeline.py run", language="powershell")
        st.caption("Chạy ngay một lần (thử lại sau lỗi).")
        st.code("python pipeline/run_pipeline.py continue", language="powershell")
        st.caption("Sau khi vòng lặp dừng và bạn đã tăng stop.max_rounds.")
    with st.container(border=True):
        st.subheader(":material/route: Một round đi thế nào", anchor=False)
        st.markdown(
            "1. **Máy gán nhãn** các ảnh được chọn.\n"
            "2. **Đưa vào CVAT**, chia job cho reviewer.\n"
            "3. **Review + QC:** reviewer sửa nhãn, người QC kiểm; QC trả lại thì job về đúng reviewer đó.\n"
            "4. **Lead approve** rồi export.\n"
            "5. **Release:** dữ liệu thành phiên bản `al-round-NN` (Git + DVC).\n"
            "6. **Kaggle:** train 2 model từ round tốt nhất, chấm pool, chọn ảnh khó cho round sau.\n"
            "7. **Kiểm tra dừng:** đủ round, mAP không tăng nữa, hoặc hết pool thì dừng và chạy final test một lần.")
