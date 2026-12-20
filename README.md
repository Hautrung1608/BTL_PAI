# Hệ thống điểm danh vào/ra lớp học bằng nhận diện khuôn mặt

Chương trình dùng webcam để nhận diện sinh viên và tự ghi **giờ vào** và **giờ ra** lớp. Từ đó nó tính ai có mặt, vắng, đi muộn hay về sớm, rồi xuất báo cáo ra CSV hoặc Excel.

## 1. Cài đặt

Yêu cầu: Python 3.9 trở lên (khi cài, tick ô **Add python.exe to PATH**) và một webcam.

```bash
pip install -r requirements.txt
python app.py
```

Trên Windows có thể bấm đúp `run.bat`: lần đầu nó tự tạo môi trường ảo `.venv` và cài thư viện.

Lần chạy đầu tiên, chương trình tự tải 2 mô hình ONNX (khoảng 37 MB) vào thư mục `models/`. Nếu máy không có mạng, hãy tải thủ công từ [opencv_zoo](https://github.com/opencv/opencv_zoo) hai file sau rồi đặt vào `models/`:
- `face_detection_yunet_2023mar.onnx`
- `face_recognition_sface_2021dec.onnx`

## 2. Sử dụng

1. **Tab "Đăng ký sinh viên"**
   - Nhập mã SV, họ tên, lớp rồi bấm **Chụp mẫu từ camera**.
   - Nhìn thẳng vào camera và xoay nhẹ đầu. Chương trình chụp 20 mẫu.
   - Có thể dùng **Thêm từ ảnh...** để lấy khuôn mặt từ các file ảnh có sẵn.
   - Đăng ký lại cùng mã SV sẽ bổ sung thêm mẫu cho SV đó.
   - Nếu khuôn mặt giống một SV khác đã có trong CSDL, chương trình sẽ hỏi lại trước khi lưu.
2. **Tab "Điểm danh"**
   - Nhập tên môn học, lớp, giờ bắt đầu và kết thúc, số phút cho phép muộn.
   - Chọn chế độ camera:
     - *Tự động*: dùng một camera ở cửa. Lần đầu nhận ra một SV là VÀO, lần sau là RA, lần sau nữa là VÀO lại.
     - *Chỉ VÀO* hoặc *Chỉ RA*: dùng khi có hai camera riêng cho lối vào và lối ra (chạy hai máy, cùng chung thư mục `data/`).
   - Bấm **Bắt đầu điểm danh**. Màu khung quanh khuôn mặt có ý nghĩa như sau:
     - Đỏ: không nhận ra.
     - Vàng: đang xác nhận.
     - Xanh dương: vừa ghi nhận lượt vào/ra.
3. **Tab "Báo cáo"**
   - Chọn buổi học để xem danh sách. Dòng đỏ là SV vắng, dòng vàng là SV đi muộn hoặc về sớm.
   - Bấm **Xuất CSV** hoặc **Xuất Excel**. File được lưu trong `data/exports/`.

## 3. Nguyên lý hoạt động

```
Camera ─► YuNet (phát hiện mặt + 5 điểm mốc) ─► Căn chỉnh 112x112 ─► SFace (vector 128 chiều)
        ─► So khớp cosine với CSDL ─► Nhận ra liên tiếp 5 khung hình ─► Ghi lượt VÀO / RA
```

| Bước | Kỹ thuật |
|---|---|
| Phát hiện khuôn mặt | **YuNet** (CNN nhẹ, `cv2.FaceDetectorYN`): trả về khung và 5 điểm mốc (2 mắt, mũi, 2 khoé miệng) |
| Căn chỉnh | Biến đổi affine theo 5 điểm mốc, đưa khuôn mặt về ảnh 112×112 thẳng hàng |
| Trích đặc trưng | **SFace** (`cv2.FaceRecognizerSF`, huấn luyện với hàm mất mát sigmoid-constrained hypersphere loss): vector 128 chiều, chuẩn hoá L2 |
| Nhận dạng | Độ tương đồng cosine với mọi mẫu đã lưu. Lấy mẫu giống nhất; nếu ≥ `MATCH_THRESHOLD` (0.40) thì chấp nhận, ngược lại là "Không xác định" |
| Chống nhận nhầm | Phải nhận ra cùng một người trong `CONFIRM_FRAMES` = 5 khung hình liên tiếp. Hai lượt của một SV phải cách nhau tối thiểu `MIN_GAP_SECONDS` = 60 giây |
| Quy tắc vào/ra | Đi muộn nếu lượt VÀO đầu tiên trễ quá số phút cho phép. Về sớm nếu lượt cuối là RA và trước giờ kết thúc. SV không có lượt VÀO nào bị tính là vắng |

## 4. Cấu trúc mã nguồn

| File | Nội dung |
|---|---|
| `app.py` | Giao diện Tkinter, luồng đọc camera, vòng lặp nhận diện |
| `face_engine.py` | Tải mô hình, phát hiện, trích đặc trưng, so khớp khuôn mặt |
| `attendance.py` | Nghiệp vụ: quyết định VÀO/RA, tính muộn/sớm, lập báo cáo, xuất CSV/Excel |
| `database.py` | SQLite gồm các bảng `students`, `embeddings`, `sessions`, `events` |
| `config.py` | Toàn bộ tham số (camera, ngưỡng, thời gian…) |
| `test_attendance.py` | Kiểm thử logic điểm danh: `python -m unittest test_attendance -v` |

Cơ sở dữ liệu nằm ở `data/attendance.db`. Ảnh mẫu khuôn mặt của từng SV nằm ở `data/faces/<mã SV>/`.

## 5. Tinh chỉnh

- Hay nhận nhầm người: tăng `MATCH_THRESHOLD` (ví dụ 0.45–0.5) hoặc tăng `CONFIRM_FRAMES`.
- Hay báo "Không xác định" với SV đã đăng ký: đăng ký thêm mẫu trong điều kiện ánh sáng thực tế của lớp, hoặc giảm ngưỡng xuống khoảng 0.37.
- Camera rời: đổi `CAMERA_INDEX` thành 1 hoặc 2.

## 6. Hạn chế và hướng phát triển

- Chưa có **chống giả mạo** (liveness detection): dùng ảnh in hoặc điện thoại vẫn có thể qua được. Có thể bổ sung kiểm tra chớp mắt, mô hình anti-spoofing, hoặc camera độ sâu.
- So khớp tuyến tính với mọi mẫu chỉ phù hợp với vài nghìn SV. Với quy mô lớn hơn nên dùng chỉ mục vector như FAISS.
- Độ chính xác giảm khi thiếu sáng, đeo khẩu trang hoặc quay mặt nghiêng nhiều.
