"""Cấu hình chung cho hệ thống điểm danh bằng nhận diện khuôn mặt."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
FACES_DIR = DATA_DIR / "faces"        # Ảnh khuôn mặt mẫu đã căn chỉnh của từng SV
EXPORT_DIR = DATA_DIR / "exports"     # Báo cáo xuất ra CSV / Excel
DB_PATH = DATA_DIR / "attendance.db"

# ----------------------------- Camera -----------------------------
CAMERA_INDEX = 0          # 0 = webcam mặc định; đổi thành 1, 2... nếu dùng camera rời
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
MIRROR = True             # Lật ảnh như gương cho dễ nhìn

# ----------------------------- Mô hình ----------------------------
# YuNet: phát hiện khuôn mặt + 5 điểm mốc (mắt, mũi, miệng)
# SFace: trích xuất vector đặc trưng 128 chiều để so khớp khuôn mặt
DETECTOR_MODEL = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
RECOGNIZER_MODEL = MODEL_DIR / "face_recognition_sface_2021dec.onnx"
DETECTOR_URLS = [
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
]
RECOGNIZER_URLS = [
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
]

# ----------------------------- Nhận diện ---------------------------
DETECT_SCORE_THRESHOLD = 0.85   # Độ tin cậy tối thiểu để coi là khuôn mặt
MIN_FACE_SIZE = 60              # Bỏ qua khuôn mặt nhỏ hơn (pixel) - quá xa camera
MATCH_THRESHOLD = 0.40          # Ngưỡng cosine (OpenCV khuyến nghị 0.363). Tăng => khắt khe hơn
CONFIRM_FRAMES = 5              # Phải nhận ra liên tiếp N khung hình mới ghi nhận (chống nhận nhầm)

# ----------------------------- Điểm danh ---------------------------
EVENT_COOLDOWN_SEC = 5          # Sau mỗi lần xử lý 1 SV, chờ bấy nhiêu giây mới xét lại
MIN_GAP_SECONDS = 60            # Khoảng cách tối thiểu giữa 2 lượt (VÀO -> RA) của cùng 1 SV
DEFAULT_LATE_MINUTES = 15       # Số phút cho phép đến muộn
DEFAULT_SESSION_MINUTES = 90    # Thời lượng mặc định của một buổi học

# ----------------------------- Đăng ký -----------------------------
SAMPLES_PER_STUDENT = 20        # Số mẫu khuôn mặt chụp khi đăng ký
SAMPLE_INTERVAL_SEC = 0.25      # Khoảng cách giữa 2 lần chụp mẫu
SAVED_CROPS_PER_STUDENT = 5     # Số ảnh mẫu lưu lại ra đĩa để tham khảo

# Font hỗ trợ tiếng Việt để vẽ tên lên khung hình
FONT_CANDIDATES = [
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
]
FONT_SIZE = 18
