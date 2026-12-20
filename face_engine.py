"""Phát hiện và nhận diện khuôn mặt bằng OpenCV (YuNet + SFace).

Quy trình:
    1. YuNet phát hiện khuôn mặt, trả về khung (x, y, w, h) và 5 điểm mốc.
    2. SFace căn chỉnh (align) khuôn mặt theo 5 điểm mốc về ảnh 112x112.
    3. SFace trích xuất vector đặc trưng 128 chiều, sau đó chuẩn hoá L2.
    4. So khớp bằng độ tương đồng cosine (= tích vô hướng của 2 vector đã chuẩn hoá)
       với tất cả vector mẫu trong CSDL; lấy mẫu giống nhất, nếu >= ngưỡng thì chấp nhận.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import numpy as np

import config

MIN_MODEL_BYTES = 100_000  # File nhỏ hơn thì nhiều khả năng là con trỏ Git LFS, không phải mô hình


def _safe_print(msg: str):
    """In ra console mà không lỗi khi console không hỗ trợ tiếng Việt (cp1252...)."""
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        print(msg.encode("ascii", "replace").decode("ascii"), flush=True)


def _download(urls, dest: Path, log=_safe_print):
    last_err = None
    for url in urls:
        tmp = dest.with_suffix(".part")
        try:
            log(f"Đang tải {dest.name} từ {url} ...")
            urllib.request.urlretrieve(url, tmp)
            if tmp.stat().st_size < MIN_MODEL_BYTES:
                raise RuntimeError("file tải về quá nhỏ, không phải mô hình ONNX")
            tmp.replace(dest)
            log(f"Đã tải xong {dest.name}")
            return
        except Exception as exc:  # thử URL tiếp theo
            last_err = exc
            if tmp.exists():
                tmp.unlink()
    raise RuntimeError(
        f"Không tải được {dest.name}: {last_err}\n"
        f"Hãy tải thủ công từ {urls[0]}\nrồi đặt vào thư mục {dest.parent}"
    )


def ensure_models(log=_safe_print):
    """Tự tải 2 mô hình ONNX nếu chưa có."""
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for path, urls in (
        (config.DETECTOR_MODEL, config.DETECTOR_URLS),
        (config.RECOGNIZER_MODEL, config.RECOGNIZER_URLS),
    ):
        if not (path.exists() and path.stat().st_size >= MIN_MODEL_BYTES):
            _download(urls, path, log)


def read_image(path) -> np.ndarray | None:
    """Đọc ảnh, hỗ trợ đường dẫn có dấu tiếng Việt trên Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image(path, image) -> bool:
    ok, buf = cv2.imencode(Path(path).suffix or ".jpg", image)
    if ok:
        buf.tofile(str(path))
    return ok


class FaceEngine:
    def __init__(self):
        if not hasattr(cv2, "FaceDetectorYN") or not hasattr(cv2, "FaceRecognizerSF"):
            raise RuntimeError("Phiên bản OpenCV quá cũ. Cần opencv-python >= 4.8")
        self.detector = cv2.FaceDetectorYN.create(
            str(config.DETECTOR_MODEL), "", (320, 320),
            config.DETECT_SCORE_THRESHOLD, 0.3, 5000,
        )
        self.recognizer = cv2.FaceRecognizerSF.create(str(config.RECOGNIZER_MODEL), "")
        self._input_size = None
        self.known_ids: list[str] = []
        self.known_matrix = np.empty((0, 128), dtype=np.float32)

    # ------------------------------------------------------------ Phát hiện
    def detect(self, image: np.ndarray):
        """Trả về danh sách khuôn mặt, mỗi phần tử là mảng 15 số của YuNet
        (x, y, w, h, 5 cặp toạ độ điểm mốc, điểm tin cậy). Sắp xếp từ lớn đến nhỏ."""
        h, w = image.shape[:2]
        if self._input_size != (w, h):
            self.detector.setInputSize((w, h))
            self._input_size = (w, h)
        _, faces = self.detector.detect(image)
        if faces is None:
            return []
        faces = [f for f in faces if min(f[2], f[3]) >= config.MIN_FACE_SIZE]
        faces.sort(key=lambda f: f[2] * f[3], reverse=True)
        return faces

    # ------------------------------------------------------------ Đặc trưng
    def align(self, image, face) -> np.ndarray:
        return self.recognizer.alignCrop(image, face)

    def feature_from_aligned(self, aligned) -> np.ndarray:
        feat = self.recognizer.feature(aligned).flatten().astype(np.float32)
        norm = np.linalg.norm(feat)
        return feat / norm if norm > 0 else feat

    def embed(self, image, face) -> np.ndarray:
        return self.feature_from_aligned(self.align(image, face))

    # ------------------------------------------------------------ So khớp
    def set_known(self, ids, matrix):
        self.known_ids = list(ids)
        self.known_matrix = np.asarray(matrix, dtype=np.float32).reshape(-1, 128)

    def identify(self, feature) -> tuple[str | None, float]:
        """Trả về (mã SV, điểm tương đồng). Mã SV = None nếu không ai vượt ngưỡng."""
        if not self.known_ids:
            return None, 0.0
        scores = self.known_matrix @ feature
        idx = int(np.argmax(scores))
        best = float(scores[idx])
        if best >= config.MATCH_THRESHOLD:
            return self.known_ids[idx], best
        return None, best
