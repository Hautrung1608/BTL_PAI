"""HỆ THỐNG ĐIỂM DANH VÀO/RA LỚP HỌC BẰNG NHẬN DIỆN KHUÔN MẶT

Chạy:  python app.py
Giao diện gồm 3 tab:
    1. Điểm danh   - mở buổi học, camera tự nhận diện và ghi lượt VÀO / RA
    2. Đăng ký SV  - thêm sinh viên, chụp mẫu khuôn mặt từ camera hoặc từ ảnh
    3. Báo cáo     - xem danh sách có mặt / vắng / muộn / về sớm, xuất CSV, Excel
"""
from __future__ import annotations

import os
import sys
import threading
import time
import tkinter as tk
from datetime import datetime, timedelta
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

import config
from attendance import (EVENT_LABEL, MODE_AUTO, MODE_IN, MODE_OUT, REPORT_COLUMNS,
                        AttendanceService, parse_ts, status_tag)
from database import Database
from face_engine import FaceEngine, ensure_models, read_image, write_image

GREEN, RED, YELLOW, BLUE = (40, 200, 80), (230, 60, 60), (240, 190, 30), (60, 140, 240)
TAB_ATTEND, TAB_REGISTER, TAB_REPORT = 0, 1, 2
CAPTURE_TEXT = "Chụp mẫu từ camera"
BOLD = ("Segoe UI", 10, "bold")


def load_font():
    for path in config.FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, config.FONT_SIZE)
        except OSError:
            continue
    return ImageFont.load_default()


def to_box(face):
    """Lấy (x, y, w, h) dạng số nguyên Python từ dòng kết quả của YuNet."""
    return tuple(int(v) for v in face[:4])


def beep():
    try:
        import winsound
        winsound.MessageBeep(winsound.MB_OK)
    except Exception:
        pass


def make_tree(parent, columns, widths, headings=None, **kw):
    """Tạo Treeview dạng bảng kèm thanh cuộn dọc."""
    tree = ttk.Treeview(parent, columns=columns, show="headings", **kw)
    for col, text, width in zip(columns, headings or columns, widths):
        tree.heading(col, text=text)
        tree.column(col, width=width, anchor=tk.W)
    sb = ttk.Scrollbar(parent, orient=tk.VERTICAL, command=tree.yview)
    tree.configure(yscrollcommand=sb.set)
    tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    sb.pack(side=tk.RIGHT, fill=tk.Y)
    return tree


class Camera:
    """Đọc camera trong luồng riêng để giao diện không bị giật."""

    def __init__(self, index: int):
        self.frame = None
        self.lock = threading.Lock()
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if os.name == "nt" else None
        if self.cap is None or not self.cap.isOpened():
            self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Không mở được camera số {index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            with self.lock:
                self.frame = cv2.flip(frame, 1) if config.MIRROR else frame

    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def stop(self):
        self.running = False
        time.sleep(0.1)
        self.cap.release()


class App(tk.Tk):
    def __init__(self, engine: FaceEngine):
        super().__init__()
        self.title("Điểm danh vào/ra lớp học bằng nhận diện khuôn mặt")
        self.geometry("1280x720")
        self.minsize(1100, 640)

        self.db = Database()
        self.service = AttendanceService(self.db)
        self.engine = engine
        self.font = load_font()
        self.students: dict[str, dict] = {}
        self.session_ids: list[int] = []

        # Trạng thái điểm danh
        self.session = None
        self.hits: dict[str, int] = {}                      # số khung hình liên tiếp nhận ra SV
        self.last_attempt: dict[str, float] = {}
        self.face_msgs: dict[str, tuple[str, float]] = {}   # thông báo hiện cạnh khuôn mặt

        # Trạng thái đăng ký
        self.capturing = False
        self.reg_features: list[np.ndarray] = []
        self.reg_crops: list[np.ndarray] = []
        self.last_capture = 0.0

        self._build_ui()
        self.reload_known()
        try:
            self.camera = Camera(config.CAMERA_INDEX)
        except RuntimeError as exc:
            self.camera = None
            messagebox.showwarning("Camera", f"{exc}.\nVẫn có thể đăng ký từ ảnh và xem báo cáo.")

        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(30, self.update_loop)

    # ================================================================ GIAO DIỆN
    def _build_ui(self):
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Treeview", rowheight=24)
        style.configure("Big.TButton", font=BOLD)

        left = ttk.Frame(self, padding=8)
        left.pack(side=tk.LEFT, fill=tk.Y)
        self.photo = ImageTk.PhotoImage(Image.new("RGB", (config.FRAME_WIDTH, config.FRAME_HEIGHT)))
        self.video_label = tk.Label(left, bg="black", image=self.photo)
        self.video_label.pack()
        self.status_var = tk.StringVar(value="Sẵn sàng")
        self.info_var = tk.StringVar()
        ttk.Label(left, textvariable=self.status_var, font=("Segoe UI", 11, "bold"),
                  wraplength=config.FRAME_WIDTH).pack(pady=6, anchor=tk.W)
        ttk.Label(left, textvariable=self.info_var).pack(anchor=tk.W)

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8), pady=8)
        for build, text in ((self._build_attend_tab, "Điểm danh"),
                            (self._build_register_tab, "Đăng ký sinh viên"),
                            (self._build_report_tab, "Báo cáo")):
            tab = ttk.Frame(self.notebook, padding=10)
            build(tab)
            self.notebook.add(tab, text=f"  {text}  ")
        self.notebook.bind("<<NotebookTabChanged>>", self.on_tab_changed)

    @staticmethod
    def _field(form, row, label, widget, col=0, **grid):
        ttk.Label(form, text=label).grid(row=row, column=col, sticky=tk.W, pady=2, padx=(0, 4))
        widget.grid(row=row, column=col + 1, sticky=tk.W, **grid)
        return widget

    def _build_attend_tab(self, tab):
        now = datetime.now()
        self.var_sess_name = tk.StringVar(value="Môn học")
        self.var_sess_class = tk.StringVar()
        self.var_start = tk.StringVar(value=now.strftime("%H:%M"))
        self.var_end = tk.StringVar(
            value=(now + timedelta(minutes=config.DEFAULT_SESSION_MINUTES)).strftime("%H:%M"))
        self.var_late = tk.IntVar(value=config.DEFAULT_LATE_MINUTES)
        self.var_mode = tk.StringVar(value=MODE_AUTO)

        form = ttk.LabelFrame(tab, text="Thông tin buổi học", padding=8)
        form.pack(fill=tk.X)
        self._field(form, 0, "Môn / buổi học:", ttk.Entry(form, textvariable=self.var_sess_name, width=28),
                    columnspan=3)
        self.cb_sess_class = self._field(form, 1, "Lớp (trống = tất cả):",
                                         ttk.Combobox(form, textvariable=self.var_sess_class, width=26),
                                         columnspan=3)
        self._field(form, 2, "Giờ bắt đầu:", ttk.Entry(form, textvariable=self.var_start, width=8))
        self._field(form, 2, "Kết thúc:", ttk.Entry(form, textvariable=self.var_end, width=8), col=2)
        self._field(form, 3, "Cho phép muộn (phút):",
                    ttk.Spinbox(form, from_=0, to=120, textvariable=self.var_late, width=6))

        mode = ttk.LabelFrame(tab, text="Chế độ camera", padding=8)
        mode.pack(fill=tk.X, pady=8)
        for text, value in (("Tự động (lần 1 = VÀO, lần 2 = RA)", MODE_AUTO),
                            ("Chỉ VÀO (camera ở lối vào)", MODE_IN),
                            ("Chỉ RA (camera ở lối ra)", MODE_OUT)):
            ttk.Radiobutton(mode, text=text, value=value, variable=self.var_mode).pack(anchor=tk.W)

        btns = ttk.Frame(tab)
        btns.pack(fill=tk.X)
        self.btn_start = ttk.Button(btns, text="▶ Bắt đầu điểm danh", style="Big.TButton",
                                    command=self.start_session)
        self.btn_start.pack(side=tk.LEFT)
        self.btn_stop = ttk.Button(btns, text="■ Kết thúc", command=self.stop_session, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=6)
        self.count_var = tk.StringVar()
        ttk.Label(btns, textvariable=self.count_var, font=BOLD).pack(side=tk.RIGHT)

        log_frame = ttk.LabelFrame(tab, text="Nhật ký vào / ra", padding=4)
        log_frame.pack(fill=tk.BOTH, expand=True, pady=(8, 0))
        self.log_tree = make_tree(log_frame, ("time", "type", "sid", "name", "note"), (70, 45, 95, 160, 130),
                                  ("Giờ", "Loại", "Mã SV", "Họ tên", "Ghi chú"))
        self.log_tree.tag_configure("IN", foreground="#1a7f37")
        self.log_tree.tag_configure("OUT", foreground="#b35900")

    def _build_register_tab(self, tab):
        self.var_sid, self.var_name, self.var_class = tk.StringVar(), tk.StringVar(), tk.StringVar()
        form = ttk.LabelFrame(tab, text="Thông tin sinh viên", padding=8)
        form.pack(fill=tk.X)
        self._field(form, 0, "Mã sinh viên:", ttk.Entry(form, textvariable=self.var_sid, width=32))
        self._field(form, 1, "Họ và tên:", ttk.Entry(form, textvariable=self.var_name, width=32))
        self.cb_reg_class = self._field(form, 2, "Lớp:", ttk.Combobox(form, textvariable=self.var_class, width=30))

        btns = ttk.Frame(tab)
        btns.pack(fill=tk.X, pady=8)
        self.btn_capture = ttk.Button(btns, text=CAPTURE_TEXT, style="Big.TButton", command=self.toggle_capture)
        self.btn_capture.pack(side=tk.LEFT)
        ttk.Button(btns, text="Thêm từ ảnh...", command=self.register_from_images).pack(side=tk.LEFT, padx=6)
        self.progress = ttk.Progressbar(tab, maximum=config.SAMPLES_PER_STUDENT)
        self.progress.pack(fill=tk.X)
        ttk.Label(tab, foreground="#555", wraplength=520, text=(
            "Hướng dẫn: nhập thông tin, bấm 'Chụp mẫu', nhìn thẳng camera rồi xoay nhẹ mặt "
            "sang trái/phải/lên/xuống để có nhiều góc. Chỉ để 1 người trong khung hình. "
            "Đăng ký lại cùng mã SV sẽ bổ sung thêm mẫu.")).pack(anchor=tk.W, pady=6)

        list_frame = ttk.LabelFrame(tab, text="Danh sách sinh viên", padding=4)
        list_frame.pack(fill=tk.BOTH, expand=True)
        ttk.Button(tab, text="Xoá sinh viên đã chọn", command=self.delete_student).pack(anchor=tk.E, pady=(6, 0))
        self.st_tree = make_tree(list_frame, ("sid", "name", "class", "samples"), (110, 200, 100, 70),
                                 ("Mã SV", "Họ tên", "Lớp", "Số mẫu"))
        self.st_tree.bind("<<TreeviewSelect>>", self.on_student_select)

    def _build_report_tab(self, tab):
        top = ttk.Frame(tab)
        top.pack(fill=tk.X)
        ttk.Label(top, text="Buổi học:").pack(side=tk.LEFT)
        self.cb_report = ttk.Combobox(top, state="readonly", width=48)
        self.cb_report.pack(side=tk.LEFT, padx=6)
        self.cb_report.bind("<<ComboboxSelected>>", lambda e: self.show_report())
        ttk.Button(top, text="Xem", command=self.show_report).pack(side=tk.LEFT)

        btns = ttk.Frame(tab)
        btns.pack(fill=tk.X, pady=6)
        ttk.Button(btns, text="Xuất CSV", command=lambda: self.export_report("csv")).pack(side=tk.LEFT)
        ttk.Button(btns, text="Xuất Excel", command=lambda: self.export_report("xlsx")).pack(side=tk.LEFT, padx=6)
        self.summary_var = tk.StringVar()
        ttk.Label(btns, textvariable=self.summary_var, font=BOLD).pack(side=tk.RIGHT)

        frame = ttk.Frame(tab)
        frame.pack(fill=tk.BOTH, expand=True)
        self.rp_tree = make_tree(frame, REPORT_COLUMNS, (40, 95, 160, 70, 70, 70, 55, 170))
        self.rp_tree.tag_configure("absent", background="#f8cbad")
        self.rp_tree.tag_configure("warn", background="#ffe699")

    # ================================================================ DỮ LIỆU
    def current_tab(self) -> int:
        return self.notebook.index(self.notebook.select())

    def reload_known(self):
        ids, matrix = self.db.load_all_embeddings()
        self.engine.set_known(ids, matrix)
        self.students = {r["student_id"]: dict(r) for r in self.db.list_students()}
        classes = self.db.list_classes()
        self.cb_sess_class["values"] = [""] + classes
        self.cb_reg_class["values"] = classes
        self.st_tree.delete(*self.st_tree.get_children())
        for s in self.students.values():
            self.st_tree.insert("", tk.END, iid=s["student_id"],
                                values=(s["student_id"], s["full_name"], s["class_name"], s["samples"]))
        self.info_var.set(f"CSDL: {len(self.students)} sinh viên, {len(ids)} mẫu khuôn mặt")

    def student_name(self, sid: str) -> str:
        return self.students.get(sid, {}).get("full_name", sid)

    def refresh_sessions(self):
        sessions = self.db.list_sessions()
        self.session_ids = [s["id"] for s in sessions]
        self.cb_report["values"] = [
            f"{s['date']}  {s['start_time']}-{s['end_time']}  |  {s['name']}  |  {s['class_name'] or 'Tất cả'}"
            for s in sessions]
        if sessions and self.cb_report.current() < 0:
            self.cb_report.current(0)

    # ================================================================ VÒNG LẶP CAMERA
    def update_loop(self):
        try:
            frame = self.camera.read() if self.camera else None
            if frame is not None:
                faces = self.engine.detect(frame)
                process = self.process_register if self.current_tab() == TAB_REGISTER else self.process_attendance
                self.render(frame, process(frame, faces))
        except Exception as exc:  # không để 1 lỗi khung hình làm dừng chương trình
            self.status_var.set(f"Lỗi xử lý: {exc}")
        self.after(30, self.update_loop)

    def process_attendance(self, frame, faces):
        annotations, seen, now = [], set(), time.time()
        for face in faces:
            sid, score = self.engine.identify(self.engine.embed(frame, face))
            if sid is None:
                annotations.append((to_box(face), f"Không xác định ({score:.2f})", RED))
                continue
            seen.add(sid)
            self.hits[sid] = self.hits.get(sid, 0) + 1
            confirmed = self.hits[sid] >= config.CONFIRM_FRAMES
            if self.session is not None and confirmed \
                    and now - self.last_attempt.get(sid, 0) >= config.EVENT_COOLDOWN_SEC:
                self.last_attempt[sid] = now
                self.face_msgs[sid] = (self.try_record(sid, score), now + 3)

            text, color = f"{self.student_name(sid)} ({score:.2f})", GREEN
            msg, until = self.face_msgs.get(sid, ("", 0))
            if until > now:
                text, color = f"{text} | {msg}", BLUE
            elif self.session is not None and not confirmed:
                color = YELLOW
            annotations.append((to_box(face), text, color))

        self.hits = {sid: n for sid, n in self.hits.items() if sid in seen}
        return annotations

    def try_record(self, sid: str, score: float) -> str:
        """Ghi lượt VÀO/RA, trả về thông báo hiển thị cạnh khuôn mặt."""
        res = self.service.record(self.session, sid, self.var_mode.get(), score)
        if not res.ok:
            return res.message
        label, name = EVENT_LABEL[res.event_type], self.student_name(sid)
        self.add_log(datetime.now(), res.event_type, sid, name, res.message)
        self.status_var.set(f"✔ {label}: {sid} - {name} ({res.message})")
        self.update_counter()
        beep()
        return f"{label} - {res.message}"

    def process_register(self, frame, faces):
        if not self.capturing:
            return [(to_box(f), "", BLUE) for f in faces]
        if len(faces) != 1:
            self.status_var.set("Chỉ để đúng 1 khuôn mặt trong khung hình")
            return [(to_box(f), "Nhiều khuôn mặt!", RED) for f in faces]

        now, total = time.time(), config.SAMPLES_PER_STUDENT
        if now - self.last_capture >= config.SAMPLE_INTERVAL_SEC:
            self.last_capture = now
            self.add_sample(frame, faces[0])
            n = len(self.reg_features)
            self.progress["value"] = n
            self.status_var.set(f"Đang chụp mẫu {n}/{total} - xoay nhẹ khuôn mặt")
            if n >= total:
                self.stop_capture()
                self.after(10, self.finish_registration)
        return [(to_box(faces[0]), f"{len(self.reg_features)}/{total}", GREEN)]

    def render(self, frame, annotations):
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)
        for (x, y, w, h), label, color in annotations:
            draw.rectangle([x, y, x + w, y + h], outline=color, width=3)
            if label:
                l, t, r, b = draw.textbbox((0, 0), label, font=self.font)
                ty = y - (b - t) - 8
                ty = ty if ty > 0 else y + h + 2
                draw.rectangle([x, ty, x + r - l + 8, ty + b - t + 6], fill=color)
                draw.text((x + 4, ty + 2 - t), label, font=self.font, fill="white")
        header = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
        if self.session is not None:
            header += f"  |  {self.session['name']}  |  Chế độ: {self.var_mode.get()}"
        draw.rectangle([0, 0, img.width, 26], fill="black")
        draw.text((6, 3), header, font=self.font, fill="white")
        self.photo = ImageTk.PhotoImage(img)
        self.video_label.configure(image=self.photo)

    # ================================================================ ĐIỂM DANH
    def start_session(self):
        name, cls = self.var_sess_name.get().strip(), self.var_sess_class.get().strip()
        try:
            t_start = datetime.strptime(self.var_start.get().strip(), "%H:%M")
            t_end = datetime.strptime(self.var_end.get().strip(), "%H:%M")
            late = int(self.var_late.get())
        except (ValueError, tk.TclError):
            return messagebox.showerror("Lỗi", "Giờ phải có dạng HH:MM (ví dụ 07:30), số phút phải là số nguyên")
        error = ("Hãy nhập tên môn / buổi học" if not name else
                 "Giờ kết thúc phải sau giờ bắt đầu" if t_end <= t_start else
                 "Chưa có sinh viên nào được đăng ký khuôn mặt" if not self.engine.known_ids else None)
        if error:
            return messagebox.showerror("Lỗi", error)

        session_id = self.db.upsert_session(name, cls, datetime.now().strftime("%Y-%m-%d"),
                                            t_start.strftime("%H:%M"), t_end.strftime("%H:%M"), late)
        self.session = self.db.get_session(session_id)
        for d in (self.hits, self.last_attempt, self.face_msgs):
            d.clear()

        # Nạp lại nhật ký nếu tiếp tục một buổi đã mở trước đó
        self.log_tree.delete(*self.log_tree.get_children())
        for ev in self.db.events_for_session(session_id):
            self.add_log(parse_ts(ev["timestamp"]), ev["event_type"], ev["student_id"], ev["full_name"], "")
        self.btn_start.configure(state=tk.DISABLED)
        self.btn_stop.configure(state=tk.NORMAL)
        self.status_var.set(f"Đang điểm danh: {name} - lớp {cls or 'tất cả'}")
        self.update_counter()

    def stop_session(self):
        if self.session is None:
            return
        session_id, self.session = self.session["id"], None
        self.btn_start.configure(state=tk.NORMAL)
        self.btn_stop.configure(state=tk.DISABLED)
        self.status_var.set("Đã kết thúc buổi điểm danh")
        self.count_var.set("")
        self.refresh_sessions()
        self.cb_report.current(self.session_ids.index(session_id))
        self.notebook.select(TAB_REPORT)

    def add_log(self, when, event_type, sid, name, note):
        self.log_tree.insert("", 0, tags=(event_type,), values=(
            when.strftime("%H:%M:%S"), EVENT_LABEL[event_type], sid, name, note))

    def update_counter(self):
        _, _, s = self.service.build_report(self.session["id"])
        self.count_var.set(f"Có mặt {s['present']}/{s['total']}  ·  Muộn {s['late']}")

    # ================================================================ ĐĂNG KÝ
    def read_student_form(self):
        sid = self.var_sid.get().strip().upper()
        name = " ".join(self.var_name.get().split())
        if not sid or not name:
            messagebox.showerror("Thiếu thông tin", "Hãy nhập mã sinh viên và họ tên")
            return None
        return sid, name, self.var_class.get().strip().upper()

    def add_sample(self, image, face):
        aligned = self.engine.align(image, face)
        self.reg_features.append(self.engine.feature_from_aligned(aligned))
        self.reg_crops.append(aligned)

    def reset_samples(self):
        self.reg_features, self.reg_crops = [], []
        self.progress["value"] = 0

    def stop_capture(self, message: str | None = None):
        self.capturing = False
        self.btn_capture.configure(text=CAPTURE_TEXT)
        if message:
            self.status_var.set(message)

    def toggle_capture(self):
        if self.capturing:
            return self.stop_capture("Đã huỷ chụp mẫu")
        if self.camera is None:
            return messagebox.showerror("Camera", "Không có camera. Hãy dùng 'Thêm từ ảnh'.")
        if self.read_student_form() is None:
            return
        self.reset_samples()
        self.last_capture = 0.0
        self.capturing = True
        self.btn_capture.configure(text="✖ Huỷ chụp")

    def register_from_images(self):
        if self.read_student_form() is None:
            return
        paths = filedialog.askopenfilenames(
            title="Chọn ảnh khuôn mặt (mỗi ảnh lấy khuôn mặt lớn nhất)",
            filetypes=[("Ảnh", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Tất cả", "*.*")])
        self.reset_samples()
        skipped = []
        for path in paths:
            img = read_image(path)
            if img is not None and (scale := 1280 / max(img.shape[:2])) < 1:
                img = cv2.resize(img, None, fx=scale, fy=scale)  # ảnh quá lớn làm chậm phát hiện
            faces = self.engine.detect(img) if img is not None else []
            if faces:
                self.add_sample(img, faces[0])
            else:
                skipped.append(os.path.basename(path))
        if skipped:
            messagebox.showwarning("Bỏ qua", "Không tìm thấy khuôn mặt trong:\n" + "\n".join(skipped[:15]))
        if self.reg_features:
            self.finish_registration()

    def finish_registration(self):
        form = self.read_student_form()
        if form is None or not self.reg_features:
            return
        sid, name, cls = form

        # Kiểm tra khuôn mặt có trùng với SV khác đã đăng ký không
        mean = np.mean(self.reg_features, axis=0)
        other, score = self.engine.identify(mean / np.linalg.norm(mean))
        if other not in (None, sid) and not messagebox.askyesno(
                "Khuôn mặt trùng",
                f"Khuôn mặt này giống sinh viên {other} - {self.student_name(other)} (độ giống {score:.2f}).\n"
                f"Vẫn lưu cho {sid} - {name}?"):
            return self.status_var.set("Đã huỷ đăng ký")

        self.db.upsert_student(sid, name, cls)
        self.db.add_embeddings(sid, self.reg_features)
        folder = config.FACES_DIR / sid
        folder.mkdir(parents=True, exist_ok=True)
        step = max(1, len(self.reg_crops) // config.SAVED_CROPS_PER_STUDENT)
        stamp = datetime.now().strftime("%Y%m%d%H%M%S")
        for i, crop in enumerate(self.reg_crops[::step][:config.SAVED_CROPS_PER_STUDENT]):
            write_image(folder / f"{stamp}_{i}.jpg", crop)

        count = len(self.reg_features)
        self.reset_samples()
        self.reload_known()
        self.status_var.set(f"✔ Đã đăng ký {sid} - {name} ({count} mẫu)")
        messagebox.showinfo("Thành công", f"Đã lưu {count} mẫu khuôn mặt cho {sid} - {name}")

    def on_student_select(self, _event=None):
        sel = self.st_tree.selection()
        if sel and not self.capturing and (s := self.students.get(sel[0])):
            self.var_sid.set(s["student_id"])
            self.var_name.set(s["full_name"])
            self.var_class.set(s["class_name"])

    def delete_student(self):
        sel = self.st_tree.selection()
        if sel and messagebox.askyesno(
                "Xác nhận", f"Xoá sinh viên {sel[0]} cùng toàn bộ mẫu khuôn mặt và lịch sử điểm danh?"):
            self.db.delete_student(sel[0])
            self.reload_known()
            self.status_var.set(f"Đã xoá {sel[0]}")

    # ================================================================ BÁO CÁO
    def selected_session_id(self):
        idx = self.cb_report.current()
        if 0 <= idx < len(self.session_ids):
            return self.session_ids[idx]
        messagebox.showinfo("Báo cáo", "Chưa có buổi học nào được chọn")
        return None

    def show_report(self):
        if (session_id := self.selected_session_id()) is None:
            return
        _, rows, s = self.service.build_report(session_id)
        self.rp_tree.delete(*self.rp_tree.get_children())
        for row in rows:
            self.rp_tree.insert("", tk.END, values=row, tags=(status_tag(row[-1]),))
        self.summary_var.set(f"Sĩ số {s['total']}  ·  Có mặt {s['present']}  ·  Vắng {s['absent']}  ·  "
                             f"Muộn {s['late']}  ·  Về sớm {s['early']}")

    def export_report(self, kind):
        if (session_id := self.selected_session_id()) is None:
            return
        try:
            path = (self.service.export_csv if kind == "csv" else self.service.export_excel)(session_id)
        except ImportError:
            return messagebox.showerror("Thiếu thư viện", "Cần cài openpyxl:  pip install openpyxl")
        except PermissionError:
            return messagebox.showerror("Lỗi", "Không ghi được file - có thể file đang mở trong Excel")
        if messagebox.askyesno("Đã xuất", f"Đã lưu:\n{path}\n\nMở file ngay?") and hasattr(os, "startfile"):
            os.startfile(path)

    # ================================================================ KHÁC
    def on_tab_changed(self, _event=None):
        tab = self.current_tab()
        if tab != TAB_REGISTER and self.capturing:
            self.stop_capture("Đã huỷ chụp mẫu do chuyển tab")
        if tab == TAB_REPORT:
            self.refresh_sessions()
            if self.cb_report.current() >= 0:
                self.show_report()

    def on_close(self):
        if self.camera:
            self.camera.stop()
        self.db.close()
        self.destroy()


def main():
    try:
        ensure_models()
        engine = FaceEngine()
    except Exception as exc:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Không khởi động được", str(exc))
        sys.exit(1)
    App(engine).mainloop()


if __name__ == "__main__":
    main()
