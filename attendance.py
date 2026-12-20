"""Nghiệp vụ điểm danh: quyết định lượt VÀO/RA, tính đi muộn/về sớm, lập và xuất báo cáo."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import config
from database import TIME_FMT, Database

MODE_AUTO = "AUTO"   # Lần đầu = VÀO, lần sau = RA, rồi lại VÀO... (1 camera ở cửa)
MODE_IN = "IN"       # Camera chỉ dùng cho lối vào
MODE_OUT = "OUT"     # Camera chỉ dùng cho lối ra

EVENT_LABEL = {"IN": "VÀO", "OUT": "RA"}
REPORT_COLUMNS = ["STT", "Mã SV", "Họ tên", "Lớp", "Giờ vào", "Giờ ra", "Số lượt", "Trạng thái"]


@dataclass
class EventResult:
    ok: bool
    event_type: str | None
    message: str


def parse_ts(ts: str) -> datetime:
    return datetime.strptime(ts, TIME_FMT)


def session_time(session, field: str) -> datetime:
    """Ghép ngày của buổi học với giờ bắt đầu/kết thúc ('HH:MM')."""
    return datetime.strptime(f"{session['date']} {session[field]}", "%Y-%m-%d %H:%M")


def minutes(delta) -> int:
    return int(delta.total_seconds() // 60)


def status_tag(status: str) -> str:
    """Phân loại trạng thái để tô màu: 'absent' (vắng), 'warn' (muộn/sớm) hoặc ''."""
    if status == "Vắng":
        return "absent"
    return "warn" if ("muộn" in status or "sớm" in status) else ""


class AttendanceService:
    def __init__(self, db: Database):
        self.db = db

    # ------------------------------------------------------------ Ghi nhận
    def record(self, session, student_id: str, mode: str, score: float,
               now: datetime | None = None) -> EventResult:
        now = now or datetime.now()
        fail = lambda msg: EventResult(False, None, msg)  # noqa: E731

        student = self.db.get_student(student_id)
        if student is None:
            return fail("không có trong CSDL")
        if session["class_name"] and student["class_name"] != session["class_name"]:
            return fail(f"không thuộc lớp {session['class_name']}")

        last = self.db.last_event(session["id"], student_id)
        last_type = last["event_type"] if last else None
        if last and (now - parse_ts(last["timestamp"])).total_seconds() < config.MIN_GAP_SECONDS:
            return fail(f"đã {EVENT_LABEL[last_type]} lúc {last['timestamp'][11:]}")

        if mode == MODE_AUTO:
            event_type = "OUT" if last_type == "IN" else "IN"
        elif mode == MODE_IN:
            if last_type == "IN":
                return fail("đã điểm danh VÀO rồi")
            event_type = "IN"
        else:
            if last_type != "IN":
                return fail("chưa có lượt VÀO")
            event_type = "OUT"

        first_in = event_type == "IN" and self.db.count_events(session["id"], student_id, "IN") == 0
        self.db.add_event(session["id"], student_id, event_type, now, score)
        return EventResult(True, event_type, self._note(session, event_type, now, first_in))

    @staticmethod
    def _note(session, event_type, now, first_in) -> str:
        if event_type == "IN":
            if not first_in:
                return "vào lại"
            late = minutes(now - session_time(session, "start_time"))
            return f"đi muộn {late} phút" if late > session["late_minutes"] else "đúng giờ"
        early = minutes(session_time(session, "end_time") - now)
        return f"về sớm {early} phút" if early > 0 else "đúng giờ"

    # ------------------------------------------------------------ Báo cáo
    def build_report(self, session_id: int):
        session = self.db.get_session(session_id)
        if session is None:
            raise ValueError("Không tìm thấy buổi học")
        students = list(self.db.list_students(session["class_name"] or None))
        by_student: dict[str, list] = {}
        for ev in self.db.events_for_session(session_id):
            by_student.setdefault(ev["student_id"], []).append(ev)

        # SV có lượt điểm danh nhưng không còn trong danh sách lớp (ví dụ đã đổi lớp)
        listed = {s["student_id"] for s in students}
        students += [st for sid in by_student if sid not in listed
                     if (st := self.db.get_student(sid)) is not None]

        start, end = session_time(session, "start_time"), session_time(session, "end_time")
        summary = {"total": len(students), "present": 0, "absent": 0, "late": 0, "early": 0}
        rows = []
        for idx, st in enumerate(students, 1):
            evs = by_student.get(st["student_id"], [])
            ins = [parse_ts(e["timestamp"]) for e in evs if e["event_type"] == "IN"]
            outs = [parse_ts(e["timestamp"]) for e in evs if e["event_type"] == "OUT"]
            time_in = ins[0].strftime("%H:%M:%S") if ins else ""
            time_out = outs[-1].strftime("%H:%M:%S") if outs else ""

            if not ins:
                summary["absent"] += 1
                status = "Vắng"
            else:
                summary["present"] += 1
                late = minutes(ins[0] - start)
                parts = ["Có mặt"]
                if late > session["late_minutes"]:
                    parts = [f"Đi muộn {late}'"]
                    summary["late"] += 1
                if evs[-1]["event_type"] == "IN":
                    parts.append("Chưa điểm danh ra")
                elif (early := minutes(end - outs[-1])) > 0:
                    parts.append(f"Về sớm {early}'")
                    summary["early"] += 1
                status = ", ".join(parts)
            rows.append([idx, st["student_id"], st["full_name"], st["class_name"],
                         time_in, time_out, len(evs), status])
        return session, rows, summary

    # ------------------------------------------------------------ Xuất file
    @staticmethod
    def _export_path(session, ext: str, path) -> Path:
        if path:
            return Path(path)
        config.EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        safe = "".join(c if c.isalnum() else "_" for c in f"{session['name']}_{session['class_name']}")
        return config.EXPORT_DIR / f"diemdanh_{session['date']}_{safe.strip('_')}.{ext}"

    @staticmethod
    def _header_lines(session, s):
        title = (f"Buổi học: {session['name']}   Lớp: {session['class_name'] or 'Tất cả'}   "
                 f"Ngày: {session['date']}   Giờ học: {session['start_time']} - {session['end_time']}   "
                 f"Cho phép muộn: {session['late_minutes']} phút")
        totals = ["Sĩ số", s["total"], "Có mặt", s["present"], "Vắng", s["absent"],
                  "Đi muộn", s["late"], "Về sớm", s["early"]]
        return title, totals

    def export_csv(self, session_id: int, path=None) -> Path:
        session, rows, summary = self.build_report(session_id)
        path = self._export_path(session, "csv", path)
        title, totals = self._header_lines(session, summary)
        with open(path, "w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig: Excel đọc đúng tiếng Việt
            csv.writer(f).writerows([[title], [], REPORT_COLUMNS, *rows, [], totals])
        return path

    def export_excel(self, session_id: int, path=None) -> Path:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill

        session, rows, summary = self.build_report(session_id)
        path = self._export_path(session, "xlsx", path)
        title, totals = self._header_lines(session, summary)
        fills = {"absent": PatternFill("solid", fgColor="F8CBAD"),
                 "warn": PatternFill("solid", fgColor="FFE699")}

        wb = Workbook()
        ws = wb.active
        ws.title = "Điểm danh"
        ws.append([f"BẢNG ĐIỂM DANH - {session['name']}"])
        ws["A1"].font = Font(bold=True, size=14)
        ws.append([title])
        ws.append([])
        ws.append(REPORT_COLUMNS)
        for cell in ws[ws.max_row]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="2F5597")
            cell.alignment = Alignment(horizontal="center")
        for row in rows:
            ws.append(row)
            if fill := fills.get(status_tag(row[-1])):
                for cell in ws[ws.max_row]:
                    cell.fill = fill
        ws.append([])
        ws.append(totals)
        for col, width in zip("ABCDEFGH", (6, 14, 26, 12, 11, 11, 9, 30)):
            ws.column_dimensions[col].width = width
        wb.save(path)
        return path
