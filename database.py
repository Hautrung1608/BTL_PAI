"""Lớp truy cập dữ liệu SQLite: sinh viên, vector khuôn mặt, buổi học, lượt vào/ra."""
from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np

import config

TIME_FMT = "%Y-%m-%d %H:%M:%S"

SCHEMA = """
CREATE TABLE IF NOT EXISTS students (
    student_id  TEXT PRIMARY KEY,
    full_name   TEXT NOT NULL,
    class_name  TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS embeddings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id  TEXT NOT NULL REFERENCES students(student_id) ON DELETE CASCADE,
    vector      BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    name          TEXT NOT NULL,
    class_name    TEXT NOT NULL DEFAULT '',
    date          TEXT NOT NULL,
    start_time    TEXT NOT NULL,
    end_time      TEXT NOT NULL,
    late_minutes  INTEGER NOT NULL DEFAULT 15,
    UNIQUE(name, class_name, date)
);

CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    student_id  TEXT NOT NULL REFERENCES students(student_id) ON DELETE CASCADE,
    event_type  TEXT NOT NULL CHECK (event_type IN ('IN', 'OUT')),
    timestamp   TEXT NOT NULL,
    score       REAL
);

CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id, student_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_embeddings_student ON embeddings(student_id);
"""


class Database:
    def __init__(self, path: Path = config.DB_PATH):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)

    def close(self):
        self.conn.close()

    def _write(self, sql: str, params=(), many=False):
        with self.conn:  # tự commit, tự rollback nếu lỗi
            (self.conn.executemany if many else self.conn.execute)(sql, params)

    def _one(self, sql: str, params=()):
        return self.conn.execute(sql, params).fetchone()

    def _all(self, sql: str, params=()):
        return self.conn.execute(sql, params).fetchall()

    # ------------------------------------------------------------ Sinh viên
    def upsert_student(self, student_id: str, full_name: str, class_name: str):
        self._write("""INSERT INTO students(student_id, full_name, class_name, created_at) VALUES (?, ?, ?, ?)
                       ON CONFLICT(student_id) DO UPDATE SET
                           full_name = excluded.full_name, class_name = excluded.class_name""",
                    (student_id, full_name, class_name, datetime.now().strftime(TIME_FMT)))

    def add_embeddings(self, student_id: str, vectors):
        self._write("INSERT INTO embeddings(student_id, vector) VALUES (?, ?)",
                    [(student_id, np.asarray(v, dtype=np.float32).tobytes()) for v in vectors], many=True)

    def delete_student(self, student_id: str):
        self._write("DELETE FROM students WHERE student_id = ?", (student_id,))

    def get_student(self, student_id: str):
        return self._one("SELECT * FROM students WHERE student_id = ?", (student_id,))

    def list_students(self, class_name: str | None = None):
        where = "WHERE s.class_name = ?" if class_name else ""
        return self._all(f"""SELECT s.*, COUNT(e.id) AS samples
                             FROM students s LEFT JOIN embeddings e ON e.student_id = s.student_id
                             {where} GROUP BY s.student_id ORDER BY s.class_name, s.student_id""",
                         (class_name,) if class_name else ())

    def list_classes(self):
        return [r[0] for r in self._all(
            "SELECT DISTINCT class_name FROM students WHERE class_name <> '' ORDER BY class_name")]

    def load_all_embeddings(self):
        """Trả về (danh sách mã SV, ma trận N x 128) để so khớp nhanh."""
        rows = self._all("SELECT student_id, vector FROM embeddings")
        ids = [r["student_id"] for r in rows]
        matrix = (np.vstack([np.frombuffer(r["vector"], dtype=np.float32) for r in rows])
                  if rows else np.empty((0, 128), dtype=np.float32))
        return ids, matrix

    # ------------------------------------------------------------ Buổi học
    def upsert_session(self, name, class_name, date, start_time, end_time, late_minutes) -> int:
        self._write("""INSERT INTO sessions(name, class_name, date, start_time, end_time, late_minutes)
                       VALUES (?, ?, ?, ?, ?, ?)
                       ON CONFLICT(name, class_name, date) DO UPDATE SET
                           start_time = excluded.start_time, end_time = excluded.end_time,
                           late_minutes = excluded.late_minutes""",
                    (name, class_name, date, start_time, end_time, late_minutes))
        return self._one("SELECT id FROM sessions WHERE name = ? AND class_name = ? AND date = ?",
                         (name, class_name, date))["id"]

    def get_session(self, session_id: int):
        return self._one("SELECT * FROM sessions WHERE id = ?", (session_id,))

    def list_sessions(self):
        return self._all("SELECT * FROM sessions ORDER BY date DESC, start_time DESC, id DESC")

    # ------------------------------------------------------------ Lượt vào/ra
    def add_event(self, session_id: int, student_id: str, event_type: str, when: datetime, score: float):
        self._write("INSERT INTO events(session_id, student_id, event_type, timestamp, score) VALUES (?, ?, ?, ?, ?)",
                    (session_id, student_id, event_type, when.strftime(TIME_FMT), float(score)))

    def last_event(self, session_id: int, student_id: str):
        return self._one("""SELECT * FROM events WHERE session_id = ? AND student_id = ?
                            ORDER BY timestamp DESC, id DESC LIMIT 1""", (session_id, student_id))

    def count_events(self, session_id: int, student_id: str, event_type: str) -> int:
        return self._one("SELECT COUNT(*) FROM events WHERE session_id = ? AND student_id = ? AND event_type = ?",
                         (session_id, student_id, event_type))[0]

    def events_for_session(self, session_id: int):
        return self._all("""SELECT e.*, s.full_name, s.class_name
                            FROM events e JOIN students s ON s.student_id = e.student_id
                            WHERE e.session_id = ? ORDER BY e.timestamp, e.id""", (session_id,))
