"""Kiểm thử logic điểm danh (không cần camera). Chạy:  python -m unittest test_attendance -v"""
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from attendance import MODE_AUTO, MODE_IN, MODE_OUT, AttendanceService
from database import Database


class AttendanceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Database(Path(self.tmp.name) / "test.db")
        self.svc = AttendanceService(self.db)
        for sid, name, cls in (("SV01", "Nguyễn Văn A", "CNTT1"),
                               ("SV02", "Trần Thị B", "CNTT1"),
                               ("SV03", "Lê Văn C", "CNTT2")):
            self.db.upsert_student(sid, name, cls)
            self.db.add_embeddings(sid, [np.ones(128, np.float32) / np.sqrt(128)])
        sid = self.db.upsert_session("Lập trình AI", "CNTT1", "2026-12-20", "07:00", "09:00", 15)
        self.session = self.db.get_session(sid)
        self.t0 = datetime(2026, 12, 20, 7, 0)

    def tearDown(self):
        self.db.close()
        self.tmp.cleanup()

    def test_auto_in_then_out(self):
        r1 = self.svc.record(self.session, "SV01", MODE_AUTO, 0.8, self.t0 + timedelta(minutes=5))
        self.assertTrue(r1.ok)
        self.assertEqual(r1.event_type, "IN")
        self.assertEqual(r1.message, "đúng giờ")
        r2 = self.svc.record(self.session, "SV01", MODE_AUTO, 0.8, self.t0 + timedelta(minutes=5, seconds=10))
        self.assertFalse(r2.ok)  # quá gần lượt trước
        r3 = self.svc.record(self.session, "SV01", MODE_AUTO, 0.8, self.t0 + timedelta(minutes=125))
        self.assertTrue(r3.ok)
        self.assertEqual(r3.event_type, "OUT")

    def test_late_and_early(self):
        r = self.svc.record(self.session, "SV02", MODE_IN, 0.8, self.t0 + timedelta(minutes=20))
        self.assertIn("muộn 20", r.message)
        r = self.svc.record(self.session, "SV02", MODE_OUT, 0.8, self.t0 + timedelta(minutes=90))
        self.assertIn("về sớm 30", r.message)
        _, rows, s = self.svc.build_report(self.session["id"])
        row = next(x for x in rows if x[1] == "SV02")
        self.assertIn("Đi muộn", row[-1])
        self.assertIn("Về sớm", row[-1])
        self.assertEqual(s["late"], 1)
        self.assertEqual(s["early"], 1)

    def test_fixed_modes(self):
        self.assertFalse(self.svc.record(self.session, "SV01", MODE_OUT, 0.8, self.t0).ok)
        self.assertTrue(self.svc.record(self.session, "SV01", MODE_IN, 0.8, self.t0).ok)
        self.assertFalse(self.svc.record(self.session, "SV01", MODE_IN, 0.8, self.t0 + timedelta(hours=1)).ok)

    def test_wrong_class_rejected(self):
        r = self.svc.record(self.session, "SV03", MODE_AUTO, 0.8, self.t0)
        self.assertFalse(r.ok)

    def test_report_absent(self):
        self.svc.record(self.session, "SV01", MODE_IN, 0.8, self.t0)
        _, rows, s = self.svc.build_report(self.session["id"])
        self.assertEqual(s["total"], 2)       # chỉ SV lớp CNTT1
        self.assertEqual(s["present"], 1)
        self.assertEqual(next(x for x in rows if x[1] == "SV02")[-1], "Vắng")

    def test_export(self):
        self.svc.record(self.session, "SV01", MODE_IN, 0.8, self.t0)
        path = self.svc.export_csv(self.session["id"], Path(self.tmp.name) / "r.csv")
        self.assertIn("Nguyễn Văn A", path.read_text(encoding="utf-8-sig"))
        try:
            import openpyxl  # noqa: F401
        except ImportError:
            return
        self.assertTrue(self.svc.export_excel(self.session["id"], Path(self.tmp.name) / "r.xlsx").exists())

    def test_embeddings_roundtrip(self):
        ids, m = self.db.load_all_embeddings()
        self.assertEqual(len(ids), 3)
        self.assertEqual(m.shape, (3, 128))


if __name__ == "__main__":
    unittest.main()
