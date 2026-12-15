import unittest
from s2r_earlystop import view


class Receipt(unittest.TestCase):
    def test_green_alarm_is_wrong(self):
        self.assertEqual(view.verdict("alarm", True), "故障误签")

    def setUp(self):
        self.check = dict(expected="alarm", predicted="normal", ms=1, action_id="a", station=2)
        self.notes = [dict(kind="normal", ms=1, action="a", step=4),
                      dict(kind="consumed", ms=2, action="a", step=4)]
        self.ack = [dict(accepted=True, index=4, id="a", ms=2)]

    def test_normal_rejected(self):
        self.assertEqual(view.verdict("normal", False), "正常拒签")

    def test_unknown_wrongly_predicted(self):
        with self.assertRaises(ValueError):
            view.receipt(dict(self.check, predicted="unknown"), self.notes, self.ack)

    def test_signed(self):
        self.assertEqual(view.receipt(self.check, self.notes, self.ack)["signed"], 2)

    def test_missing_ack(self):
        with self.assertRaises(ValueError):
            view.receipt(self.check, self.notes, [])

    def test_other_id(self):
        with self.assertRaises(ValueError):
            view.receipt(self.check, self.notes, [dict(self.ack[0], id="b")])

    def test_negative_ack(self):
        with self.assertRaises(ValueError):
            view.receipt(self.check, self.notes, [dict(self.ack[0], accepted=False)])

    def test_review_without_reply(self):
        check = dict(self.check, predicted="unknown")
        note = dict(self.notes[0], kind="review", reason="panel_unreadable")
        self.assertEqual(view.receipt(check, [note], [])["result"], "故障拒签")

    def test_image_digest(self):
        with self.assertRaises(ValueError):
            view.checked(b"broken", "01")

    def test_json_script_safety(self):
        self.assertNotIn("<", view.embed({"test": "</script>"}))

    def test_no_orphan_evidence(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                view.render(Path(tmp))

    def test_reject_duplicate_consumption(self):
        with self.assertRaises(ValueError):
            view.receipt(self.check, self.notes + [self.notes[-1]], self.ack)

    def test_reject_wrong_receipt_time(self):
        with self.assertRaises(ValueError):
            view.receipt(self.check, self.notes, [dict(self.ack[0], ms=7)])

    def test_review_rejects_positive_reply(self):
        check = dict(self.check, predicted="unknown")
        note = dict(self.notes[0], kind="review", reason="panel_unreadable")
        with self.assertRaises(ValueError):
            view.receipt(check, [note], self.ack)

    def test_alarm_receipt(self):
        check = dict(self.check, predicted="alarm")
        note = dict(self.notes[0], kind="review", reason="panel_alarm")
        x = view.receipt(check, [note], [])
        self.assertEqual(x["reason"], "panel_alarm")
        self.assertIsNone(x["signed"])
