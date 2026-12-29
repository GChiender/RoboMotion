import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from review import BASE, rows
from audit import save, check_same, require_diagnostic, brief_spin


class TestEvidence(unittest.TestCase):
    def test_only_current_offline_result_is_accepted(self):
        a = json.loads((BASE / "preflight/review.json").read_text())
        require_diagnostic(a)
        for k in (
            "allow_training",
            "holdout_read",
            "deployable",
            "hardware_io",
            "ppo_samples",
            "updates",
        ):
            with self.subTest(k=k), self.assertRaises(ValueError):
                require_diagnostic({**a, k: 1})
        with self.assertRaises(ValueError):
            require_diagnostic({**a, "missing": []})
        with self.assertRaises(ValueError):
            require_diagnostic(
                {**a, "fixtures": {**a["fixtures"], "optimizer_created": True}}
            )

    def test_rows_are_not_lost_in_audit(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = root / "a"
            b = root / "b"
            sample = {"table": [dict(x=9.0, y="ok"), dict(x=8.0, y="")]}
            save(a, dict(abc=1), sample)
            self.assertEqual(len(rows(a / "table.csv")), 2)
            with self.assertRaises(FileExistsError):
                save(a, dict(abc=2), sample)
            save(b, dict(abc=1), sample)
            check_same(a, b)
            (b / "table.csv").write_text("changed")
            with self.assertRaises(ValueError):
                check_same(a, b)
            with self.assertRaises(ValueError):
                save(root / "bad", dict(a=float("nan")), sample)
            with self.assertRaises(ValueError):
                save(root / "bad2", dict(a=4), {"table": [dict(t=float("inf"))]})

    def test_export_includes_extra_reverse_fields_and_empty_same(self):
        t = brief_spin(
            {
                "count": 2,
                "same": {"count": 10, "worst_end_id": ("step", 1)},
                "reverse": {"count": 2, "more": 4},
            }
        )
        self.assertEqual(len(t), 2)
        self.assertEqual(set(t[0]), set(t[1]))
        self.assertEqual(t[0]["more"], None)

    def test_preflight_export_blocks_modified_causal_counts(self):
        import audit

        counts = json.loads((BASE / "causal/stream.json").read_text())
        audit.check_stream(counts)
        for k in counts:
            with self.subTest(k=k), self.assertRaises(ValueError):
                audit.check_stream({**counts, k: counts[k] + 1})
