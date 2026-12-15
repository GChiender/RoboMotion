"""Read-only trial aggregation uses original logs and verified board receipts."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import test_runner


class AxisSummary(unittest.TestCase):
    def test_observed_range_only(self):
        import auto_axis_summary as summary
        def trial(y, flag="walk", status="exported"):
            return dict(status=status, x=0., y=y, tail_100ms=flag)
        bounds = summary.observed([trial(.52, "stand"),trial(.57),trial(.6),trial(.70,status="incomplete"),
                                   trial(-.52,"unknown"),trial(-.60),trial(-.60,"stand")])
        self.assertEqual(bounds["左横移"]["lowest_walk"],.57)
        self.assertEqual(bounds["左横移"]["highest_walk"],.60)
        self.assertEqual(bounds["左横移"]["highest_stand"],.52)
        self.assertEqual(bounds["右横移"]["conflicts"],[.60])
        self.assertIsNone(bounds["右横移"]["lowest_walk"])
        self.assertIsNone(bounds["前进"]["highest_walk"])
        self.assertIsNone(bounds["后退"]["lowest_walk"])

    def test_cli_no_active_device_and_unfinished_records(self):
        app=test_runner.load()
        with tempfile.TemporaryDirectory() as d:
            s=Path(d)
            (s/'session.json').write_text(json.dumps(dict(capture_id='abc',device='P30W-C0-HW0D3')))
            for name in ('纯前进_001','纯前进_002','原地左转90度_001'):
                p=s/'自动补录'/name
                p.mkdir(parents=True)
                (p/'trial.json').write_text('{' if name.endswith('2') else json.dumps(dict(
                    name=name,action=name.split('_')[0],capture_id="abc",execution_status="running")))
            with patch.object(app.CLIPS,'active_session',side_effect=AssertionError("no device")), \
                    contextlib.redirect_stdout(io.StringIO()) as report:
                self.assertEqual(app.main(["--axis-summary",str(s)]),0)
            result=json.loads(report.getvalue())
            self.assertEqual([t["status"] for t in result["trials"]],["pending","invalid"])
            self.assertIsNone(result["observed"]["前进"]["lowest_walk"])
            self.assertFalse(result["physical_speed_verified"])
            self.assertFalse(list(s.rglob('*.lock')))
