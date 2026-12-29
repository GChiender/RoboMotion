import unittest
from native_grid_view import cell, fields, windows, pack, axis_names
from review import BASE, rows


class FrozenMITDisplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = BASE / "mit_native"
        cls.w = dict(rows(old / "windows.csv")[0], factor="1", step_ms="0.5")
        cls.a = [
            dict(v, factor="1", step_ms="0.5") for v in rows(old / "axes.csv")[:16]
        ]

    def test_signed_errors_and_units(self):
        k, a = cell(self.w, self.a)
        self.assertEqual(k, "D02/0.5/nominal/0/1/0")
        d = dict(zip(fields, a, strict=True))
        self.assertAlmostEqual(d["sim_deg"] - d["actual_deg"], d["yaw_delta_deg"])
        self.assertEqual(d["FR_foot_joint"], float(self.a[13]["rmse"]))
        self.assertEqual(len(axis_names), 16)
        self.assertEqual(windows[-1], (0, 600))
        self.assertEqual(len(d), len(fields))

    def test_bad_identity_and_mixed_archive(self):
        for alt in [
            dict(source="incomplete"),
            dict(origin="grid"),
            dict(start_ms="3"),
            dict(step_ms=".125"),
            dict(yaw_delta_deg="3"),
            dict(measured_first_ms="52"),
            dict(leg_rmse="nan"),
            dict(gyro_y="-1"),
            dict(imu_n="1"),
        ]:
            with self.assertRaises(ValueError):
                cell(dict(self.w, **alt), self.a)
        for alt in [
            dict(unit="rad/s"),
            dict(source="incomplete"),
            dict(rmse="1"),
            dict(axis="RR_thigh_joint"),
            dict(queue="all_late"),
            dict(factor="8"),
        ]:
            with self.assertRaises(ValueError):
                cell(self.w, [dict(self.a[0], **alt), *self.a[1:]])
        with self.assertRaises(ValueError):
            cell(self.w, self.a[::-1])
        with self.assertRaises(ValueError):
            pack([self.w], self.a)
