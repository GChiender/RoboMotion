import unittest
from measure import angle, straight
from settled_spin import paired
from pressure import RawTurn


class Critical(unittest.TestCase):
    def test_yaw_recoil(self):
        r = angle(("angle", 0.9, 1.3, 150, 175), *paired())
        self.assertLess(abs(r["error"]), 2.0)
        self.assertLess(abs(r["tail_deg"]), 2.0)
        self.assertEqual((r["quiet500"], r["clips"], r["wheel"]), (1, 0, 0))
        self.assertLessEqual(max(r["cycle_wz"], r["cycle_psi_dot"]), 1.3)

    def test_touchdown(self):
        r = straight(cls=RawTurn)
        self.assertLess(r["rl_n"], 1589.07)
        self.assertLess(r["rl_20n"], 585.43)
        self.assertEqual(
            (r["quiet500"], r["clips"], r["wheel"], r["ref_change"]), (1, 0, 0, 0)
        )

    def test_headroom(self):
        r = angle(("both", 0.5, -1.3, 161, 50), *paired())
        self.assertEqual((r["pre"], r["wheel"], r["clips"]), (0, 0, 0))
        self.assertLessEqual(max(r["cycle_wz"], r["cycle_psi_dot"]), 1.3)
        self.assertLess(abs(r["error"]), 2.0)


class Contracts(unittest.TestCase):
    def test_mid_one_ulp_same_direction(self):
        from boundary import single
        import representation as rep

        c = list(rep.design.design())[7]
        rows = single(("current", 7, c, 0.9))
        for d in rows:
            with self.subTest(mode=d["encoding"]):
                self.assertEqual(
                    (d["outcome"], d["active"], d["limits"], d["clips"], d["stop"]),
                    ("complete", 18, 0, 0, 0),
                )
                if d["encoding"] != "float32":
                    self.assertLess(abs(d["delta_deg"]), 1e-6)
                    self.assertLess(abs(d["max_leg_rad"]), 1e-6)
                    self.assertLess(abs(d["max_wheel_rad_s"]), 1e-5)
                else:
                    self.assertLess(abs(d["delta_deg"]), 0.01)


class Endpoint(unittest.TestCase):
    def test_nearest_command_tick(self):
        for mu, n in ((0.5, 152), (0.9, 167)):
            with self.subTest(mu=mu):
                r = angle(("both", mu, -1.3, n, 19), *paired())
                self.assertLess(abs(r["error"]), 2.0)
                self.assertLessEqual(max(r["cycle_psi_dot"], r["cycle_wz"]), 1.3)
                self.assertEqual(
                    (r["quiet500"], r["clips"], r["wheel"], r["pre"]), (1, 0, 0, 0)
                )


class DynamicGuard(unittest.TestCase):
    def test_loaded_hips_are_not_saturated(self):
        for k in (
            ("both", 0.8, 1.3, 136, 38),
            ("angle", 0.5, -1.3, 152, 57),
            ("both", 0.6, 1.3, 136, 28),
        ):
            with self.subTest(key=k):
                r = angle(k, *paired())
                self.assertEqual(
                    (r["quiet500"], r["clips"], r["wheel"], r["pre"]), (1, 0, 0, 0)
                )
                self.assertLess(abs(r["error"]), 2.0)
                self.assertLessEqual(max(r["cycle_psi_dot"], r["cycle_wz"]), 1.3)


class ReplayCodes(unittest.TestCase):
    def test_validated_stream_and_reset(self):
        import numpy as np
        import mid_contract as contract
        from coded_source import Stream

        for i in (0, 7, 157, 158, 199):
            case = contract.PLAN[i]
            raw = contract.source(case)
            canonical = contract.shape(raw)
            b = Stream(case)
            seen = [b.push(int(z), j) for j, z in enumerate(raw)]
            np.testing.assert_array_equal(seen, canonical)
            self.assertEqual(b.complete(), True)
            with self.assertRaises(ValueError):
                b.push(0, len(raw))

    def test_stream_halts_on_missing_duplicate_wrong_or_noninteger_code(self):
        from coded_source import Stream
        import mid_contract as c

        for v, k in ((0, 0), (-1.0, 0), (True, 0), (-1, 1), (-1, False), (2, 0)):
            b = Stream(c.PLAN[0])
            with self.assertRaises(ValueError):
                b.push(v, k)
            with self.assertRaises(ValueError):
                b.push(-1, 0)
            self.assertFalse(b.complete())

    def test_float_trace_is_only_a_shadow(self):
        import numpy as np
        import mid_contract as c
        from coded_source import verified

        case = c.PLAN[157]
        raw = c.source(case)
        v = c.shape(raw)
        got = verified(case, raw, v.astype("f"))
        np.testing.assert_array_equal(got, v)
        self.assertGreater(np.max(abs(got - v.astype("f"))), 0)
        with self.assertRaises(ValueError):
            verified(case, raw, np.roll(v, 1))
        with self.assertRaises(ValueError):
            verified(case, raw.astype(float), v)


class ContinuousWitness(unittest.TestCase):
    def test_direct_float_history_is_not_a_certified_stream(self):
        from boundary import single
        import representation as rep

        c = list(rep.design.design())[7]
        witness = single(("transfer", 7, c, 0.9))
        for d in witness:
            with self.subTest(mode=d["encoding"]):
                if d["encoding"] == "float32":
                    # The uncontrolled copy is still unsuitable. Do not count it as a pass.
                    self.assertGreater(abs(d["delta_deg"]), 0.01)
                else:
                    self.assertLess(abs(d["delta_deg"]), 1e-6)
                    self.assertLess(abs(d["max_leg_rad"]), 1e-6)
                    self.assertLess(abs(d["max_wheel_rad_s"]), 1e-5)


class MathChecks(unittest.TestCase):
    def test_protocol_shapes_and_rejected_inputs(self):
        from preflight_math import check

        result = check()
        self.assertEqual(result["updates"], 0)
        self.assertEqual(result["samples"], 0)
        self.assertEqual(result["gaussian_axes"], 16)
        self.assertEqual(result["bad_batches"], 4)
        self.assertGreaterEqual(result["invalid_kl"], 6)


class Endurance(unittest.TestCase):
    def test_hip_projection_cannot_drop_on_a_one_tick_rate_peak(self):
        from time_band import trial

        for key in (("angle", 0.5, -1.3, 171, 42), ("both", 0.9, 1.3, 147, 41)):
            with self.subTest(key=key):
                r = trial(key, *paired())
                self.assertEqual((r["pre"], r["clips"], r["wheel"]), (0, 0, 0))

    def test_recoil_after_4_s(self):
        from time_band import problem, trial

        for n, m in ((167, 233), (150, 23)):
            with self.subTest(n=n, m=m):
                r = trial(("angle", 0.9, 1.3, n, m), *paired())
                self.assertLessEqual(abs(r["error"]), 2)
                self.assertFalse(problem(r))
