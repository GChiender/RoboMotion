import unittest
from types import SimpleNamespace
import numpy as np
from preflight import contract
from causal import Window, Observe, audit_axis, one, verify_one, PARAM


class Causal(unittest.TestCase):
    def test_gate_only_on_target_burst(self):
        for c in contract.PLAN:
            w = Window(c)
            a = contract.source(c)
            y = []
            phases = []
            for i, x in enumerate(a):
                v, step = w.tick(x, i)
                y.append(v)
                phases.append(step)
            w.finish()
            self.assertEqual(phases, [-1] * (len(a) - 93) + list(range(18)) + [-1] * 75)
            np.testing.assert_array_equal(y, contract.rep.plan(c)[0])
            self.assertEqual(w.skipped, 18 * int(c["history"] != "none"))

    def test_reject_early_finish_repeat_and_invalid_code(self):
        c = contract.PLAN[0]
        v = contract.source(c)[0]
        for fail in (
            lambda w: w.finish(),
            lambda w: w.tick(v, 1),
            lambda w: w.tick(float(v), 0),
            lambda w: w.tick(0, 0),
            lambda w: w.tick(v, False),
        ):
            w = Window(c)
            with self.assertRaises(ValueError):
                fail(w)
            with self.assertRaises(ValueError):
                w.tick(v, 0)
        w = Window(c)
        w.tick(v, 0)
        with self.assertRaises(ValueError):
            w.tick(v, 0)
        with self.assertRaises(ValueError):
            w.tick(v, 1)

    def test_actors_do_not_need_any_future_or_physics_only_value(self):
        c = SimpleNamespace(angle=0.1, offset=-0.2, slow_angle=0.3)
        world = SimpleNamespace(
            tick=2600,
            period=40,
            gyro=np.ones(3),
            down=np.array([0.0, 0.0, -1.0]),
            q_sample=np.zeros(16),
            dq_sample=np.ones(16),
            mit=np.zeros((16, 6)),
            controller=c,
        )
        h = Observe()
        obs = h.next(world, (0.0, 0.0, 0.36))
        self.assertEqual(obs.shape, (271,))
        np.testing.assert_array_equal(obs[:53], obs[212:265])
        with self.assertRaises(ValueError):
            h.next(world, (0.0, 0.0, 0.36))
        for name in ["angle", "offset", "slow_angle"]:
            v = getattr(c, name)
            setattr(c, name, np.nan)
            with self.assertRaises(ValueError):
                Observe().next(world, (0.0, 0.0, 0.36))
            setattr(c, name, v)
        with self.assertRaises(ValueError):
            Observe().next(world, (0.0, 1.0, 0.36))

    def test_joint_isolation_and_delta(self):
        t = np.zeros((1, 16, 6))
        t[:, :, 3:] = [10.0, 2.0, 15.0]
        bounds = np.tile([-1.0, 1.0], (12, 1))
        r = audit_axis(t, bounds)
        self.assertEqual((r["attempts"], r["slew"], r["limited"]), (32, 16, 0))
        t[0, 2, 0] = 1.0
        t[0, 12, 1] = -15.0
        self.assertEqual(audit_axis(t, bounds)["limited"], 2)
        t[0, 2, 0] = 1.2
        with self.assertRaises(ValueError):
            audit_axis(t, bounds)

    def test_open_history_is_reconstructible(self):
        for i in (0, 3):
            r = one((i, contract.PLAN[i], 0.7))
            verify_one({k: str(x) for k, x in r.items()}, i, 0.7)
            for change in (
                {"attempts": "575"},
                {"observations": "nonfinite"},
                {"observed": "17"},
                {"prior_controlled": "1"},
                {"tail": "74"},
            ):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    verify_one({**{k: str(x) for k, x in r.items()}, **change}, i, 0.7)


class SignedZero(unittest.TestCase):
    def test_reference_only_normalization(self):
        from causal import archived_sign

        for c in contract.PLAN[:10]:
            code = contract.source(c)
            hist = np.zeros((len(code) + 65, 271), np.float32)
            x = contract.shape(code)
            for j in range(5):
                hist[65:, 52 + 53 * j] = x[np.maximum(0, np.arange(len(x)) - 4 + j)]
            copy = hist.copy()
            old, n = archived_sign(c, hist)
            self.assertEqual(n, 365 + 5 * c["gap"] if c["rate"] < 0 else 0)
            self.assertEqual(hist.tobytes(), copy.tobytes())
            self.assertEqual(hist[-93:-75].tobytes(), old[-93:-75].tobytes())
            hist[-1, 264] = 1.0e-9
            with self.assertRaises(ValueError):
                archived_sign(c, hist)
