import unittest
import numpy as np
from study import observe, dyn, MS, edges


class Timing(unittest.TestCase):
    def test_isolated_edge_skips_continuous_changes_and_heart(self):
        t = np.arange(50, dtype=np.int64)*2*MS
        targets = np.zeros((len(t), 16, 7))
        targets[:,:,6] = np.arange(len(t))[:,None]
        targets[17:,3,1] = -1.
        targets[17:,3,4] = 3.
        targets[12:,0,0] = np.arange(len(t)-12)
        hits = edges(t, targets, 30*MS)
        self.assertEqual([(h["joint"], h["send_ns"], h["field"]) for h in hits],
                         [("FL_foot_joint",34*MS,"velocity")])

    def test_missing_initial_state_rejects_only_this_window(self):
        w = dict(joint_names=dyn.JOINTS,target_fields=dyn.TARGET_FIELDS,send_ns=np.arange(10)+100)
        try:
            detail, inputs = observe(w, {"kind":"stand"}, 100, 6)
        except ValueError as exc:
            self.fail(f"rejection aborted batch: {exc}")
        self.assertIsNone(inputs)
        self.assertIn("missing causal initial state",detail["error"])

    def test_passive_wheel_damping_does_not_launch_motion(self):
        t = np.arange(50, dtype=np.int64)*2*MS
        targets = np.zeros((len(t),16,7))
        targets[:,3,4] = 2
        targets[17:,3,4] = 5
        targets[17:,3,0] = 12.5
        self.assertEqual(edges(t,targets,30*MS),[])
        targets[17:,3,1] = -.4
        self.assertEqual(edges(t,targets,30*MS)[0]["send_ns"],34*MS)
