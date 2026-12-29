import unittest
import numpy as np
from core_v03.controller import TURNS
from brake_mirror import pair_ids, common, grid, trial, audit, plan
from mid_times import contract


class FrequencyChecks(unittest.TestCase):
    def test_identical_duration_and_opposite_sources(self):
        self.assertEqual(
            [len(pair_ids(x)) for x in ("phase", "length", "both")], [100, 80, 60]
        )
        self.assertEqual(len(grid()), 2880)
        for i, j in pair_ids("both"):
            a, b = contract.PLAN[i], contract.PLAN[j]
            for field in ("gap", "n", "phase_index", "history"):
                self.assertEqual(a[field], b[field])
            np.testing.assert_array_equal(contract.source(a), -contract.source(b))
        with self.assertRaises(ValueError):
            pair_ids("best")

    def test_restore_when_aborting(self):
        saved = TURNS.copy()
        with self.assertRaises(ValueError):
            with common("any"):
                pass
        for name, sign in [("left", 1), ("right", -1)]:
            with self.assertRaisesRegex(ValueError, "abort"):
                with common(name):
                    for index in (-1, 1):
                        self.assertEqual(TURNS[index][0], saved[sign][0])
                        self.assertIs(TURNS[index][1], saved[index][1])
                    raise ValueError("abort")
            self.assertEqual(TURNS, saved)

    def test_original_identity_and_counterfactual(self):
        index = grid().index((40, "nominal", "0.7"))
        expected = plan()
        saved = TURNS.copy()
        a, b = (trial((m, index)) for m in ("left", "right"))
        self.assertEqual(TURNS, saved)
        self.assertEqual((a["unchanged"], b["unchanged"]), (1, 0))
        self.assertEqual(a["physical_sha"], a["original_sha"])
        self.assertNotEqual(b["physical_sha"], a["physical_sha"])
        self.assertEqual(a["source"], b["source"])
        self.assertEqual(plan(), expected)
        audit(a, "left", index)
        for k, v in (
            ("outside", 2),
            ("physical_sha", "a" * 64),
            ("source", "x"),
            ("goal", 0),
            ("case", 39),
        ):
            with self.assertRaises(ValueError):
                audit(dict(a, **{k: v}), "left", index)
