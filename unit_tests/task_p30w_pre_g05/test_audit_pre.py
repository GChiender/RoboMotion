import json
from pathlib import Path
from unittest import TestCase

import audit_pre as audit


class Audit(TestCase):
    def setUp(self):
        self.spec = json.loads((Path(__file__).parent / "design.json").read_text())

    def test_budget_does_not_count_tail(self):
        self.assertEqual(audit.budget(self.spec), (3600, 72))
        self.spec["proposed"]["slowdown_ticks"] = 93
        with self.assertRaises(ValueError):
            audit.budget(self.spec)

    def test_proposal_cannot_turn_on_training(self):
        self.spec["training_authorized"] = True
        with self.assertRaises(ValueError):
            audit.budget(self.spec)

    def test_distinct_validation(self):
        self.assertEqual(audit.partition(self.spec), 200)
        self.spec["proposed"]["holdout"]["minimum_target_ticks"] = 150
        with self.assertRaises(ValueError):
            audit.partition(self.spec)

    def test_no_silent_omission(self):
        with self.assertRaises(ValueError):
            audit.read("时间线.csv", 4)
        self.assertEqual(len(audit.read("时间线.csv", 5)), 5)
