"""Offline diagnostics cannot grant training authorization or mask a missing trajectory."""

import unittest
from measure import ROOT, rows
from readiness import paired_baselines, inventory, exposure


class Preflight(unittest.TestCase):
    def test_nonfinite_or_missing_trace_fails_closed(self):
        data = rows(ROOT / "verified/preflight/mid.csv")
        paired_baselines(data)
        for update in (
            dict(quiet500="0"),
            dict(active="17"),
            dict(error_deg="nan"),
            dict(pre="1"),
            dict(physical_sha=""),
            dict(slow_ticks="19"),
            dict(zero_exact="0"),
            dict(raw_sha="0" * 64),
        ):
            with self.subTest(replace=update), self.assertRaises(ValueError):
                paired_baselines([{**data[0], **update}, *data[1:]])
        for bad in (data[:-1], data[:1] + data[:-1], data + data[:1]):
            with self.assertRaises(ValueError):
                paired_baselines(bad)

    def test_precheck_has_no_route_to_authorize_training(self):
        d = inventory()
        self.assertFalse(d["allow_training"])
        self.assertFalse(d["holdout_read"])
        self.assertEqual(d["ppo_samples"], 0)
        self.assertEqual(d["updates"], 0)
        self.assertEqual(d["opportunities_per_mu"], 3600)
        self.assertEqual(len(d["zero_overlay"]), 3)
        self.assertEqual(d["rooms"]["matched_actions"], 340)
        self.assertEqual(d["independent_real"]["accepted_sessions"], 0)

    def test_mismatch_invalidates_probes(self):
        a = rows(ROOT / "verified/preflight/coupled.csv")
        for bad in (
            a[1:],
            a[:-1] + a[:1],
            [{**a[0], "plus_limits": "1"}, *a[1:]],
            [{**a[0], "minus_final": "inf"}, *a[1:]],
        ):
            with self.assertRaises(ValueError):
                exposure(bad, 1)
