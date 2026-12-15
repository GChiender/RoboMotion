import unittest
from pathlib import Path
from s2r_initial import catalog as c


def one(**kw):
    return dict(dict(group="D2",event="3",turns="1",i="29",start_ns="101",return_ns="202",
                     degree="360",imu_error_deg=".3",sr9_error_deg="3.25"),**kw)


def two(**kw):
    return dict(dict(source="D2",tag="baseline",history="reset",event="3",turns="1",i="29",
                     start_ns="101",end_ns="202",delta="3.25"),**kw)


class CatalogTest(unittest.TestCase):
    def test_turn_identity(self):
        self.assertEqual([1,2],[r['turns'] for r in c.pair(
            [one(),one(turns='2',degree='720')],[two(),two(turns='2')])])
    def test_duplicate(self):
        with self.assertRaises(ValueError):c.pair([one(),one()],[two()])
        with self.assertRaises(ValueError):c.pair([one()],[two(),two()])
    def test_bad_clock(self):
        with self.assertRaises(ValueError):c.pair([one()],[two(end_ns='203')])
    def test_model_skew(self):
        with self.assertRaises(ValueError):c.pair([one()],[two(delta='4.12')])
    def test_hygiene(self):
        self.assertEqual(c.clean({'imu_shift_-100':'5'}),{'imu_shift_minus100':'5'})
        with self.assertRaises(ValueError):c.clean({'a_-1':1,'a_minus1':2})
        with self.assertRaises(ValueError):c.clean({'q"':0})
    def test_denominator(self):
        with self.assertRaises(ValueError):c.pair([one(),one(turns='2')],[two()])
