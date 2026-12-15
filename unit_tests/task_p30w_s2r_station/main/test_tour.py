import unittest
from unittest.mock import patch
from s2r_station import tour
class Tour(unittest.TestCase):
 def test_scope(self):
    for l in [[],['K601','K601'],['K633'],['/tmp'],['K6']]:
        with self.assertRaises(ValueError):tour.valid(l)
 def test_all(self):
    self.assertEqual(len(tour.IDS),32)
    tour.valid(['K602','K632'])
 def test_block(self):
    with patch.object(tour,'launch',return_value=dict(site='K601',passed=0)) as f:
        r=tour.serial(['K601','K602'])
        self.assertEqual((f.call_count,r['state']),(1,'REVIEW'))
