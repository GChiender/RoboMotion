import unittest
from s2r_recheck.rgb_report import ticks
from s2r_rgb.inputs import MS

class UseClocks(unittest.TestCase):
    def test_stale_intervening_batch_and_age(self):
        samples=[dict(ready_ns=q*MS,age_ns=a*MS,invalid=flags,conversion_ns=0) for q,a,flags in [
                   (0,230,[]),(24,260,['age']),(27,150,[]),(150,1,[])]]
        r=ticks(samples,0,150*MS,0)
        self.assertEqual(r['ticks'],8)
        self.assertEqual(r['prefix_ticks'],2)
        self.assertEqual(r['fresh_ticks'],6)
    def test_no_release_on_no_clock(self):
        r=ticks([dict(ready_ns=0,age_ns=None,invalid=['clock'],conversion_ns=0)],0,100*MS,0)
        self.assertEqual(r['fresh_ticks'],0)
