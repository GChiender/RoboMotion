from unittest import TestCase
from s2r_unified.lookup import lookup
class Queries(TestCase):
    def test_real_incident(self):
        reply=lookup('window','D1','1797070193253121179','1797070193253121180')
        self.assertEqual(sorted(r['channel'] for r in reply['board']),['imu','state'])
        self.assertTrue(all(x['line']>0 for x in reply['board']))
    def test_motion(self):
        rows=lookup('motion','D1')['segments']
        self.assertEqual(len(rows),13)
        self.assertEqual([r['rx_imu'] for r in rows if r['segment']=='run'],[7])
    def test_new_image(self):
        result=lookup('site','V706')
        self.assertEqual(result['prior_both'],1)
        self.assertFalse(result['live'])
        self.assertEqual([r['complete'] for r in result['runs'] if r['profile']=='pauseC'],[1])
    def test_excluded(self):self.assertEqual(lookup('site','V707')['prior_both'],0)
    def test_bad(self):
        with self.assertRaises(ValueError):lookup('site',"V706' OR 1=1 --")
    def test_missing(self):
        with self.assertRaises(ValueError):lookup('motion','D2')
    def test_coverage(self):
        with self.assertRaises(ValueError):lookup('window','C1','0','123')
    def test_inverted(self):
        with self.assertRaises(ValueError):lookup('window','D1','1797070193253121180','1797070193253121179')
