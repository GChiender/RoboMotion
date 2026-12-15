from unittest import TestCase
from s2r_endtour import patrol
class Dispatch(TestCase):
    def test_distinct(self):
        cases=patrol.choose(patrol.layouts(),None,30)
        self.assertEqual(len(cases),30)
        self.assertEqual(len(set(v['family'] for v in cases)),30)
    def test_bounds(self):
        atlas=patrol.layouts()
        for site,n in [('V708',1),('V799',None),('..',None),(None,124),(None,0),(None,-1)]:
            with self.assertRaises(ValueError):patrol.choose(atlas,site,n)
    def test_formal(self):
        for mode,count in [('normal',3),('detour',3),('reject',0)]:
            result=patrol.replay('F01',None,mode,None)
            self.assertEqual(result['stations'],count)
            self.assertFalse(result['device'])
            self.assertEqual(result['complete'],int(mode!='reject'))
