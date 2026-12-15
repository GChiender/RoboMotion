import unittest,copy
from s2r_recheck import combo as c
class Keep(unittest.TestCase):
    def test_regression(self):
        self.assertTrue(callable(getattr(c,'keep',None)))
        e={'joint':'hip','pair':{'interval_within_4ms':True}}
        x=dict(depth_mm=2.,scores={'sit':dict(passed=True,passed_axes=16)},edges={'release':[e]})
        self.assertTrue(c.keep(x,x))
        for name in ('timing','score','depth'):
            y=copy.deepcopy(x)
            if name=='timing':y['edges']['release'][0]['pair']=None
            if name=='depth':y['depth_mm']=12.
            if name=='score':y['scores']['sit']['passed']=False
            self.assertFalse(c.keep(y,x))
