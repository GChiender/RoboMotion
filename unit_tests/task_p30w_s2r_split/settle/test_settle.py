import unittest
import math
from s2r_split import settle as s

def record(key,t,v=1.0):
    return dict(key=key,session=key[0],lead=t,sign_match=1,peak_tilt=1.,**dict.fromkeys(s.METRICS,v))

class Choice(unittest.TestCase):
    def setUp(self):
        self.db={(k,t):record(k,t) for k in s.TRAIN for t in s.GRID}
        for k in s.TRAIN:
            self.db[k,0].update(abs_deg=0.)
            self.db[k,40].update(abs_deg=.9)
            self.db[k,80].update(abs_deg=.8)
    def result(self):
        return s.choose(list(self.db.values()))[0]
    def test_target(self):self.assertEqual(self.result(),80)
    def test_five_equal(self):
        for k in s.TRAIN:self.db[k,40].update(gyro=.85)
        self.assertEqual(self.result(),40)
    def test_prioritize(self):
        for k in s.TRAIN:self.db[k,80].update(abs_deg=.1,leg=1.10001)
        self.assertEqual(self.result(),40)
    def test_sign(self):
        self.db[s.TRAIN[0],80].update(sign_match=0)
        self.assertEqual(self.result(),40)
    def test_peak(self):
        self.db[s.TRAIN[0],80].update(peak_tilt=15.00001)
        self.assertEqual(self.result(),40)
    def test_no_feasible(self):
        for k,t in self.db:
            if t!=120:self.db[k,t]['peak_tilt']=16
        self.assertEqual(self.result(),80)
    def test_tie(self):
        for k in s.TRAIN:self.db[k,40].update(abs_deg=.8)
        self.assertEqual(self.result(),40)
    def test_missing(self):
        del self.db[s.TRAIN[0],80]
        with self.assertRaises(ValueError):self.result()
    def test_duplicate(self):
        with self.assertRaises(ValueError):s.choose([*self.db.values(),self.db[s.TRAIN[0],80]])
    def test_nonfinite(self):
        self.db[s.TRAIN[0],80].update(leg=math.inf)
        with self.assertRaises(ValueError):self.result()
    def test_leak(self):
        self.db[s.TRAIN[0],80].update(session='D')
        with self.assertRaises(ValueError):self.result()
    def test_leak_keys(self):
        for t in s.GRID:self.db[s.TRAIN[0],t]['key']='D9'
        with self.assertRaises(ValueError):self.result()
    def test_invalid_reference(self):
        for k in s.TRAIN:self.db[k,120].update(abs_deg=0.)
        with self.assertRaises(ValueError):self.result()

class Decision(unittest.TestCase):
    def setUp(self):
        self.old=dict(signs=4,worst=2.,peak=8.,session='D',lead=120,**dict.fromkeys(s.METRICS,1.))
        self.new=dict(self.old,lead=40,**dict.fromkeys(s.METRICS,.9))
        self.c=dict(session='C',lead=40,score=.99,admitted=True)
        self.ratios=[.9]*16
    def result(self):return s.decision(self.c,self.old,self.new,self.ratios)['accept']
    def test_ok(self):
        self.ratios[3]=1.10
        self.assertTrue(self.result())
    def test_train_rejected(self):
        self.c.update(admitted=False)
        self.assertFalse(self.result())
    def test_not_better(self):
        self.new.update(leg=1.)
        self.assertFalse(self.result())
    def test_axis(self):
        self.ratios[1]=1.10001
        self.assertFalse(self.result())
    def test_worst(self):
        self.new.update(worst=2.01)
        self.assertFalse(self.result())
    def test_sign_loss(self):
        self.new.update(signs=3)
        self.assertFalse(self.result())
    def test_missing_axis(self):
        self.ratios.pop()
        with self.assertRaises(ValueError):self.result()
    def test_changed(self):
        self.new.update(lead=240)
        with self.assertRaises(ValueError):self.result()

class Clock(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(s.locate([8000,9000,10000,13000],[6500,8100,9900,10400],10000,800,5000,2000),(1,1))
        self.assertEqual(s.locate([8000,9000,10000,13000],[6500,8100,9900,10400],10000,0,5000,2000),(2,2))
    def test_stale(self):
        with self.assertRaises(ValueError):s.locate([1,2,3],[1,2],4,0,1,0)
    def test_invalid(self):
        with self.assertRaises(ValueError):s.locate([1,2,3],[1,2],4,-1,10,10)
