import unittest
import numpy as np
from s2r_crossdepth.common import Freeze, Gate

class FaultTest(unittest.TestCase):
    def test_copy(self):
        f=Freeze('front')
        for name in ('front','rear','depth'):
            x=np.array([1])
            f.frame(name,8700,x)
            x[0]=2
            self.assertEqual(f.frame(name,8800,x)[0],2 if name=='rear' else 1)
            self.assertEqual(f.frame(name,14500,x)[0],2)
    def test_missing_history(self):
        with self.assertRaises(ValueError):Freeze('all').frame('front',8800,np.zeros(1))
    def test_dynamic(self):
        for changes,move in [(True,True),(False,False),(False,True)]:
            g=Gate()
            for i in range(11):
                active=g.tick(20*i,i//5,'x',[(i,'z' if not changes else str(i))] if i%2==0 else [],(.001*i if move else 0.,0.))
                self.assertEqual(active,move and not changes and i==10)
            self.assertEqual(g.tick(220,3,'y',[(12,'other')],(.011,0.)),active)
    def test_no_new_serial(self):
        g=Gate()
        for i in range(25):
            self.assertFalse(g.tick(20*i,1,'x',[(i,'a')],(.001*i,0.)))
    def test_range_on_explicit_joint_outage_only(self):
        for mode in ('front','all','pair','short','expired','clean','total'):
            f=Freeze(mode)
            self.assertTrue(f.range_read(8760,True))
            self.assertEqual(f.range_read(8800,False),mode=='total')
            self.assertFalse(f.range_read(14520,False))
    def test_fault_recovery(self):
        for mode in ('short','expired'):
            f=Freeze(mode)
            self.assertTrue(f.active('depth',9280))
            self.assertFalse(f.active('front',9300))
    def test_only_review_record_length(self):
        from s2r_crossdepth.common_extend import extend
        line='if t-finished>=600 and cam.settle.stop:break'
        text='threshold=600\n'+line+'\nif t-finished>=8000:break'
        self.assertEqual(extend(text),text.replace('>=600','>=7600'))
        with self.assertRaises(ValueError):extend(text+line)
