from pathlib import Path
import sys, unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'Tools/p30w_motion'))
from s2r_cycle.inspect_rooms import peaks, panel, receipt


class AuditTest(unittest.TestCase):
    def test_peaks(self):
        a=np.zeros((30,45))
        a[1,12]=1
        a[3,7:9]=[3,4]
        result=peaks(a,np.zeros((80,2)))
        self.assertEqual(np.shape(result),(4,2))
        np.testing.assert_array_equal(result,[[0,0],[5,1],[5,1],[0,0]])

    def test_warm(self):
        warm=np.zeros((80,2))
        warm[-1,1]=.06
        with self.assertRaises(ValueError):
            peaks(np.zeros((20,45)),warm)

    def test_images(self):
        rgb=np.zeros((116,192,3),np.uint8)
        rgb[20:50,20:50,0]=255
        self.assertEqual(panel(rgb),'alarm')
        rgb[60:90,20:50,1]=255
        with self.assertRaises(ValueError):
            panel(rgb)

    def test_receipt(self):
        x=dict(accepted=True,id='abc',index=4,ms=1800,pos=.02,ang=2,velocity=.002,omega=.01)
        for mutation in [dict(id='fake'),dict(ms=1900),dict(velocity=.003),dict(accepted=False)]:
            with self.assertRaises(ValueError):
                receipt(dict(x,**mutation),'abc',4,1800,[.02,2,.002,.01])

    def test_failing_even_if_record_matches(self):
        x=dict(accepted=True,id='abc',index=4,ms=1800,pos=.02,ang=6,velocity=.002,omega=.01)
        with self.assertRaises(ValueError):
            receipt(x,'abc',4,1800,[.02,6,.002,.01])
