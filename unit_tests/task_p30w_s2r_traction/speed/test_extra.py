import unittest
import numpy as np
from s2r_traction.speed_extra import timeline,compare

class Additional(unittest.TestCase):
    def test_schedule(self):
        t=np.arange(100)
        p=timeline(t,16)
        self.assertEqual(p.tolist(),[0,16,32,48,64,80])
    def test_compare(self):
        use=np.array([[1,1,0,0],[1,1,0,0],[1,1,1,0],[1,0,0,0]],bool)
        truth=use.copy();truth[2,0]=False
        lower=np.array([.05,.12,.13,np.nan])
        speed=np.array([[.05,0,0,0],[.13,0,0,0],[1.,0,0,0],[0,0,0,0]])
        s=compare(use,truth,lower,speed)
        self.assertEqual((s['pairs'],s['invalid'],s['over50'],s['unsupported50'],s['false50']),(3,1,2,1,1))
