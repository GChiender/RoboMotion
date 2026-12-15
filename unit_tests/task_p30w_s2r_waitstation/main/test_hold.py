from unittest import TestCase
import numpy as np
from s2r_waitstation.motion import duration

class Hold(TestCase):
    def data(self):
        x=np.zeros((80,20));x[:,0]=np.arange(80)*20;x[:,1]=3
        x[:,[6,17]]=1
        return dict(observations=x,plant=np.zeros((80,45)),command=np.zeros((80,3)),requested=np.zeros((80,3)))
    def test_timebase(self):
        z=self.data()
        z['plant'][4,0]=.003
        z['plant'][74,7]=.008
        z['plant'][75,7]=.25
        r=duration(z,100,1500,3)
        self.assertEqual((r['ticks'],r['drift_mm'],r['peak_speed']),(70,3.,.008))
    def test_movement_veto(self):
        for key,i,val in [('command',1,.1),('requested',2,.1),('observations',6,0),('observations',17,0),
                          ('observations',1,2),('plant',0,float('nan')),('observations',0,-1)]:
            z=self.data()
            z[key][10,i]=val
            with self.assertRaises(ValueError):duration(z,100,1500,3)
    def test_clock(self):
        for start,end in ((0,1400),(100,1501),(100,100),(100,1800)):
            with self.assertRaises(ValueError):duration(self.data(),start,end,3)
