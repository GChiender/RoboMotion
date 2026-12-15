import unittest
from s2r_mission import recover as r

class TestMeter(unittest.TestCase):
    def setUp(self):
        self.guard=r.Cross((4.,6.))
    def drive(self,mode=None,bias=.33):
        for i in range(180):
            at=i*20
            local=(bias+4+.001*i,5.)
            packet=None
            if i>=2:
                j=i-2
                packet=r.measure((4+.001*j,5.,.3),(4.,6.),j,j*20)
                if mode and i>=20:
                    local,packet=mode(i,local,packet)
            ret=self.guard.step(at,local,packet)
            if ret:return at,ret
        return None,None
    def test_bias(self):
        self.assertEqual(self.drive(),(None,None))
    def test_freeze(self):
        self.assertEqual(self.drive(lambda i,l,p:((4.350,5.),p)),(460,'disagreement'))
    def test_lost(self):
        self.assertEqual(self.drive(lambda i,l,p:(l,None)),(400,'missing'))
    def test_wrong(self):
        self.assertEqual(self.drive(lambda i,l,p:(l,dict(p,stream='pair'))),(400,'identity'))
    def test_repeat(self):
        self.assertEqual(self.drive(lambda i,l,p:(l,dict(p,seq=17))),(400,'duplicate_seq'))
    def test_relabel(self):
        self.assertEqual(self.drive(lambda i,l,p:(l,dict(p,sample=340))),(400,'frozen_sample'))
    def test_invalid(self):
        self.assertEqual(self.drive(lambda i,l,p:(l,dict(p,ranges=[float('nan')]*4))),(400,'ranges'))
    def test_latch(self):
        self.assertEqual(self.guard.step(0,None,None),'odometry')
        self.assertEqual(self.guard.step(0,(1,2),None),'odometry')
    def test_gap(self):
        self.assertIsNone(self.guard.step(0,(1,2),None))
        self.assertEqual(self.guard.step(40,(1,2),None),'host_tick')
    def test_width(self):
        packet=r.measure((1.,2.,.2),(8,7),5,100)
        for a,b in [(1,-1),(-1,1)]:
            packet['ranges']=[v+c*.00005 for v,c in zip(r.ideal((1,2,.2),(8,7)),[a,b,b,a])]
            x,y=r.solve(packet['ranges'],(8,7))
            for pair,target in [(x,1.),(y,2.)]:
                self.assertTrue(pair[0]<target<pair[1])
    def test_static(self):
        for i in range(250):
            ph=r.measure((1,2,.4),(4.,6.),i-2,i*20-40) if i>=2 else None
            self.assertIsNone(self.guard.step(i*20,(1,2),ph))
    def test_common_failure(self):
        # Constant simulated observations can also be generated from a shared stale pose.
        for i in range(250):
            ph=r.measure((1,2,.4),(4.,6.),i-2,i*20-40) if i>=2 else None
            self.assertIsNone(self.guard.step(i*20,(1,2),ph))
    def test_triangle(self):
        self.assertEqual(self.drive(lambda i,l,p:(l,dict(p,ranges=[1.]*4))),(400,'geometry'))
    def test_inconsistent(self):
        self.assertEqual(self.drive(lambda i,l,p:(l,dict(p,ranges=[13.,13.,17.,17.]))),(400,'geometry'))
    def test_bad_calibration(self):
        with self.assertRaises(ValueError):
            r.Cross((float('nan'),6.))
    def test_clock_uncertain(self):
        self.assertEqual(self.drive(lambda i,l,p:(l,dict(p,error_ns=250001))),(400,'schedule'))
    def test_future(self):
        self.assertEqual(self.drive(lambda i,l,p:(l,dict(p,generated=401))),(400,'causality'))
    def test_speed_boundary(self):
        for i in range(250):
            s=i-2
            pkt=r.measure((1+s*.01,2.,.4),(4,6),s,s*20) if s>=0 else None
            # ±250 microseconds at ±0.5 m/s are covered by the same spatial interval.
            xy=(1+i*.01+.000125*(-1)**i,2.)
            self.assertIsNone(self.guard.step(i*20,xy,pkt))
