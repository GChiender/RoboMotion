import unittest
import numpy as np

class BrakeTest(unittest.TestCase):
    @staticmethod
    def wheels():
        return np.tile([0.,0.,0.,0.,5.,60.],(16,1))

    def test_causality(self):
        from s2r_contact.grade import Hold
        brake=Hold(8)
        m=self.wheels()
        np.testing.assert_array_equal(brake.apply([0]*3,m),m)
        moving=m.copy()
        moving[-4:,4]=3
        moving[-4:,1]=.1
        np.testing.assert_array_equal(brake.apply([0,0,.1],moving),moving)
        u=brake.apply([0]*3,m)
        self.assertTrue(np.all(u[-4:,4]==8.))
        u[-4:,4]=5.
        np.testing.assert_array_equal(u,m)
        np.testing.assert_array_equal(m,self.wheels())
        np.testing.assert_array_equal(brake.apply([.1,0,0],moving),moving)

    def test_guard(self):
        from s2r_contact.grade import Hold
        with self.assertRaises(ValueError):Hold(120)
        brake=Hold(8)
        m=self.wheels()
        brake.apply([.1,0,0],m)
        for i in (1,2,3,4,5):
            bad=m.copy()
            bad[-2,i]+=1.
            with self.assertRaises(ValueError):brake.apply([0.,0.,0.],bad)
        with self.assertRaises(ValueError):brake.apply([float('nan'),0,0],m)

    def test_rank(self):
        from s2r_contact.grade import rank
        def point(p,r,a,t,k):
            return dict(passes=p,rebound=r,accepted=a,worst_stop_ms=t,kd=k)
        a=point(6,1,81,2200,6)
        b=point(8,0,101,1800,8)
        c=point(8,0,101,1800,10)
        d=point(8,1,101,1500,10)
        self.assertIs(max((a,b,c,d),key=rank),b)

    def test_terminal(self):
        from s2r_contact.grade import terminal
        self.assertAlmostEqual(terminal(2.,5),9.53,delta=.02)
        self.assertLess(terminal(2.,8),terminal(2.,5))
        self.assertAlmostEqual(terminal(-2.,5),-terminal(2.,5))

class EvidenceTest(unittest.TestCase):
    def test_hold_proof(self):
        from s2r_contact.grade_audit import evidence
        cmd=np.array([[0.,0.,0.],[.1,0.,0.],[0.,0.,0.],[.1,0.,0.]])
        raw=np.tile([0.,0.,0.,0.,5.,60.],(4,16,1))
        mask=np.array([False,False,True,False])
        control=raw.copy()
        control[2,-4:,4]=12
        evidence(cmd,raw,control,mask,12)
        with self.assertRaises(ValueError):evidence(cmd,raw,control,~mask,12)
        with self.assertRaises(ValueError):evidence(cmd,raw,control,mask,10)
        control[2,0,4]=12
        with self.assertRaises(ValueError):evidence(cmd,raw,control,mask,12)

    def test_stop_window(self):
        from s2r_contact.grade_audit import window
        rates=np.zeros((125,2))
        rates[79,0]=.02
        rates[104,0]=.01
        self.assertFalse(window(rates,480)[2])
        self.assertTrue(window(rates,500)[2])
        rates[104,1]=.051
        self.assertFalse(window(rates,500)[2])

    def test_paired_decision(self):
        from s2r_contact.grade_audit import impact
        self.assertEqual(impact(1,0,1),'新增通过')
        self.assertEqual(impact(0,0,1),'不可比')
        self.assertEqual(impact(1,1,0),'退化')

class LocalAblation(unittest.TestCase):
    def test_skip_first_only(self):
        from s2r_contact.grade_slice import LaterHold
        m=BrakeTest.wheels()
        policy=LaterHold(12)
        out=[policy.apply([x,0.,0.],m)[-1,4] for x in (0.,.2,.1,0.,0.,.1,0.,0.,.15,0.)]
        self.assertEqual(out,[5,5,5,5,5,5,12,12,5,12])

class ManifestPaths(unittest.TestCase):
    def test_relative_only(self):
        from pathlib import Path
        from s2r_contact.grade_proof import safe_name
        self.assertEqual(safe_name(Path('/source'),Path('/source/Tools/pkg.py')),'Tools/pkg.py')
        for path in ('/other/Tools/pkg.py','/source/../secrets','/source/sub/../../file'):
            with self.assertRaises(ValueError):
                safe_name(Path('/source'),Path(path))
