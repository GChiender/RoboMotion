import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from s2r_jointpatrol.optic_math import fit

def rays():
    g=np.random.default_rng(56)
    a=g.uniform(-.42,.42,(72,3))
    a[:,0]=1.
    a/=np.linalg.norm(a,axis=1)[:,None]
    return [a,-a]

class JointTest(unittest.TestCase):
    def test_rotation(self):
        a=rays();true=np.array([.5,-1.,6.])
        rotation=Rotation.from_rotvec(np.radians(true)).as_matrix()
        for move in (True,False):
            w,t,condition,r=fit(a,[u@rotation for u in a],move)
            np.testing.assert_allclose(w,true,atol=1e-8)
            self.assertLess(np.linalg.norm(t)+r,1e-8)

    def test_parallax(self):
        a=rays()
        shift=np.array([0.,.01,0.])
        b=[(u-shift)/np.linalg.norm(u-shift,axis=1)[:,None] for u in a]
        w,t,_,_=fit(a,b)
        np.testing.assert_allclose(t,shift,atol=.00001)
        self.assertLess(np.linalg.norm(w),.002)

    def test_sparse(self):
        a=rays()
        for bad in ([a[0][:7],a[1]], [a[0][:1].repeat(15,0)]*2, [a[0]*0.,a[1]]):
            with self.assertRaises(ValueError):fit(bad,bad)

from s2r_jointpatrol.optic_math import GRID,best

class PhaseTest(unittest.TestCase):
    def test_delta_order(self):
        scores=np.stack(((GRID-13)**2,(GRID-5)**2))
        self.assertEqual(best(scores),(9,8))
        self.assertEqual(best(scores[::-1]),(9,-8))

    def test_bad(self):
        with self.assertRaises(ValueError):best(np.ones((2,60)))
        with self.assertRaises(ValueError):best(np.full((2,61),np.nan))

from s2r_jointpatrol.optic_math import resample,reason

class QualityTest(unittest.TestCase):
    def test_resample(self):
        a=np.stack(((GRID-13)**2,(GRID-5)**2))
        dist=resample(np.stack([a]*9),[0,0,1,1,1,1,2,2,2])
        self.assertEqual(dist['common'],[9,9,9])
        self.assertEqual(dist['diff'],[8,8,8])
        self.assertIsNone(resample(np.stack([a]*2),[0,1])['common'])

    def test_faults(self):
        self.assertEqual(reason([10.,-10.],[8,8],[0,0]),'ok')
        self.assertEqual(reason([10.001,-8],[8,8],[0,0]),'offset')
        self.assertEqual(reason([6.,7.],[8,7],[0,0]),'tracks')
        self.assertEqual(reason([6.,7.],[8,8],[0,np.nan]),'history')

from s2r_jointpatrol import optic_math

class PairedGainTest(unittest.TestCase):
    def test_signed_gain_and_common_draws(self):
        self.assertTrue(hasattr(optic_math,'gain'))
        r=optic_math.gain(np.ones(5)*3,np.ones(5),[1,2,2,3,3])
        np.testing.assert_allclose(r['resampled'],[2,2,2])
        self.assertEqual(r['drop_one'],[2.,2.])
        self.assertEqual(r['positive'],1000)
        r=optic_math.gain(np.array([0.,0.,2.]),np.ones(3),[1,2,3])
        np.testing.assert_allclose(r['drop_one'],[-1.,np.sqrt(2)-1])
        self.assertLess(r['positive'],1000)

    def test_reject_unpaired(self):
        self.assertTrue(hasattr(optic_math,'gain'))
        with self.assertRaises(ValueError):optic_math.gain(np.ones(5),np.ones(6),[1,2,2,3,3])
        with self.assertRaises(ValueError):optic_math.gain(np.ones(2),np.ones(2),[1,1])

class RecordTest(unittest.TestCase):
    def test_missing_side(self):
        from s2r_jointpatrol.optic_data import record
        r,v=record('D2',3,[None,dict(begin=0,end=5,delay=3,points=100)])
        self.assertIsNone(v)
        self.assertEqual(r['status'],'unmatched')
        self.assertIsNone(r['rear_begin'])
        self.assertIsNone(r['raw_z'])

    def test_conflicting_motion_is_not_translation(self):
        a=rays()
        b=[v@Rotation.from_euler('z',deg,degrees=True).as_matrix()
            for v,deg in zip(a,(6.3,5.7))]
        # There was no translation, but this conflicting timing creates an apparent one.
        w,t,_,_=fit(a,b)
        self.assertGreater(np.linalg.norm(t),.003)
        self.assertLess(abs(w[2]-6.),.01)

    def test_retention(self):
        from s2r_jointpatrol.optic_run import checks
        rows=[dict(group=g,clock='raw',method=m,x=x,y=1.,z=x,p95_z=x)
              for g in ('D2','C') for m,x in (('mean',2.),('nuisance',1.))]
        self.assertTrue(checks(rows)[1])
        rows[3]['p95_z']=2.
        self.assertFalse(checks(rows)[1])
        rows[3].update(x=3.,y=2.,p95_z=1.)
        self.assertFalse(checks(rows)[1])
