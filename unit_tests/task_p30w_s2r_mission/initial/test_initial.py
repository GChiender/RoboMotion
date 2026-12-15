import unittest
import numpy as np
from s2r_mission.initial import estimate


class Confidence(unittest.TestCase):
    def test_zero(self):
        v = np.zeros((5,4))
        mean, sd, weights = estimate(v, v)
        self.assertEqual(mean,0.)
        self.assertAlmostEqual(sd, .04/np.sqrt(5))
        self.assertAlmostEqual(weights.sum(),4.)
        np.testing.assert_allclose(weights[:-1],weights[1:]*2)

    def test_symmetry(self):
        rng = np.random.default_rng(55)
        v = rng.normal(size=(5,4))*.1
        h = rng.normal(size=(5,4))*.005
        self.assertAlmostEqual(estimate(v,h)[0],-estimate(-v,h+10)[0])
        self.assertAlmostEqual(estimate(v,h)[0],estimate(v[:,::-1],h[:,::-1])[0])

    def test_outlier(self):
        v = np.zeros((5,4))
        v[0,0]=.01
        weak = estimate(v,v*0)[0]
        v[0,0] = 10.
        self.assertLess(abs(estimate(v,v*0)[0]),weak)
        self.assertLess(estimate(v,v*.01)[0],1e-8)
        self.assertGreater(estimate(np.ones_like(v), v*0)[1],.039)

    def test_invalid(self):
        for x in (np.ones(4),np.full((5,4),np.nan),np.ones((5,3))):
            with self.assertRaises(ValueError):
                estimate(x,x)


class Forecast(unittest.TestCase):
    def test_moments(self):
        from s2r_mission.initial import MIX, points
        x = np.ones((5,4))*.03
        v = points(x,x)[0][1:]
        mean,sd,_=estimate(x,x)
        np.testing.assert_allclose(MIX@v, [[mean,0],[mean,0]],atol=1e-14)
        np.testing.assert_allclose(MIX@((v-[mean,0])**2), [[sd**2,0],[sd**2,.04**2]])

    def test_quaternion(self):
        from s2r_mission.initial import forecast
        v = np.zeros((1,8,11,42))
        v[:,:,:,3]=1.
        v[:,4:,:,3]=-1.
        v[:,4:,:,12]=1.
        q = forecast(v)
        np.testing.assert_allclose(q[:,8:,:,3],1.)
        np.testing.assert_allclose(q[:,8,:,12],1/3)
        np.testing.assert_allclose(q[:,9,:,12],2/3)
        np.testing.assert_array_equal(v,q[:,:8])

    def test_no_current_frame(self):
        from s2r_mission.initial import query
        clock = np.arange(110,dtype=np.int64)*1_000_000
        np.testing.assert_array_equal(query(clock,100_000_000,2_000_000), [99,79,59,39,19])
        with self.assertRaises(ValueError):
            query(clock[:92],100_000_000,2_000_000)

    def test_guard(self):
        from s2r_mission.initial import decision
        x=np.ones((3,10,3,5))
        x[:,3,:,0]*=.96
        self.assertTrue(decision(x)['history']['passes'])
        self.assertFalse(decision(x)['planar_mean']['passes'])
        x[2,3,2,4]=1.051
        self.assertFalse(decision(x)['history']['passes'])
