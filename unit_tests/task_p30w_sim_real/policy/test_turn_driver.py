import unittest
import numpy as np
from unittest.mock import Mock
from turn_driver import Actor, Driver, schedule, transition, sensor_rows


class DriverTest(unittest.TestCase):
    def test_zero_and_stand(self):
        for stand,n in [(True,12),(False,16)]:
            a=Actor(stand=stand,history_init='zero')
            self.assertEqual(len(a.names),n)
            a._session=Mock()
            a._session.run.return_value=[np.ones((1,n),dtype=np.float32)]
            command=a.step([0,0,1],[0,0,-1],a.q0,np.zeros(n),[0,0,0])
            hist=a._session.run.call_args.args[1]['vae_obs'].reshape(5,-1)
            self.assertEqual(hist.shape,(5,45 if stand else 53))
            np.testing.assert_array_equal(hist[:4],0.)
            self.assertEqual(hist[-1,2],.25)
            self.assertEqual(command.shape,(n,6))
            np.testing.assert_allclose(command[:12,0],a.q0[:12]+.25)
            a.step([0,0,1],[0,0,-1],a.q0,np.zeros(n),[0,0,0],previous=np.full(n,2.))
            obs=a._session.run.call_args.args[1]['actor_obs'][0]
            np.testing.assert_array_equal(obs[-3-n:-3],.5)

    def test_stand_and_switch_reset(self):
        d=Driver()
        args=[np.zeros(3),[0,0,-1],d.walk.q0,np.zeros(16)]
        stand=d.step(False,*args,0.)
        np.testing.assert_array_equal(stand[:12,5],150)
        np.testing.assert_array_equal(stand[12:,:],np.tile([0,0,0,0,5,60],(4,1)))
        for _ in range(5):
            walk=d.step(True,*args,-.234)
        np.testing.assert_array_equal(walk[:12,5],110)
        np.testing.assert_array_equal(walk[12:,4],3)
        np.testing.assert_array_equal(stand,d.step(False,*args,0.))
        with self.assertRaises(ValueError):
            d.step(False,*args,0.,previous=np.zeros((15,6)))

    def test_smooth_and_scale(self):
        z=transition(.18,np.arange(1,26)*.01)
        np.testing.assert_allclose(z[[0,1,2]], [.0015,.006,.0135])
        np.testing.assert_allclose(z[14:16],[.22336,.22985],atol=2e-6)
        np.testing.assert_allclose(z[17:],.234)
        np.testing.assert_allclose(transition(-.18,.02),-.006)
        self.assertLess(z[14]**2,.05)
        self.assertGreater(z[15]**2,.05)
        with self.assertRaises(ValueError):
            transition(.18,-1.)

    def test_predict_without_observing_mode(self):
        t=1_800_000_000_000_000_011 + np.arange(1600)*2_000_000
        se=t[4::15].copy()
        se[0]=t[0]-1
        x=np.zeros((len(se),3))
        x[10:60,2]=.18
        ix,walking,yaw=schedule(t,0,se,x)
        start=np.flatnonzero(walking)[0]
        end=np.flatnonzero(walking)[-1]+1
        self.assertEqual(ix[start],155+75)
        self.assertEqual(ix[end],905+10)
        self.assertAlmostEqual(yaw[start],.22985,places=5)
        self.assertAlmostEqual(yaw[end],.2205)
        self.assertEqual((np.diff(ix)==5).sum(),1)
        x[10:60,2]=-.06544984695
        self.assertFalse(schedule(t,0,se,x)[1].any())
        x[10,0]=.01
        with self.assertRaises(ValueError):
            schedule(t,0,se,x)
        x[10,0]=0.
        for c in [se[::-1],np.delete(se,[21,22]),se+1000_000_000]:
            with self.assertRaises(ValueError):
                schedule(t,0,c,x[:len(c)])

    def test_no_lookahead(self):
        t=np.array([100,105,110,112],dtype=np.int64)
        np.testing.assert_array_equal(sensor_rows(t,np.array([105,109,113]),5),[0,1,3])
        for q in [[100],[119]]:
            with self.assertRaises(ValueError):
                sensor_rows(t,np.array(q),4)
