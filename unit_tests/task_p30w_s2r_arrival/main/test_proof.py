from pathlib import Path
import unittest
import numpy as np
from s2r_arrival import evaluate as e, forecast as f, fresh, batch, after

def fake():
    return dict(plant=np.zeros((4,45)),command=np.zeros((4,3)),observations=np.ones((4,20)),warm=np.zeros((160,13)),
            requested=np.zeros((4,3)),mit=np.zeros((4,16,6)),torques=np.zeros((4,3)))

class Proof(unittest.TestCase):
    def test_equal(self):
        self.assertEqual(e.prefix(fake(),fake()),(4,'none'))
    def test_different_initial(self):
        z=fake();z['warm'][30,1]=1.e-10
        with self.assertRaises(ValueError):e.prefix(fake(),z)
    def test_wrong_observation(self):
        z=fake();z['observations'][1,0]=0
        with self.assertRaises(ValueError):e.prefix(fake(),z)
    def test_different_axis(self):
        z=fake();z['mit'][1,8,2]=.1
        with self.assertRaises(ValueError):e.prefix(fake(),z)
    def test_valid_stop(self):
        z=fake();z['mit'][1,12,2]=.1
        self.assertEqual(e.prefix(fake(),z),(1,'hold'))
    def test_valid_approach(self):
        z=fake();z['requested'][1,2]=.10
        self.assertEqual(e.prefix(fake(),z),(1,'predict'))
    def test_no_lateral(self):
        z=fake();z['requested'][1,1]=.10
        with self.assertRaises(ValueError):e.prefix(fake(),z)
    def test_no_pre_motion(self):
        z=fake();z['mit'][1,12,2]=.1;z['command'][1,0]=.2
        with self.assertRaises(ValueError):e.prefix(fake(),z)
    def test_limits(self):
        z=fake();z['requested'][0,2]=.142
        with self.assertRaises(ValueError):e.prefix(fake(),z)
    def test_clock(self):
        x=np.arange(100).reshape(10,10)
        y=e.delay(x)
        np.testing.assert_array_equal(y[:,2],x[[0,0,0,0,0,0,1,2,3,4],2])
        np.testing.assert_array_equal(y[:,4:],x[:,4:])
    def test_model(self):
        rng=np.random.default_rng(438)
        x=rng.normal(size=(100,10));y=rng.normal(size=(100,5))
        model=f.fit(x,y)
        for a in x[:12]:
            ok,pred=f.predict(model,a);fine,res=e.independent(a,model)
            self.assertEqual(ok,fine)
            np.testing.assert_allclose(res,pred,atol=1e-10)
    def test_action_cancel(self):
        model=f.fit(np.ones((60,10)),np.ones((60,5)))
        actor=f.factory(model)(model,.5)
        actor.action=4
        self.assertEqual(actor.tick(0,0,0,[.09,0],0,[.12,0,0],False),[0,0,0])
        self.assertEqual(actor.action,0)
    def test_wrap(self):
        a=f.c.components(0,0,np.pi-.01,[.12,.03],-np.pi+.01)
        self.assertAlmostEqual(a[2],np.rad2deg(.02))
    def test_unknown(self):
        with self.assertRaises(ValueError):after.dependencies('fast')
        with self.assertRaises(KeyError):batch.channel('P04')
