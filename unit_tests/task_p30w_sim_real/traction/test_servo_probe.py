import unittest
import numpy as np
import servo_probe as s

class ServoTests(unittest.TestCase):
    def test_private_and_invalid(self):
        card,b=s.tc.plant()
        self.assertRaises(ValueError,s.recipe,'tuned')
        m=s.prepare(b.model,s.recipe('mu'))
        g=m.geom('FL_foot_0').id
        self.assertEqual(m.geom_friction[g,0],.5)
        self.assertEqual(b.model.geom_friction[g,0],.7)
        self.assertEqual(m.geom_friction[g,1],.7)
        self.assertEqual(m.dof_damping[-1],1)
        self.assertFalse(s.apply_stop(m,s.recipe('free_stop'),99,100))
        self.assertTrue(s.apply_stop(m,s.recipe('free_stop'),100,100))
        np.testing.assert_array_equal(m.dof_damping[6:], np.tile([1,1,1,0],4))
        self.assertEqual(b.model.dof_damping[-1],1)

    def test_command_transform(self):
        u=np.ones((16,6)); u[3::4]=[0,1,0,0,3,60]
        v=s.effective(u,s.recipe('half_stop'),100,100)
        u0=u.copy(); u0[3::4,4]*=.5
        np.testing.assert_array_equal(v,u0)
        np.testing.assert_array_equal(s.effective(u,s.recipe('half_stop'),99,100),u)
        self.assertEqual(u[-1,4],3)
        u[3,3]=1
        self.assertRaises(ValueError,s.effective,u,s.recipe('half'),100,100)

    def test_causal_command(self):
        t=np.array([-7,0,10],dtype=np.int64)*s.MS
        g=np.array([0,5,6,15,16],dtype=np.int64)*s.MS
        ids=s.active_indices(t,g,np.tile([4,0,0,6],4)*s.MS)
        np.testing.assert_array_equal(ids[:,3],[0,0,1,1,2])
        np.testing.assert_array_equal(ids[:,0],[0,1,1,2,2])
        self.assertRaises(ValueError,s.active_indices,t[1:],g,np.tile([4,0,0,6],4)*s.MS)

    def test_prefix(self):
        c=s.tc.load_case(s.tc.CASES[1])
        t,u=s.history(c,6)
        self.assertLessEqual(t[0],c['t0']-6*s.MS)
        self.assertTrue((t<=c['t0']).all())
        np.testing.assert_array_equal(u[-len(c['pre_u']):],c['pre_u'])
        changed=dict(c,pre_t=c['pre_t'].copy())
        changed['pre_t'][-1]=c['t0']+1
        self.assertRaises(ValueError,s.history,changed,6)

    def test_short_closed(self):
        c=s.tc.load_case(s.tc.CASES[1])
        card,b=s.tc.plant()
        end=c['t0']+60*s.MS
        raw,truth=s.tc.rolling(s.scrub(c),card,b,end)
        for tag in ('base','floor','lag','half_lag'):
            cmd,applied,sim,contacts=s.roll(c,card,b,tag,end)
            self.assertTrue(len(contacts)>0)
            np.testing.assert_array_equal(cmd[0],raw[0])
            if tag in ('base','floor'):
                np.testing.assert_array_equal(raw,cmd)
                for key in truth:
                    np.testing.assert_array_equal(truth[key],sim[key])
            if tag=='half_lag':
                self.assertEqual(applied[0,12,4],2.5)
