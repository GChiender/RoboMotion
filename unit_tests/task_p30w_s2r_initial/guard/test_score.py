import unittest,numpy as np
from s2r_initial import guard_score as score

class Score(unittest.TestCase):
    def test_recent_history(self):
        s=np.zeros((220,13));s[149,7]=.011
        b=score.still(s)
        self.assertFalse(b[:24].any())
        self.assertTrue(b[148])
        self.assertFalse(b[149:174].any())
        self.assertTrue(b[174])
        s[-1,12]=-.051
        self.assertFalse(score.still(s)[-1])
    def test_dwell(self):
        a=np.ones(135,bool)
        self.assertFalse(score.permit(a,99))
        self.assertTrue(score.permit(a,100))
        a[5]=False
        self.assertFalse(score.permit(a,105))
        self.assertTrue(score.permit(a,106))
    def test_eligibility(self):
        self.assertTrue(score.excited('corner',.01,-.4))
        self.assertFalse(score.excited('uturn',.16,.349))
        self.assertTrue(score.excited('arc',.14,-.201))
        self.assertFalse(score.excited('arc',.14,.20))
        self.assertFalse(score.excited('straight',.135,.5))
    def test_prefix(self):
        q=np.zeros((30,13));cmd=np.ones((30,3));cmd[17:]=0.
        a=np.zeros((30,16,6));a[17:,-4:,4]=12
        b=a.copy();b[17,-4:,4]=8.
        def inputs(q,cmd,mit):return dict(plant=q,command=cmd,mit=mit)
        self.assertEqual(score.prefix(inputs(q,cmd,a),inputs(q,cmd,b)),17)
        self.assertIsNone(score.prefix(inputs(q,cmd,a),inputs(q,cmd,a)))
        b[17,2,1]=.3
        with self.assertRaises(ValueError):score.prefix(inputs(q,cmd,a),inputs(q,cmd,b))
        b[17,2,1]=0.
        p=q.copy();p[16,3]=.4
        with self.assertRaises(ValueError):score.prefix(inputs(q,cmd,a),inputs(p,cmd,b))
