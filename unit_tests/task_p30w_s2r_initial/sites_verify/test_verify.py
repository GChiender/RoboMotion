import math,unittest
import numpy as np
from verify_sites import geometry,minima,receipt,phase,route_check

class Layout(unittest.TestCase):
    def test_rotation_and_reflection(self):
        a=geometry([8,5],[[2,1,3,4,6],[6,0,8,1,2]])
        self.assertEqual(a,geometry([5,8],[[1,5,4,6,1],[0,0,1,2,3]]))
        self.assertEqual(a,geometry([8,5],[[5,1,6,4,1],[0,0,2,1,1]]))
        self.assertNotEqual(a,geometry([8,5],[[5,1,6,4,1],[0,0,2,1.1,1]]))
    def test_union_ignores_height(self):
        a=geometry([9,8],[[1,1,6,4,1]])
        z=geometry([9,8],[[1,1,4,4,2],[3,1,6,4,1]])
        self.assertEqual(a,z)
    def test_reject_approximate_bounds(self):
        for v in (2.03,0,10):
            with self.assertRaises(ValueError):geometry([9,8],[[1,1,v,4,1]])

class Distances(unittest.TestCase):
    def calc(self,p):
        return minima(np.array(p,float),dict(size=[10,10],boxes=[[4,4,6,6,2]]))
    def test_crossing_endpoints_do_not_suffice(self):
        z=self.calc([[2,5],[8,5]])
        self.assertAlmostEqual(z['center_m'],0.)
        self.assertGreater(z['sample_m'],.67)
    def test_corner_inside_segment(self):
        z=self.calc([[2,4],[4,2]])
        self.assertAlmostEqual(z['center_m'],math.sqrt(2))
        self.assertLessEqual(z['lower_m'],z['center_m'])
        self.assertAlmostEqual(z['x_m'],3.)
        self.assertAlmostEqual(z['y_m'],3.)
    def test_zero_and_wall(self):
        self.assertAlmostEqual(self.calc([[.4,5],[.4,5]])['center_m'],.4)
        self.assertAlmostEqual(self.calc([[2,3],[2,3],[3,3]])['center_m'],math.sqrt(2))

class Checkpoint(unittest.TestCase):
    def setUp(self):
        self.state=np.zeros((25,13));self.state[:,3]=1
    def test_stationary(self):
        self.assertTrue(receipt(self.state,[0,0],0)['valid'])
        self.assertFalse(receipt(self.state,[.081,0],0)['valid'])
        self.assertFalse(receipt(self.state,[0,0],.1)['valid'])
        self.assertTrue(receipt(self.state,[0,0],math.tau+.02)['valid'])
    def test_speed_peak(self):
        self.state[0,7]=.014
        self.assertFalse(receipt(self.state,[0,0],0)['valid'])
        self.state[0,7]=0.;self.state[13,12]=.06
        self.assertFalse(receipt(self.state,[0,0],0)['valid'])
    def test_no_receipt_no_arrival(self):
        self.assertEqual(phase(None,False),'缺回执')
        self.assertEqual(phase({'accepted':True},False),'真值未到')
        self.assertEqual(phase({'accepted':False},True),'未签收')
    def test_order(self):
        room=dict(points=[[1,1],[1,2],[2,2]],start=[2,1])
        tasks=[[j,k,0,j<3] for j,k in enumerate(room['points']+[room['start']])]
        self.assertEqual(route_check(tasks,room),[0,1,2,3])
        tasks[0][1]=[1,2]
        with self.assertRaises(ValueError):route_check(tasks,room)

class Archives(unittest.TestCase):
    def test_timing(self):
        from verify_sites import event_status
        row=dict(index=1,ms=200,id='X',accepted=True)
        log=dict(done=True,requested=1,ms=200,action_id='X',status='STEP_DONE')
        self.assertTrue(event_status(row,log))
        self.assertFalse(event_status(row,dict(log,action_id='Y')))
        self.assertFalse(event_status(row,dict(log,ms=220)))
    def test_failure_persists(self):
        from verify_sites import stats
        rows=[dict(checked=False,passed=False,id='P65',model='fit1',error='missing')]
        m=stats(rows)
        self.assertEqual(m['expected'],1)
        self.assertEqual(m['checked'],0)
        self.assertEqual(m['passed'],0)
        self.assertEqual(m['both'],0)
    def test_do_not_credit_duplicate_models(self):
        from verify_sites import paired
        row=dict(id='P65',model='fit1',passed=True)
        self.assertEqual(paired([row,row]),0)
        self.assertEqual(paired([row,dict(row,model='sr9')]),1)

class Exposure(unittest.TestCase):
    def test_prior_not_receipt(self):
        from verify_sites import exposure
        z=np.zeros((210,13));z[:,3]=1.;z[169,0]=1.
        self.assertFalse(exposure(z,200,800,[0,0],0)['valid'])
        self.assertTrue(exposure(z,800,800,[0,0],0)['valid'])
        with self.assertRaises(ValueError):exposure(z,840,800,[0,0],0)
        with self.assertRaises(ValueError):exposure(z,795,800,[0,0],0)
