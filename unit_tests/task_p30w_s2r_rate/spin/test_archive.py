"""Independent cross-checks for the D frame table. Uses archived data, never the robot."""
import csv,json,unittest
import numpy as np
from s2r_rate.spin_run import HERE,INPUTS

def angles(quats):
    """Rotate the Cartesian axes then independently recover the principal tilt angles."""
    q=quats/np.linalg.norm(quats,axis=1)[:,None]
    v,w=q[:,:3],q[:,3,None]
    def world(axis):
        first=np.cross(v,axis)
        return axis+2*(w*first+np.cross(v,first))
    x,y,z=map(world,np.eye(3))
    return np.arctan2(y[:,2],z[:,2]),np.arcsin(-x[:,2]),np.arctan2(x[:,1],x[:,0])

class DArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (HERE/'正式/逐帧.csv').open(encoding='utf-8-sig') as f:
            cls.rows=list(csv.DictReader(f))
        cls.lines=[r for r in cls.rows if r['window']!='rest']
        master,part,full,frames,*_=INPUTS
        with np.load(master,allow_pickle=False) as z:
            cls.t=z['raw_imu_send_ns']
            cls.host=z['raw_imu_mono_ns']
            cls.quats=z["raw_imu"][:,6:]
            cls.imu=z["raw_imu"]
        with np.load(part,allow_pickle=False) as z:
            cls.turn=z['turn_command_board_ns']
        cls.log=[json.loads(s) for s in full.read_text().splitlines()]
        cls.frames=[json.loads(s) for s in frames.read_text().splitlines()]

    def test_pairing(self):
        self.assertEqual(len(self.rows),10602)
        for i,r in enumerate(self.rows):
            k=2*(i//2)+1-i%2
            self.assertEqual((int(r['seq']),r['camera'],int(r['stamp_ns'])),
                 (self.frames[k]['seq'],self.frames[k]['camera'],self.frames[k]['board_ns']))
            self.assertEqual(int(r['age_ns']),self.log[i//2]['age_ns']+
                          self.frames[2*(i//2)+1]['board_ns']-self.frames[k]['board_ns'])
    def test_window(self):
        ids=np.array([int(r['stamp_ns']) for r in self.rows])
        idx=[]
        for j,(s,e) in enumerate(self.turn):
            win=np.where((ids>=s)&(ids<e))[0]
            idx.extend(win)
            self.assertTrue(all(self.rows[k]['window']=='D'+str(7+j) for k in win))
        self.assertEqual(len(idx),805)
        self.assertEqual(len(self.lines),805)
    def test_turn_signal(self):
        self.assertEqual(sum(any(float(r[k])!=0 for k in ('cmd_x','cmd_y','pad_x','pad_y')) for r in self.lines),0)
        self.assertEqual(len([r for r in self.lines if float(r['pad_w'])==0]),4)
        self.assertTrue(all(r['miss']=='1' and r['proposal_miss']=='0' for r in self.lines))
        self.assertTrue(all(r['mit_gap']==r['wheel_gap']==r['imu_gap']=='0' for r in self.lines))
    def test_absolute_motion(self):
        y=np.unwrap(angles(self.quats)[2])
        dt=self.t-self.t[0]
        for r in self.lines:
            q=np.array([int(r[k]) for k in ['stamp_ns','finish_board_est_ns']])-self.t[0]
            expected=np.diff(np.interp(q,dt,y))[0]
            self.assertAlmostEqual(np.degrees(expected),float(r['finish_deg']),places=7)
    def test_no_future_and_signal_gap(self):
        self.assertEqual(sum(not r['finish_deg'] for r in self.rows),18)
        self.assertEqual(sum(not r['estimate20_deg'] for r in self.lines),24)
        for r in self.lines:
            if int(r['telemetry_faults']):
                self.assertEqual(r['estimate20_deg'],'')
                continue
            end=self.log[int(r['seq'])]['ready_ns']
            expected=self.host.searchsorted(end,side='right')-1
            self.assertEqual(int(r['last_imu_age_ns'])+int(r['stamp_ns']),self.t[expected])
            self.assertLessEqual(self.host[expected],end)
            self.assertLess(end,self.host[expected+1])
    def test_gyro_predict(self):
        roll,pitch,_=angles(self.quats)
        omega=(self.imu[:,4]*np.sin(roll)+self.imu[:,5]*np.cos(roll))/np.cos(pitch)
        for r in self.lines:
            if not r['estimate20_deg']:continue
            j=self.host.searchsorted(self.log[int(r['seq'])]['ready_ns'],side='right')-1
            self.assertAlmostEqual(float(r['estimate20_deg'])-float(r['estimate0_deg']),
                                   np.degrees(omega[j]*.02),places=7)
