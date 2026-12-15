import json,unittest,math
from pathlib import Path
from s2r_settle.receipt_gate import ReceiptGate
from s2r_settle.gate_proof import example

SOURCE=(Path.home() / 'Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/全图制动01/地图.json')
class Receipt(unittest.TestCase):
    def setUp(self):
        self.g=ReceiptGate('P01',json.loads(SOURCE.read_text())['P01'],'gpt','probe')
        self.addCleanup(self.g.close)
        self.assertEqual(self.tick(0)['status'],'QUEUED')
        self.assertEqual(self.tick(200)['status'],'ACCEPTED')
    def tick(self,t,ack=None,pose=None,blocked=False,**kw):
        return self.g.tick(t,None if blocked else example('P01',t),ack=ack,pose=pose,**kw)
    def proof(self,t):
        fields=self.g.binding(t)
        x,y,yaw=self.g.goal
        return (dict(fields,source='action_monitor',success=True),
                dict(fields,source='local_pose',x=x,y=y,yaw=yaw,vx=0.,vy=0.,wz=0.))
    def pause(self):
        a,p=self.proof(400)
        z=self.tick(400,a,p,True)
        self.assertEqual(z['status'],'HOLD')
        for i in range(600,2600,200):
            self.assertEqual(self.tick(i)['status'],'HOLD')
        return a,p
    def test_no_pending(self):
        z=self.tick(400,*self.proof(400),blocked=True)
        self.assertFalse(z['pending'])
    def test_no_auto_completion(self):
        self.pause()
        self.assertEqual(self.tick(2600)['status'],'HOLD')
    def test_old_success(self):
        a,_=self.pause()
        self.assertEqual(self.tick(2600,a,self.proof(2600)[1])['status'],'HOLD')
    def test_missing_pose(self):
        self.pause()
        self.assertEqual(self.tick(2600,self.proof(2600)[0])['status'],'HOLD')
    def test_spatial_offset(self):
        a,p=self.proof(400)
        self.assertEqual(self.tick(400,a,dict(p,x=p['x']+.081))['status'],'HOLD')
    def test_wrong_map(self):
        a,p=self.proof(400)
        self.assertEqual(self.tick(400,a,dict(p,site='P02'))['status'],'HOLD')
    def test_good(self):
        self.assertEqual(self.tick(400,*self.proof(400))['status'],'STEP_DONE')
    def test_reconfirm(self):
        self.pause()
        self.assertEqual(self.tick(2600,*self.proof(2600))['status'],'STEP_DONE')
    def test_sensor(self):
        a,p=self.proof(400)
        self.assertEqual(self.tick(400,a,dict(p,source='gpt'))['status'],'HOLD')
    def test_wrong_mission(self):
        a,p=self.proof(400)
        self.assertEqual(self.tick(400,a,dict(p,mission='wrong'))['status'],'HOLD')
    def test_different_action(self):
        a,p=self.proof(400)
        self.assertEqual(self.tick(400,dict(a,action='wrong'),p)['status'],'HOLD')
    def test_wrong_index(self):
        a,p=self.proof(400)
        self.assertEqual(self.tick(400,a,dict(p,index=1))['status'],'HOLD')
    def test_clock_type(self):
        a,p=self.proof(400)
        self.assertEqual(self.tick(400,a,dict(p,ms=400.))['status'],'HOLD')
    def test_invalid_number(self):
        a,p=self.proof(400)
        self.assertEqual(self.tick(400,a,dict(p,y=float('nan')))['status'],'HOLD')
    def test_large_number(self):
        a,p=self.proof(400)
        self.assertEqual(self.tick(400,a,dict(p,y=10**480))['status'],'HOLD')
    def test_speed(self):
        a,p=self.proof(400)
        self.assertEqual(self.tick(400,a,dict(p,vx=.008,vy=.008))['status'],'HOLD')
    def test_boundaries(self):
        a,p=self.proof(400)
        self.assertEqual(self.tick(400,a,dict(p,vx=.01,wz=.05,yaw=math.radians(5)))['status'],'STEP_DONE')
    def test_yaw_wrap(self):
        a,p=self.proof(400)
        self.assertEqual(self.tick(400,a,dict(p,yaw=math.degrees(0.)+math.tau-.01))['status'],'STEP_DONE')
    def test_ang_speed(self):
        a,p=self.proof(400)
        self.assertEqual(self.tick(400,a,dict(p,wz=-.0501))['status'],'HOLD')
    def test_operator(self):
        self.assertEqual(self.tick(400,*self.proof(400),operator='pause')['status'],'PAUSED')
        self.assertEqual(self.tick(600,*self.proof(600),operator='resume')['status'],'HOLD')
        self.assertFalse(self.g.state.get('pending_fb'))
    def test_interrupted(self):
        self.assertEqual(self.tick(600,*self.proof(600))['status'],'REVIEW')
        self.assertEqual(self.tick(800,*self.proof(800))['status'],'REVIEW')
    def test_person(self):
        self.assertEqual(self.tick(400,*self.proof(400),person=True)['status'],'HOLD')
        self.assertFalse(self.g.state.get('pending_fb'))
    def test_lost_network(self):
        self.assertEqual(self.tick(400,*self.proof(400),connected=False)['status'],'REVIEW')
    def test_declined_report(self):
        a,p=self.proof(400)
        self.assertEqual(self.tick(400,dict(a,success=False),p)['status'],'HOLD')
    def test_no_standstill(self):
        self.assertEqual(self.tick(400,*self.proof(400),stopped=False)['status'],'HOLD')
    def test_stale_after_clearing(self):
        self.pause()
        a,p=self.proof(2600)
        self.assertEqual(self.tick(2600,a,dict(p,ms=2599))['status'],'HOLD')
        for t in range(2800,4800,200):
            self.assertEqual(self.tick(t,*self.proof(t))['status'],'HOLD')
        self.assertEqual(self.tick(4800,*self.proof(4800))['status'],'STEP_DONE')
