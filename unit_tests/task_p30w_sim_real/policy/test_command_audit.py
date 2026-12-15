import unittest
import numpy as np
from command_audit import align, analyze, crosscheck, MS


class Alignment(unittest.TestCase):
    def setUp(self):
        x=np.arange(16*7,dtype=float).reshape(16,7)
        self.w=dict(raw_target_send_ns=np.array([102,104]),raw_target=np.array([x,x+1]))
        self.rows=[('cmd',(101,77,200,[0,0,.18])),
                   ('imu',(102,77,201,[])),
                   ('target',(102,77,201,x)),
                   ('target',(104,77,203,x+1)),
                   ('cmd',(105,77,204,[0,0,0]))]

    def test_separate_orders(self):
        r=align(self.rows,self.w)
        self.assertTrue({'send_ns','mono_ns','velocity','order','primary_target_order'}<=set(r))
        np.testing.assert_array_equal(r['order'],[0,4])
        np.testing.assert_array_equal(r['primary_target_order'],[2,3])
        np.testing.assert_array_equal(r['send_ns'],[101,105])
        np.testing.assert_array_equal(r['mono_ns'],[200,204])
        np.testing.assert_array_equal(r['velocity'],[[0,0,.18],[0,0,0]])

    def test_incomplete_target(self):
        with self.assertRaises(ValueError):
            align(self.rows[:3]+self.rows[-1:],self.w)

    def test_payload_mismatch(self):
        self.w['raw_target'][1,15,6]+=1
        with self.assertRaises(ValueError):
            align(self.rows,self.w)

    def test_duplicate_send_stamp(self):
        with self.assertRaises(ValueError):
            align(self.rows[:1]+self.rows,self.w)

    def test_clock_reversal(self):
        with self.assertRaises(ValueError):
            align(self.rows[::-1],self.w)

    def test_velocity_invalid(self):
        self.rows[0][1][3][1]=float('nan')
        with self.assertRaises(ValueError):
            align(self.rows,self.w)



class Edges(unittest.TestCase):
    def setUp(self):
        v=np.array([[0,0,0],[0,0,.18],[0,0,.18],[0,0,0],[0,0,0]])
        self.x=dict(send_ns=np.arange(10,151,30,dtype='int64')*MS+101,
                    mono_ns=np.arange(1010,1151,30,dtype='int64')*MS+201,
                    velocity=v)
        s=np.arange(12,131,2,dtype='int64')
        n=len(s)
        active=(s>=60)&(s<114)
        y=np.zeros((n,16,7))
        y[:,:,6]=np.arange(n)[:,None]%200
        y[:,3::4,1]=active[:,None]*.1
        y[:,3::4,4]=np.where(active[:,None],3,5)
        y[:,np.arange(16)%4!=3,5]=np.where(active[:,None],110,150)
        self.w=dict(raw_target=y,raw_target_send_ns=s*MS+101,raw_target_mono_ns=(s+1000)*MS+201)
        self.log=[]
        for i,(t,p,yaw) in enumerate([(1005,'pre',0),(1020,'move',.18),(1070,'move',.18),(1090,'post',0)],1):
            for event,d in [('send_attempt',-1),('sent',0)]:
                self.log.append(dict(event=event,seq=i,host_mono_ns=(t+d)*MS+201,
                                     phase=p,x=0,y=0,yaw=yaw))

    def audit(self):
        return analyze(self.x,self.w,self.log,.18)

    def test_brackets_and_domains(self):
        r=self.audit()
        self.assertIn('start',r)
        self.assertEqual(r['start']['se2_minus_sdk_rx_ms'],20.)
        self.assertEqual(r['stop']['se2_minus_sdk_rx_ms'],10.)
        self.assertEqual(r['start']['mit_minus_se2_ms'],20.)
        self.assertEqual(r['stop']['mit_minus_se2_ms'],14.)
        self.assertEqual(r['start']['mit_prev_board_ns'],58*MS+101)
        self.assertEqual(r['stop']['se2_board_ns'],100*MS+101)

    def test_no_release(self):
        self.x['velocity'][3:,2]=.18
        with self.assertRaises(ValueError):
            self.audit()

    def test_step_intermediate(self):
        self.x['velocity'][2,2]=.11
        with self.assertRaises(ValueError):
            self.audit()

    def test_se2_gap(self):
        self.x['send_ns'][2:]+=71*MS
        with self.assertRaises(ValueError):
            self.audit()

    def test_host_gap(self):
        self.x['mono_ns'][2:]+=71*MS
        with self.assertRaises(ValueError):
            self.audit()

    def test_inconsistent_sdk(self):
        self.log[2]['yaw']=-.18
        with self.assertRaises(ValueError):
            self.audit()

    def test_broken_heart(self):
        self.w['raw_target'][1,:,6]=0
        with self.assertRaises(ValueError):
            self.audit()

    def test_missed_gain_switch(self):
        self.w['raw_target'][25,3,4]=5
        with self.assertRaises(ValueError):
            self.audit()

    def test_mit_gap(self):
        self.w['raw_target_send_ns'][2:]+=4*MS
        with self.assertRaises(ValueError):
            self.audit()

    def test_unrelated_extra_movement(self):
        self.w['raw_target'][8:12,:,:6]=self.w['raw_target'][28:32,:,:6]
        with self.assertRaises(ValueError):
            self.audit()



class Export(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(topic='latentos/mc/se2_velocity_command',send_time_ns=101,
                        host_mono_ns=910,x=0.,y=0.,yaw=.18)]
        self.idx={'start_ns':910,'end_ns':911,
                  'arbitrated':dict(valid=1,invalid=0,gap_count=0)}
        self.x=dict(send_ns=np.array([100,101,102]),mono_ns=np.array([909,910,911]),
                    velocity=np.array([[0,0,0],[0,0,.18],[0,0,0]]))

    def test_half_open(self):
        self.assertEqual(crosscheck(self.x,self.idx,self.rows),1)

    def test_timestamp_disagrees(self):
        self.rows[0]['send_time_ns']+=1
        with self.assertRaises(ValueError):
            crosscheck(self.x,self.idx,self.rows)

    def test_changed_value(self):
        self.rows[0]['yaw']=-.18
        with self.assertRaises(ValueError):
            crosscheck(self.x,self.idx,self.rows)
