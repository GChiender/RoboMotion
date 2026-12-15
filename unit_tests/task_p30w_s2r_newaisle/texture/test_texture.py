import unittest
from pathlib import Path
import numpy as np
from s2r_newaisle.texture import judge,columns,change,first,hints,Vote
from s2r_scenecam.edge_eval import diagnose

# Statistics only. No pictures are synthesized.
def clear():
    return np.tile([54,0,0,0,0],(96,1))

class TestTexture(unittest.TestCase):
    def test_T1_red(self):
        x=clear();x[0,1]=8
        self.assertEqual(judge(x),Vote(0,0,0,8))
        x[0,1]=9;x[-12:,2:]=1
        self.assertEqual(judge(x),Vote(1,1,1,9))
    def test_T1_dark(self):
        x=clear();x[:64,0]=0
        self.assertEqual(judge(x).vote,0)
        x[64,0]=53
        self.assertEqual(judge(x).vote,2)
    def test_T1_six(self):
        x=clear();x[:9,3]=1
        self.assertEqual(judge(x).vote,0)
        x[9,3]=1
        self.assertEqual(judge(x),Vote(0,2,0,0))
        x[:10,4]=1
        self.assertEqual(judge(x).full,2)
    def test_T1_camera(self):
        for v in [np.empty((54,96)),np.empty((54,96,3)),np.empty((0,3),np.uint8)]:
            with self.assertRaises(ValueError):columns(v)
    def test_T1_K610(self):
        d=Path(__file__).resolve().parents[2]/'task_p30w_s2r_waitstation/main/试验/ok/K610'
        with np.load(next(d.rglob('K610-rgb.npz'))) as s:
            f=s['rgb']; c=s['clock']
        for i in (180,186,2586,2596,2598):
            check=diagnose(f[i])
            v=judge(columns(f[i]))
            self.assertEqual((v.raw,v.vote,v.full),(check['raw'],check['vote'],check['offline']))
            self.assertEqual(v.vote,c[i,3])
    def test_T2_no_alias(self):
        x=clear();x[0,1]=14
        y=clear();z=change(x,y,'left',1)
        self.assertFalse(np.shares_memory(x,z))
        self.assertTrue(np.array_equal(y,z))
        self.assertEqual(x[0,1],14)
        self.assertTrue(np.array_equal(change(x,y,'right',95),x))
        self.assertTrue(np.array_equal(change(x,y,'right',96),y))
    def test_T2_wrong_strip(self):
        for s,k in [('r',1),('left',97),('left',-1),('right',1.5)]:
            with self.assertRaises(ValueError):change(clear(),clear(),s,k)
    def test_T3_control(self):
        self.assertEqual(first([100,200,300],[2,1,1],{100:220,300:400}),(220,400))
        self.assertEqual(first([100,200],[1,2],{200:320}),(320,None))
    def test_T3_invalid(self):
        for args in [([100,200],[1],{}),([100],[1],{100:80}),([0,0],[1,2],{}),([100],[3],{})]:
            with self.assertRaises(ValueError):first(*args)
    def test_T4_time(self):
        self.assertEqual(list(hints([True,True,False,True,True],[True,False,True,False,False])),[False,False,True,False,False,False])
        self.assertEqual(list(hints([False,True,True],[True,True,True])),[False,False,False,True])

class TestReceipts(unittest.TestCase):
    def test_T5_no_entry_not_invented(self):
        from s2r_newaisle.texture_run import group,roster
        rows,*rest=group(roster()[13])
        self.assertTrue(all(r['site']=='K614' and r['entry_ms'] is None and r['lead_ms'] is None for r in rows))
        self.assertTrue(all(r.get('body_checked')==1 for r in rows))
    def test_T5_read_clock(self):
        from s2r_newaisle.texture_run import group,roster
        rows,lost,*_=group(roster()[-1])
        k,=[x for x in rows if x['side']=='right' and x['width']==10]
        self.assertEqual([k[n] for n in ('first_ms','retained_ms','lead_ms')],[11500,11900,-41.5])
        self.assertEqual([r['ms'] for r in lost if r['side']=='right' and r['width']==10],[11400,11500,11600,11700])
        self.assertEqual(k.get('new_on_time'),0)
