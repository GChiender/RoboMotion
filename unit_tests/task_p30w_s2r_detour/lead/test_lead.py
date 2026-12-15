import unittest
import numpy as np
from s2r_detour import lead_chain as l


class Chain(unittest.TestCase):
    def test_stale_clear_at_same_time(self):
        # A hit at 0 and a clear at 40 both arrive at 60. The older hit vetoes.
        s=np.array([[0,-999,0,0,0,0],[20,-999,1,0,0,0],[40,-999,1,0,0,0],[60,40,1,1,1,0]])
        self.assertEqual(l.ranging(s), (0,60,2))
        s[-1,-1]=1
        with self.assertRaises(ValueError):l.ranging(s)

    def test_phase(self):
        for at,stage in [(None,'clear'),(1,'before_sample'),(2,'in_transit'),
                         (3,'same_tick'),(4,'ramping'),(5,'zero'),(6,'stable_window'),(506,'confirmed')]:
            self.assertEqual(l.phase(at,2,3,3,5,506),stage)

    def test_low_run(self):
        low=np.ones(50,dtype=bool)
        low[24]=False
        self.assertEqual(l.confirm(low,0),1000)
        with self.assertRaises(ValueError):l.confirm(low[:-1],0)

    def test_pixel_gate(self):
        x=np.full((3,54,96,3),110,dtype=np.uint8)
        x[0,:8,40]=[166,93,93]
        x[1,:9,40]=[166,93,93]
        x[2,:9,40]=[165,93,93]
        raw,signal,n=l.images(x)
        np.testing.assert_array_equal(n,[8,9,0])
        np.testing.assert_array_equal(raw,[0,1,0])
        np.testing.assert_array_equal(signal,[2,1,2])

    def test_gap(self):
        np.testing.assert_allclose(l.gap(np.array([.637,.497,0.]),np.zeros(3)),[0,-140,-448],atol=1e-10)

    def test_freeze_at_unfavourable_time(self):
        self.assertEqual(l.static_bound(lambda t: 100-t,101,120),
            dict(freeze_onset_mm=-1,freeze_deny_mm=-20,last_positive_tick_ms=80,prior_offset_ms=21))
        self.assertEqual(l.static_bound(lambda t: 0,180,200)['last_positive_tick_ms'],None)

    def test_raw_hit_not_sampled(self):
        s=np.array([[0,-999,1,0,0,0],[20,-999,0,0,0,0],[40,-999,0,0,0,0],[60,40,1,0,1,0]])
        self.assertEqual(l.ranging(s),(40,60,2))

    def test_dual_pass(self):
        c=dict(kind='sudden',target=True,lift=-1,shade=-1,at=100,start=40,side=1,anchor=[0,0,0],distance=.70)
        q=np.zeros((28001,7))
        q[:,3]=1
        zone,extended,clearance,fixed,world=l.geometry(q,c)
        self.assertEqual(l.first(zone),280)
        self.assertFalse(zone[280+2880])
        self.assertEqual(np.isfinite(clearance).sum(),5760)
        self.assertAlmostEqual(fixed(140),63)
        self.assertAlmostEqual(clearance.min(),63)
        c['lift']=0
        with self.assertRaises(ValueError):l.geometry(q,c)

    def test_synthetic_early_tip(self):
        # One red front exposure at 100 ms. Tip at 161 and pair at 191 are
        # effective on two different controller ticks.
        rgb=np.full((282,54,96,3),100,dtype=np.uint8)
        rgb[:,:27]=170
        rgb[2,:10,48]=[180,80,80]
        clock=np.zeros((282,4),dtype=int)
        clock[:,0]=np.repeat(np.arange(141)*100,2)
        clock[:,1]=np.arange(282)%2
        clock[2,2:]=1
        cap=np.zeros((147,7),dtype=int)
        cap[:,0]=np.arange(147)
        cap[:,1]=cap[:,0]*100-600
        cap[:,2]=(cap[:,1]-4)*l.NS
        cap[:,3]=(cap[:,1]+91)*l.NS
        cap[:,6]=1
        cap[7,4]=1
        ob=np.zeros((l.N,20))
        ob[9,11:13]=1
        serial=np.searchsorted(cap[:,3],l.CLOCK*l.NS,'right')-1
        ob[:,15]=serial
        ob[:,13:15]=cap[serial,4:6]
        tips=[[7,161*l.NS]]
        v=l.visual(rgb,clock,cap,tips,ob,50)
        self.assertEqual((v['cue_tick_ms'],v['pair_tick_ms']),(180,200))
        ob[8,15]=7
        with self.assertRaises(ValueError):l.visual(rgb,clock,cap,tips,ob,50)
