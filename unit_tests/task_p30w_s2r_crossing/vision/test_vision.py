import unittest
import numpy as np
from s2r_crossing.vision import Observer

class PixelTest(unittest.TestCase):
    def setUp(self):
        self.ref=np.full((96,160,3),80,np.uint8)
        self.det=Observer(self.ref)
    def frame(self,px):
        im=self.ref.copy()
        im[45:51,77+px:83+px,:]=175
        return im
    def test_in_corridor(self):
        self.assertEqual(self.det.sample(0,self.frame(1))['warning'],1)

    def test_both_sides(self):
        for d in [-1,1]:
            got=[self.det.sample(i*50,self.frame(d*(49-i)))['warning'] for i in range(4)]
            self.assertEqual(got,[0,0,0,1])
            self.det=Observer(self.ref)

    def test_static_and_departing(self):
        for i,p in enumerate([40,40,40,40,41,42,43,44]):
            self.assertFalse(self.det.sample(50*i,self.frame(p))['warning'])

    def test_gap_clears_history(self):
        got=[self.det.sample(t,self.frame(45-i))['warning'] for i,t in enumerate([0,50,100,200,250,300,350])]
        self.assertEqual(got,[0,0,0,0,0,0,1])

    def test_clock_and_pixels(self):
        self.det.sample(0,self.ref)
        with self.assertRaises(ValueError):
            self.det.sample(0,self.ref)
        with self.assertRaises(ValueError):
            self.det.sample(100,self.ref[:-1])
        with self.assertRaises(ValueError):
            self.det.sample(150,self.ref.astype(float))

    def test_step(self):
        self.assertEqual(self.det.sample(0,255-self.ref)['quality'],'uncertain')

    def test_contrast_threshold(self):
        for t,v in enumerate((23,24)):
            pic=self.ref.copy()
            pic[45:51,77:83]+=v
            self.assertEqual(self.det.sample(t*50,pic)['warning'],t)

    def test_split_targets(self):
        x=self.frame(40)
        m=self.frame(-40)
        self.assertEqual(self.det.sample(0,np.maximum(x,m))['quality'],'uncertain')

class Timeline(unittest.TestCase):
    def test_lead_boundary(self):
        from s2r_crossing.vision_score import meets
        self.assertEqual([meets(2060,t) for t in (1559,1560,1561,None)],[1,1,0,0])
    def test_dropped_timestamp(self):
        from s2r_crossing.vision_score import score
        rows=[dict(t_ms=t,delivery_ms=t+80,variant='normal',case='empty',site='U801',side=1,
                   warning=0,quality='ok',visible_px=0) for t in range(-250,6101,50)]
        self.assertEqual(score(rows)[0]['false_warning'],0)
        with self.assertRaises(ValueError):
            score(rows[1:])
        rows[-1]['delivery_ms']-=1
        with self.assertRaises(ValueError):
            score(rows)
    def test_truth_timeline(self):
        from s2r_crossing.vision_scene import position
        for sign in (-1,1):
            for t,expected in ((0,-1.75),(2060,-.72),(2780,0),(3500,.72),(4600,.72),(6040,-.72)):
                self.assertAlmostEqual(position('inbound',sign,t),sign*expected)
            self.assertIsNone(position('inbound',sign,3501))
            self.assertIsNone(position('inbound',sign,4599))
            self.assertIsNone(position('inbound',sign,6041))
    def test_frozengeometry(self):
        from s2r_crossing.vision_scene import SITES,layout
        for site in SITES:
            data,center,a,b=layout(site)
            self.assertAlmostEqual(np.linalg.norm(center[:2]-data['start']),1.4)
            self.assertAlmostEqual(a@b,0)
            self.assertGreater(np.cross(a,b)[2],0)
    def test_has_visible_but_missed_frame(self):
        from s2r_crossing.vision_score import episode
        seq=[dict(t_ms=t,delivery_ms=t+80,warning=0,visible_px=32,quality='ok') for t in range(-250,6101,50)]
        a,b=episode({},seq,2060)
        self.assertEqual((a['missed'],a['first_visible_ms'],a['lead_ms'],b['first_visible_ms']),(1,0,None,4600))
    def test_unannounced_reverse(self):
        from s2r_crossing.vision_score import episode
        seq=[dict(t_ms=t,delivery_ms=t+80,warning=int(4600<=t<=6040),visible_px=int(t>=4600),quality='ok') for t in range(-250,6101,50)]
        a,b=episode({},seq,2060)
        self.assertEqual((a['missed'],b['lead_ms'],b['warning_at_entry'],b['covered_ms']),(1,-80,0,1360))

class BrakeSupport(unittest.TestCase):
    def test_critical_gap(self):
        from s2r_crossing.vision_score import intervals
        obs=[dict(delivery_ms=t,warning=int(t in (0,1100)),quality='ok') for t in range(0,1151,50)]
        self.assertEqual(intervals(obs,1000,False),[(0,1050),(1100,2150)])
        self.assertEqual(intervals(obs,1050,False),[(0,2200)])

    def test_critical_review(self):
        from s2r_crossing.vision_score import intervals
        obs=[dict(delivery_ms=t,warning=0,quality='uncertain' if t==100 else 'ok') for t in range(0,251,50)]
        self.assertEqual(intervals(obs,1300,False),[])
        self.assertEqual(intervals(obs,1300,True),[(100,300)])

    def test_supplement_coordinates(self):
        from s2r_crossing.vision_scene import position
        self.assertAlmostEqual(position('medium',1,1648),-.72)
        self.assertAlmostEqual(position('medium',1,4188),.72)
        self.assertIsNone(position('medium',1,3100))
        self.assertIsNone(position('medium',1,5650))
