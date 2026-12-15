import unittest,tempfile
from pathlib import Path
from patrol30 import mission
from patrol30.route import itinerary
from patrol30.scenes import scenes
class Check(unittest.TestCase):
    def test_lights(self):
        for color in ('normal','alarm'):
            for k in range(8):self.assertEqual(mission.classify(mission.panel(color,k)),color)
        self.assertEqual(mission.classify(mission.panel('normal',3,True)),'unknown')
    def test_none(self):
        self.assertEqual(mission.classify(None),'unknown')
    def test_all(self):
        for s in scenes():
            l=itinerary(s)
            self.assertLessEqual(sum(map(len,l))+3,48)
            self.assertEqual(len(l),4)
    def one(self,case,goal):
        s=dict(id='P01',size=[8,8],boxes=[],start=[2,2],points=[[3.6,2],[3.6,3.6],[2,3.6]])
        with tempfile.TemporaryDirectory() as td:
            r=mission.simulate(s,case,Path(td))
            self.assertTrue(r['passed'],r)
            self.assertEqual(r['complete'],goal)
            self.assertEqual(r['contact'],False)
            self.assertEqual(r['forbidden'],0)
            if goal:self.assertEqual(r['checks'],3)
            else:self.assertTrue(r['stop_ms'] is not None)
            return r
    def test_loop(self):self.one('nominal',True)
    def test_outage(self):self.one('link',False)
    def test_cross(self):
        r=self.one('cross',True)
        self.assertGreaterEqual(r['resume_after_clear_ms'],2000)
    def test_camera(self):self.one('camera',False)
