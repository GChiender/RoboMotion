from s2r_sameworld.history_records import offset
import unittest

def observed(i):
    p=dict(track_id=i,bbox_xyxy=[1,2,3,4],trail=[[2,3]],score=.8)
    return [{},{'detections':[dict(p)],'people':[dict(p,speed=.5)]}]

class Projection(unittest.TestCase):
    def test_two_criteria(self):
        v=offset(observed(40),observed(2),40,2)
        self.assertFalse(v['after'])
        self.assertTrue(v.get('posthoc',False))
    def test_no_cover_for_difference(self):
        for change in (dict(score=.1),dict(track_id=7),dict(trail=[]),dict(bbox_xyxy=[1,2,3,6]),dict(extra_id=40)):
            a=observed(40)
            a[1]['detections'][0].update(change)
            with self.subTest(change=change):
                with self.assertRaises(ValueError):offset(a,observed(2),40,2)
    def test_cannot_fix_motion(self):
        a=observed(40)
        a[1]['people'][0]['speed']=.7
        self.assertFalse(offset(a,observed(2),40,2).get('posthoc',False))
