from hashlib import sha256
import json
import math
import unittest

from s2r_obstruction.optic import observe, read_rgb, render


class CameraTest(unittest.TestCase):
    def setUp(self):
        self.map = {'size':[9,7],'boxes':[[6.,3.,6.5,4.,1.]]}
        self.leg = [[2,3.5],[4,3.5]]
        self.pose = (4,3.5,0.)

    def test_pixel_roundtrip(self):
        for state in ['closed','open','missing','occluded']:
            args = (self.map,self.leg,self.pose,state)
            image = render(*args)
            data = json.loads(json.dumps(observe(*args)))
            self.assertEqual(sha256(image.tobytes()).hexdigest(),data.pop('sha256'))
            self.assertEqual(read_rgb(image),data)
            self.assertEqual(state if state in ['closed','open'] else 'unknown',data['reading'])

    def test_pose_and_map_change_the_pixels(self):
        a = observe(self.map,self.leg,self.pose,'missing')
        q = (4.1,3.5,.27)
        b = observe(self.map,self.leg,q,'missing')
        c = observe(dict(self.map,boxes=[]),self.leg,self.pose,'missing')
        self.assertEqual(3,len({r['sha256'] for r in [a,b,c]}))

    def test_occluding_box(self):
        wall = dict(self.map,boxes=[[4.65,2,4.7,5,1.6]])
        for signal in ['closed','open']:
            self.assertEqual('unknown',observe(wall,self.leg,self.pose,signal)['reading'])

    def test_backward(self):
        self.assertEqual('unknown',observe(self.map,self.leg,(4,3.5,math.pi),'open')['reading'])

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            observe(self.map,self.leg,(4,3.5,math.nan),'open')
