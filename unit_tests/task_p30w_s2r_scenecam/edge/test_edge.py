import unittest
import numpy as np
from s2r_scenecam.edge_eval import diagnose,link


class Edge(unittest.TestCase):
    def setUp(self):
        self.im=np.full((54,96,3),100,np.uint8)
        self.im[27:]=160

    def test_dark(self):
        self.assertEqual(diagnose(self.im*0)['reason'],'raw2')
        self.im[:,:12]=0
        self.assertEqual(diagnose(self.im)['reason'],'quick')

    def test_marker(self):
        self.im[:,:12]=0
        self.im[8:11,30:33]=[214,48,30]
        self.assertEqual(diagnose(self.im)['offline'],1)

    def test_mirror(self):
        self.im[[47,39,31],:10]=100
        self.assertEqual(diagnose(self.im)['reason'],'six')
        self.assertEqual(diagnose(self.im)['offline'],0)

    def test_uniform(self):
        self.im[:,-10:]=120
        self.assertEqual(diagnose(self.im)['offline'],2)

    def test_restart(self):
        self.assertEqual(link(80,[[60,80,65]]),'unlinked')
        self.assertEqual(link(60,[[60,80,65]]),'start')
        self.assertEqual(link(70,[[60,80,65]]),'during')

    def test_mirror_cover(self):
        from s2r_scenecam.edge_eval import controls
        d={v['case']:v for v in controls()}
        self.assertEqual(d['pattern_cover']['vote'],2)
        self.assertEqual(d['pattern_cover']['offline'],0)
        self.assertEqual(d['dark']['offline'],2)
        self.assertEqual(d['marker']['offline'],1)

    def test_invalid_size(self):
        with self.assertRaises(ValueError):diagnose(self.im[:,:95])

    def test_thresholds(self):
        self.im[:,:10]=100
        self.im[2,:10]=118
        self.assertEqual(diagnose(self.im)['offline'],2)
        self.im[2,0]=119
        self.assertEqual(diagnose(self.im)['offline'],0)
