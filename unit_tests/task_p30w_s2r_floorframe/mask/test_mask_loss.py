import unittest
import numpy as np
from s2r_floorframe.mask_loss import classify,fan,noise

class Loss(unittest.TestCase):
    def setUp(self):
        self.m=np.zeros((2,360),bool)
        self.empty=np.zeros((3,2,360),bool)

    def test_no_cross_sensor_pair(self):
        self.m[0,0]=True
        self.m[1,1]=True
        hit,strict=classify(self.m,self.empty,self.empty)
        self.assertFalse(hit.any() or strict.any())

    def test_cross_359(self):
        self.m[0,0]=self.m[0,-1]=True
        loss=self.empty.copy()
        loss[1,0,0]=True
        loss[2,:,0]=True
        hit,strict=classify(self.m,self.empty,loss)
        self.assertEqual(hit.tolist(),[True,False,False])
        self.assertEqual(strict.tolist(),[True,True,True])

    def test_back(self):
        loss=self.empty.copy()
        loss[1,0,180]=True
        hit,strict=classify(self.m,self.empty,loss)
        self.assertFalse(strict.any())

    def test_fan(self):
        a=fan(12)
        self.assertEqual(a.shape,(360,360))
        self.assertTrue((a.sum(axis=0)==12).all())
        self.assertTrue(a[-1,0])

    def test_repeat(self):
        a=noise(10,19,3)
        self.assertEqual(a.shape,(19,3,360))
        self.assertTrue(np.array_equal(a,noise(10,19,3)))
        self.assertFalse(np.array_equal(a,noise(11,19,3)))
    def test_triple_front(self):
        from s2r_floorframe.mask_loss import gap_three
        loss=self.empty.copy()
        loss[0,0,[359,0,1]]=True
        loss[1,0,[0,1]]=True
        loss[1,1,2]=True
        loss[2,1,59:62]=True
        self.assertEqual(gap_three(loss).tolist(),[True,False,False])
