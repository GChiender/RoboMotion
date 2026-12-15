import unittest
import numpy as np
from s2r_reentry.sensor import clip

class TrainingSensor(unittest.TestCase):
    def test_boundary(self):
        image=np.full((96,256),2.,np.float32)
        ref=image+1
        y=clip(image,ref)
        self.assertEqual(y.shape,(96,160))
        self.assertEqual(np.unique(y[:,:22]).tolist(),[3.])
        self.assertTrue((y[:,22:138]==2).all())
        self.assertTrue((y[:,138:]==3).all())
        self.assertTrue((image==2.).all())
    def test_invalid(self):
        blank=np.ones((96,256),np.float32)
        for a,b in [(blank,blank[:,1:]),(blank*0,blank),(blank,blank*np.nan)]:
            with self.assertRaises(ValueError):clip(a,b)
