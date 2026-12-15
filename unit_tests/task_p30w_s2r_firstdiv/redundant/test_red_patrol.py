import unittest
import numpy as np
from s2r_firstdiv.red_patrol import inputs,CASES,simulate,parse
from s2r_firstdiv.red_guard import combine
from s2r_floorframe.mask_live import Frame

class Sampling(unittest.TestCase):
    def test_scope(self):
        all_jobs=inputs('all','all')
        self.assertEqual(len(all_jobs),34*len(CASES))
        self.assertEqual(len(inputs('P41','clear')),1)
        self.assertEqual(len(inputs('P41','all')),len(CASES))
        with self.assertRaises(ValueError):inputs('P0041','clear')
        with self.assertRaises(ValueError):inputs('P41','invalid')
        with self.assertRaises(ValueError):parse(['output','0'])
        with self.assertRaises(ValueError):parse(['output','17'])

    def test_injection(self):
        base=np.zeros(360,bool)
        pair=base.copy();pair[:2]=True
        f=Frame(True,False,True,base,base,pair)
        h=Frame(False,False,False,base,base,base)
        prev=simulate(0,'stale',False,h,h,None)
        for name in CASES:
            views=simulate(100,name,True,f,h,prev)
            stamp,alarm,blind=combine(*views)
            self.assertEqual(stamp,-1 if name=='stale' else 100)
            self.assertEqual(blind,name.startswith('common'))
            self.assertEqual(alarm,not blind)
            if name=='split_low':
                self.assertEqual([v.short.sum() for v in views],[1,1,0])
            self.assertEqual(combine(*simulate(200,name,False,f,h,views)),(200,True,False))
        self.assertEqual(f.short.sum(),2)
