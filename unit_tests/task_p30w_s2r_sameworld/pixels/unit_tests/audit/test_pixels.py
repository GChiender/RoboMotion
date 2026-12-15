import unittest
import numpy as np
from s2r_sameworld.pixels import schedule, verify_boundary, window_check, check_clock

class Timing(unittest.TestCase):
    def setUp(self):
        self.tape=np.array([[7+i,t,t+10,t+11,t+12,1] for i,t in
            enumerate((411599999999,411600000000,412800000000))],dtype='i8')

    def test_only_commit_moves(self):
        orig=self.tape.copy()
        for arm,delta in [('before',[0,480,480]),('after',[0,0,480]),('contact',[0,0,0])]:
            changed=schedule(self.tape,arm)
            expected=orig.copy()
            expected[:,4]+=np.array(delta)*1000000
            np.testing.assert_array_equal(changed,expected)
            np.testing.assert_array_equal(self.tape,orig)
        with self.assertRaises(ValueError):schedule(self.tape,'other')

    def test_missing_or_changed_pair(self):
        for bad in [self.tape[:-1],self.tape[::-1],self.tape+1]:
            with self.assertRaises(ValueError):check_clock(self.tape,bad,414000)
        self.assertEqual(check_clock(self.tape,self.tape,414000),1180)
        self.assertEqual(check_clock(self.tape,self.tape[:2],412000),0)

class Boundary(unittest.TestCase):
    def setUp(self):
        self.plant=np.arange(220*45).reshape(220,45)
        t=np.arange(200,4201,20)
        self.b=np.c_[t,t/1000+3.2,self.plant[9:210]]
        self.obs=np.zeros((220,20))
        self.obs[:,0]=np.arange(220)*20
        self.obs[:,15]=np.arange(220)//3+8
        self.obs[:,16]=100
        self.w=[dict(t=int(r[0]),serial=int(r[15]),age_ms=r[16],ready=r[0]==3200)
                for r in self.obs[11:161]]

    def test_physical_seam(self):
        self.assertEqual(verify_boundary(200,self.b,self.plant),201)
        for j in [0,1,2,46]:
            bad=self.b.copy()
            bad[1,j]+=1
            with self.assertRaises(ValueError):verify_boundary(200,bad,self.plant)
        with self.assertRaises(ValueError):verify_boundary(200,self.b[1:],self.plant)
        with self.assertRaises(ValueError):verify_boundary(None,self.b,self.plant)

    def test_observation_window(self):
        self.assertEqual(window_check(200,3200,11,self.w,self.obs),61)
        for bad in [self.w[1:],self.w[:-1],self.w[:-1]+[dict(self.w[-1],serial=11)]]:
            with self.assertRaises(ValueError):window_check(200,3200,11,bad,self.obs)
        with self.assertRaises(ValueError):window_check(200,None,11,self.w,self.obs)
        self.obs[160,16]=3001
        self.w[-1]['age_ms']=3001
        with self.assertRaises(ValueError):window_check(200,3200,11,self.w,self.obs)
