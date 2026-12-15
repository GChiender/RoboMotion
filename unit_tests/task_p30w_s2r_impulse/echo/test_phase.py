import unittest
from s2r_impulse.echo_phase import bracket
from s2r_impulse.echo_source import cut,WHEELS
from s2r_impulse.echo import MS
import numpy as np

class Clock(unittest.TestCase):
    def test_visibility(self):
        # 5 is inside (4,5], outside (5,6], and inside (3,7].
        self.assertEqual(bracket([(4,5),(5,6),(3,7)],5),(4,5,2))
    def test_last(self):
        self.assertEqual(bracket([(1,4),(2,6)],5),(4,6,1))
    def test_bad(self):
        with self.assertRaises(ValueError):bracket([(3,2)],5)
    def test_missing(self):
        with self.assertRaises(ValueError):bracket([],5)

class Source(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(-30,32,2,dtype=np.int64)*MS+100*MS
        x=np.zeros((len(self.t),4,8))
        x[:,:,5]=4096
        m=np.zeros((len(self.t),4,7))
        m[:,:,4]=3
        m[:,:,6]=np.arange(len(m))[:,None]
        m[15:,2,1]=-.6
        self.data={'state':(self.t,x,self.t.copy(),self.t*0+160),'target':(self.t,m,self.t.copy(),self.t*0+161)}
    def call(self):return cut(self.data,100*MS,'FR')
    def test_order(self):
        t,x,a,b,tag=self.call()
        self.assertEqual((a[1],b[1],tag['target_file'],tag['state_file']),(0,-.6,161,160))
    def test_count(self):
        self.data['target'][1][13,0,6]=2
        with self.assertRaises(ValueError):self.call()
    def test_disabled(self):
        self.data['state'][1][13,2,5]=0
        with self.assertRaises(ValueError):self.call()
    def test_host(self):
        self.data['state'][2][13:]+=20*MS
        self.assertEqual(self.call()[-1]['host_gap'],1)
    def test_plateau(self):
        self.data['target'][1][13,2,2]=.1
        with self.assertRaises(ValueError):self.call()

from s2r_impulse.echo_direction import matched

class Direction(unittest.TestCase):
    def setUp(self):
        self.plus=dict(axis='RR',clip='D7',dq_old=1.,direction=1,two_levels=1,delta_u=1.8,effort_old=.2)
        self.minus=dict(self.plus,direction=-1,two_levels=0,delta_u=-1.8)
    def test_symmetric_weight(self):
        x=[self.plus,dict(self.plus,two_levels=0),self.minus,dict(self.minus,dq_old=-.1)]
        r=matched(x)
        self.assertEqual((r['weight'],r['minus_n'],r['plus_n'],r['minus_rate'],r['plus_rate']),(1,1,2,0,.5))
    def test_match(self):
        for var in [dict(axis='RL'),dict(clip='D8'),dict(dq_old=-.1),dict(delta_u=-3.)]:
            self.assertEqual(matched([self.plus,dict(self.minus,**var)])['weight'],0)
    def test_effort(self):
        group=[self.plus,dict(self.minus,effort_old=-.1)]
        self.assertEqual(matched(group)['weight'],1)
        self.assertEqual(matched(group,True)['weight'],0)
