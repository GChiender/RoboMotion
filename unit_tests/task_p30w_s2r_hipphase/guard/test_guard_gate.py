from dataclasses import replace
import numpy as np
import unittest
from s2r_hipphase.guard_gate import Frame,commit

class Gate(unittest.TestCase):
    def setUp(self):
        self.mask=np.ones((10,20),bool)
        self.seq=[Frame('job',i,i+20,np.full(self.mask.shape,3600,dtype='uint16'))
                  for i in [1540,1560,1580]]
    def check(self,seq,primary='go'):
        return commit(primary,'job',1600,self.mask,seq)['decision']
    def test_ordered(self):
        self.assertEqual(self.check(self.seq),'go')
    def test_prior_hold(self):
        for state in ['hold','replan','unknown',None]:
            self.assertEqual(self.check(self.seq,state),'hold')
    def test_invalid(self):
        for opts in [dict(received=1601),dict(received=1579),dict(received=None),dict(scope='job2'),
                     dict(captured=1560),dict(captured=1580.),dict(captured=1581),dict(pixels=None)]:
            self.assertEqual(self.check(self.seq[:2]+[replace(self.seq[-1],**opts)]),'hold')
    def test_missing(self):
        for seq in ([],self.seq[:2],self.seq[::-1],self.seq+self.seq[:1],[None]*3):
            self.assertEqual(self.check(seq),'hold')
    def test_withdraw(self):
        for i in range(3):
            with self.subTest(i=i):
                seq=self.seq.copy()
                seq[i]=replace(seq[i],pixels=np.full(self.mask.shape,2600,dtype='uint16'))
                self.assertEqual(self.check(seq),'hold')
    def test_never_read_future(self):
        class Poison(np.ndarray):
            def __getitem__(self,key):
                raise AssertionError('accessed future image')
        self.seq[-1]=replace(self.seq[-1],received=1601,pixels=self.seq[-1].pixels.view(Poison))
        self.assertEqual(self.check(self.seq),'hold')
    def test_invalid_type(self):
        self.assertEqual(self.check(self.seq,np.array(['go'])),'hold')
    def test_explicitly_masked_range_array(self):
        masked=np.ma.array(self.seq[0].pixels,mask=self.mask)
        changed=[replace(self.seq[0],pixels=masked)]+self.seq[1:]
        self.assertEqual(self.check(changed),'hold')
    def test_empty_identity(self):
        seq=[replace(r,scope='   ') for r in self.seq]
        self.assertEqual(commit('go','   ',1600,self.mask,seq)['decision'],'hold')
