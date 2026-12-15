import unittest
from s2r_split.debt import protect
class Chain(unittest.TestCase):
    def test_next(self):
        self.assertTrue(protect(123503285,35200000))
    def test_early(self):
        self.assertFalse(protect(120000000,14999999))
        self.assertTrue(protect(120000000,15000000))
    def test_overflow(self):
        self.assertTrue(protect(166740000,0))
    def test_invalid(self):
        for k in (0.1,False,-1):
            with self.assertRaises(ValueError):protect(k,0)

from s2r_split.debt import ORDER,decide,summarize
from s2r_split.guard import HERE,PRIOR,read
class Proof(unittest.TestCase):
    def test_complete(self):
        grid=[dict(start=j,rule=k,changes=0,crops=0,late=1-k) for j,k in ORDER]
        self.assertTrue(decide(grid))
        with self.assertRaises(ValueError):decide(grid[:-1])
        grid[4]['late']=1
        self.assertFalse(decide(grid))
        grid[4]['late']=0
        grid[2]['changes']=1
        self.assertFalse(decide(grid))
    def test_reconstruction(self):
        pairs=read(PRIOR/'处理/交接.csv')[8074:]
        old=read(HERE/'实测/窗口0.csv')
        win=read(HERE/'实测/窗口1.csv')
        r,_=summarize(3,win,old,pairs)
        self.assertEqual((r['pairs'],r['changes'],r['late']),(384,0,1))
        win[134]['age_ns']='0'
        with self.assertRaises(ValueError):summarize(3,win,old,pairs)
