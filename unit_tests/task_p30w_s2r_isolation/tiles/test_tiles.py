import unittest
import numpy as np
from s2r_interleave.repeat import first_cycle
from s2r_isolation.tiles import score,detect

def block(a):
    return np.full((6,8),float(a))

class Tests(unittest.TestCase):
    def test_partial(self):
        # Every image hash changes. One connected group never changes.
        a,b=block(3), block(5)
        a[:2,-2:]=b[:2,-2:]=0
        self.assertIsNone(first_cycle([1,2,3],[1,2,3],['a','b','c']))
        self.assertEqual(detect(score(a,b),(.2,.2)),2)

    def test_recode(self):
        self.assertIsNone(first_cycle(range(6),range(6),list('abcdef')))
        self.assertEqual(detect(score(block(.1),block(.18)),(.2,.15)),1)

    def test_border(self):
        self.assertEqual(detect(score(block(.2),block(.19)),(.2,.2)),0)

    def test_transient(self):
        self.assertEqual(detect(score(block(0),block(1)),(.2,.2)),0)

    def test_fixed(self):
        self.assertEqual(detect(score(block(0),block(0)),(.2,.2)),3)

    def test_different_areas(self):
        a,b=block(3), block(5)
        a[:2,-2:]=b[-2:,:2]=0
        self.assertEqual(detect(score(a,b),(.25,.25)),0)

    def test_invalid(self):
        with self.assertRaises(ValueError):detect((1,2),(float('nan'),.2))
        with self.assertRaises(ValueError):score(block(1),block(-1))

from s2r_isolation.tiles import cells,change,calibrate,windows
def timings():
    return [(1+j,1+j*10**8,1+j*10**8) for j in range(6)]

class More(unittest.TestCase):
    def test_raw(self):
        gray=np.full((480,640,3),12,dtype='u1')
        gray[:16,:8]=0
        x=cells(gray,'raw')
        self.assertEqual(x.shape,(30,40))
        self.assertEqual(x[0,0],6.)

    def test_scaled(self):
        x=cells(np.full((54,96,3),127,dtype='u1'),'mini')
        self.assertEqual(x.shape,(27,48))
        self.assertEqual(x.min(),127.)
        self.assertEqual(x.max(),127.)

    def test_size(self):
        for mode in ('raw','mini','preview'):
            with self.assertRaises(ValueError):cells(np.zeros((18,24,3),dtype='u1'),mode)
            with self.assertRaises(ValueError):cells(np.zeros((54,96,3)),mode)

    def test_area(self):
        a=np.zeros((45,80))
        b=a.copy();b[:7,:10]=1
        r=change(a,b)
        self.assertEqual(r.shape,(6,8))
        self.assertEqual(r[0,0],1)
        self.assertEqual(r.sum(),1)

    def test_grid(self):
        with self.assertRaises(ValueError):change(np.zeros((30,40)),np.zeros((27,48)))

    def test_continuous(self):
        self.assertEqual(windows(timings()),[2,3,4,5])

    def test_gap(self):
        t=timings()
        for k,changeby in [(0,1),(1,50*10**6),(1,-10**8),(2,-10**8)]:
            offset=np.array([0,0,0]);offset[k]=changeby
            self.assertEqual(windows(t[:3]+[tuple(x+offset) for x in t[3:]]),[2,5])

    def test_reset(self):
        self.assertEqual(windows(timings()[:2]),[])
        self.assertEqual(windows(timings()*2),[2,3,4,5,8,9,10,11])

    def test_limit(self):
        self.assertEqual(calibrate('B_video2',[(1.,.5),(.5,1.)]),(.375,.375))

    def test_holdout(self):
        with self.assertRaises(ValueError):calibrate('D_video2',[(1.,.5)])
        with self.assertRaises(ValueError):calibrate('B_video2',[(.1,0.)])

from s2r_isolation.tiles_windows import region,event

class Review(unittest.TestCase):
    def test_upper(self):
        src=np.zeros((12,12,3),'u1')
        other=np.ones_like(src)
        output=region(src,other,'partial')
        self.assertEqual(output.sum(),108)
        self.assertEqual(output[9:].min(),1)
        self.assertEqual(other.min(),1)

    def test_lower(self):
        src=np.zeros((12,12,3),'u1')
        other=np.ones_like(src)
        self.assertEqual(region(src,other,'bottom')[-3:].max(),0)
        self.assertEqual(region(src,other,'bottom').sum(),324)

    def test_center(self):
        src=np.zeros((16,16,3),'u1')
        other=np.ones_like(src)
        self.assertEqual(region(src,other,'center').sum(),720)

    def test_unknown(self):
        with self.assertRaises(ValueError):region(None,None,'missing')

    def test_timing(self):
        a=event(timings(),{2:(.9,.05),3:(0.,0.)},(.2,.1))
        self.assertEqual((a['found'],a['frame'],a['reason'],a['host_ms'],a['by250']),(1,3,2,200.,1))

    def test_late(self):
        a=event(timings(),{4:(.01,.05)},(.2,.1))
        self.assertEqual((a['found'],a['frame'],a['reason'],a['host_ms'],a['by250']),(1,5,3,400.,0))

    def test_miss(self):
        a=event(timings(),{2:(.3,.2)},(.2,.1))
        self.assertEqual((a['found'],a['frame'],a['reason'],a['host_ms'],a['by250']),(0,None,0,None,0))

    def test_bad_index(self):
        with self.assertRaises(ValueError):event(timings(),{1:(0.,0.)},(.2,.1))

from s2r_isolation.tiles_summary import board_span

class Time(unittest.TestCase):
    def test_buffer(self):
        table=[(i*100_000_000,(i+1)*100_000_000) for i in range(6)]
        self.assertEqual(board_span(table,3),(300.,200.,0))
        self.assertEqual(board_span(table,None),(None,None,0))

    def test_inclusive(self):
        table=[(i*100_000_000,i*100_000_000+50_000_000) for i in range(6)]
        self.assertEqual(board_span(table,3),(250.,150.,1))

    def test_unknown(self):
        with self.assertRaises(ValueError):board_span([(2,1),(3,5),(6,7)],3)
        with self.assertRaises(ValueError):board_span([(1,2),(3,5),(6,7)],2)

from s2r_isolation.tiles_extra import exact,earliest

class Extra(unittest.TestCase):
    def test_fragment(self):
        im=np.zeros((120,160,3),'u1')
        a,b=im+2,im+4
        a[-20:,:20]=b[-20:,:20]=0
        self.assertTrue(exact(im,a,b))
        b[-20,0]=2
        self.assertFalse(exact(im,a,b))

    def test_shift(self):
        a=np.zeros((120,160,3),'u1')
        b,c=a+1,a+2
        b[:20,:20]=0
        c[-20:,:20]=0
        self.assertFalse(exact(a,b,c))

    def test_no_gap(self):
        v=[np.ones((27,48))*x for x in (0,1,.01,3,.02,4)]
        self.assertEqual(earliest(v,timings(),(.15,.1)),(4,0,2))
        g=timings()
        g[1]=(10,0,0)
        self.assertIsNone(earliest(v,g,(.15,.1)))

    def test_order(self):
        v=[np.ones((27,48))*x for x in (0,.1,.01,3,.02,4)]
        self.assertEqual(earliest(v,timings(),(.15,.1)),(2,0,1))
