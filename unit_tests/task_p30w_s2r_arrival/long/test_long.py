import unittest
from s2r_arrival.long_source import longest

class TestWindows(unittest.TestCase):
    def test_gap(self):
        self.assertEqual(longest([(1,10),(1,11),(1,13),(1,14),(1,15)]),(3,1,13,15))

from s2r_arrival.long_source import admitted, windows
from s2r_arrival.long_times import normalize

def frame(seq=7,clock=100):
    return dict(boot_id='x',epoch=1,sequence=seq,v4l2_flags=73729,board_unix_ns=clock,
        v4l2_mono_ns=clock,clock_offset_ns=0,clock_uncertainty_ns=10,
        jpeg_markers=True,length_bytes=8,sha256='a'*64,host_rx_mono_ns=900,camera='video0')

def sample():
    a=frame();b=dict(frame(),camera='video2',sha256='b'*64)
    gpu=dict(seq=7,shift=301,due=[900,900],arr=[901,902],begin=[903,904],end=[905,906],
        infer=907,first=[908,909],complete=[910,911],done=912,
        views=[dict(camera=x['camera'],sha256=x['sha256'],first={'alarm':False},full={'alarm':False}) for x in (a,b)])
    return [(a,b)],[gpu]

class Boundaries(unittest.TestCase):
    def test_mismatch(self):
        s,g=sample();g[0]['views'][1]['sha256']='c'*64
        with self.assertRaises(ValueError):normalize(s,g)
    def test_restore_raw_sequence(self):
        s,g=sample();v=normalize(s,g)
        self.assertEqual(v[0]['seq'],0);self.assertEqual(g[0]['seq'],7)
    def test_boundary(self):
        self.assertTrue(admitted(frame(),frame(clock=10000080)))
        self.assertFalse(admitted(frame(),frame(clock=10000081)))
    def test_reconnect(self):
        a=frame();self.assertFalse(admitted(a,dict(a,epoch=2)))
        self.assertFalse(admitted(a,dict(a,boot_id='other')))
        self.assertFalse(admitted(a,frame(seq=8)))
        self.assertFalse(admitted(a,dict(a,v4l2_flags=0)))
        self.assertFalse(admitted(a,dict(a,length_bytes=0)))
        self.assertFalse(admitted(a,dict(a,clock_uncertainty_ns=-1)))
        self.assertFalse(admitted(a,dict(a,clock_offset_ns=1)))
    def test_windows(self):
        self.assertEqual(list(windows([(1,7),(2,8),(2,9),(2,11)])),[(1,1,7,7),(2,2,8,9),(1,2,11,11)])
        self.assertEqual(longest([]),(0,None,None,None))
    def test_swapped(self):
        s,g=sample();g[0]['views'].reverse()
        with self.assertRaises(ValueError):normalize(s,g)
    def test_bad_due(self):
        s,g=sample();g[0]['due'][0]=899
        with self.assertRaises(ValueError):normalize(s,g)
    def test_bad_early(self):
        s,g=sample();g[0]['views'][0]['first']['alarm']=True
        with self.assertRaises(ValueError):normalize(s,g)
    def test_bad_clock(self):
        s,g=sample();g[0]['infer']=901
        with self.assertRaises(ValueError):normalize(s,g)
    def test_drop(self):
        s,g=sample()
        with self.assertRaises(ValueError):normalize(s,[])
    def test_bad_seq(self):
        s,g=sample();g[0]['seq']=0
        with self.assertRaises(ValueError):normalize(s,g)

from s2r_arrival.long_route import admission

class SourceBudget(unittest.TestCase):
    # 0 is dropped for cold start. An imager at -600 ms receives pair 1.
    def base(self):
        return [[0,-600,-604000000,-566000000,0,0,1],[1,-500,-1,0,0,0,0]],[
            dict(received_ns=0,ready_ns=10000000),dict(received_ns=0,ready_ns=10000000)]
    def test_exhausted(self):
        z,r=self.base();self.assertEqual(admission(z,r),1)
    def test_fabricated_suffix(self):
        z,r=self.base();z[1]=[1,-500,-504000000,-466000000,0,0,1]
        with self.assertRaises(ValueError):admission(z,r)
    def test_changed_delivery(self):
        z,r=self.base();z[0][3]+=1
        with self.assertRaises(ValueError):admission(z,r)
    def test_lost_exposure(self):
        z,r=self.base();z[0][6]=0
        with self.assertRaises(ValueError):admission(z,r)
    def test_sequence_fault(self):
        z,r=self.base();z[0][0]=1
        with self.assertRaises(ValueError):admission(z,r)
    def test_noncausal(self):
        z,r=self.base();r[1]['received_ns']=20000000
        with self.assertRaises(ValueError):admission(z,r)
