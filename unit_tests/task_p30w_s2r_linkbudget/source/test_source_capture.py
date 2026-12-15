from unittest import TestCase
from s2r_linkbudget import source as s

class Capture(TestCase):
    def test_S1_peer_floor(self):
        self.assertEqual(s.lower(100,(200,210),(4000,4050),0),150)

    def test_S2_clock(self):
        self.assertEqual(s.lower(100,(200,210),(4000,4103),10_000),201)
    def test_S3_origin(self):
        self.assertEqual(s.lower(100,(200,210),(9100,9000),0),210)
    def test_S4_order(self):
        with self.assertRaises(ValueError):s.lower(30,(10,36),(20,15),0)
        with self.assertRaises(ValueError):s.lower(30,(50,),(20,15),0)
        with self.assertRaises(ValueError):s.lower(30,(50,55),(20,15),-1)
    def test_S5_boot(self):
        self.assertTrue(s.paired(('front',1,7),('front',1,7)))
        self.assertFalse(s.paired(('front',1,7),('front',2,7)))
        self.assertFalse(s.paired(('front',1,7),('back',1,7)))
        self.assertFalse(s.paired(('front',1,7),('front',1,8)))
    def test_S6_gap(self):
        self.assertEqual(s.next_offsets([1,2,4],[10,30,50],[31,51,71]),[1])
        self.assertEqual(s.next_offsets([1],[10],[22]),[])
        with self.assertRaises(ValueError):s.next_offsets([1,1],[10,20],[15,25])
    def test_S7_index(self):
        self.assertEqual(s.payload(b'xxab',2,2,2),b'ab')
        with self.assertRaises(ValueError):s.payload(b'xxab',2,2,3)
        with self.assertRaises(ValueError):s.payload(b'xxab',1,2,2)
    def test_S8_formats(self):
        data='/dev/video0 camera\nformat MJPG jpeg\n640 480 [30.0, 10.0]\nformat YUYV other\n640 480 [20.0]'
        self.assertEqual(s.mjpeg_modes(data),[('video0',640,480,[30.0,10.0])])
    def test_S9_bitrate(self):
        self.assertEqual(s.rate([1,100000001,200000001],[999,20,30]),(10.0,0.002))
        with self.assertRaises(ValueError):s.rate([1,1],[1,2])

    def test_S10_B_archive_counts(self):
        from s2r_linkbudget.source_run import b_source
        state,stats,meta=b_source()
        self.assertEqual(meta['decoded'],864)
        self.assertEqual(meta['bytes'],38793927)
        self.assertEqual(len(state),30)
        self.assertEqual(sum(x['frames'] for x in state if x['camera']=='video0' and x['hz']==30),0)
        self.assertEqual([x['rows'] for x in stats],[858,1368,1360])
