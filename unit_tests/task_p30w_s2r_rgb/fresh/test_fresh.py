import unittest
from s2r_rgb import fresh as f
class Fresh(unittest.TestCase):
    def test_projection(self):
        d=dict(kind='corridor',people=[{},{}],alarm=True,alarm_reasons=['near_person'],
               occupancy=[{'status':'near_in_lane'}, {'status':'uncertain'}])
        self.assertTrue(callable(f.anonymous))
        a=f.anonymous(d)
        self.assertEqual((a['people'],a['near'],a['uncertain']),(2,1,1))
        self.assertTrue(a['alarm'])
        d['occupancy'][0]['status']='unexpected'
        with self.assertRaises(ValueError):f.anonymous(d)
    def test_warning_without_current_box(self):
        d=dict(kind='corridor',people=[],alarm=True,alarm_reasons=['unresolved_preexisting_warning'],occupancy=[])
        self.assertTrue(callable(f.anonymous))
        self.assertTrue(f.anonymous(d)['alarm'])
    def test_sync(self):
        self.assertTrue(callable(f.check_pair))
        a=dict(sequence=7,board_ns=10,boot_id='a',camera='video0')
        b=dict(a,board_ns=10_000_010,camera='video2')
        self.assertTrue(f.check_pair(a,b))
        for bad in [dict(b,board_ns=10_000_011),dict(b,boot_id='b'),dict(b,sequence=8),a]:
            with self.assertRaises(ValueError):f.check_pair(a,bad)
    def test_alignment(self):
        self.assertTrue(callable(f.indices))
        self.assertEqual(f.indices([1000,3000,5000],2600,1),(1,0))
        with self.assertRaises(ValueError):f.indices([1000,3000,5000],2600,0)
        with self.assertRaises(ValueError):f.indices([1000,3000,5000],800,0)
