import unittest
from s2r_rgb import source_lag as sl

class Source(unittest.TestCase):
    def test_causality(self):
        self.assertTrue(callable(sl.intervals))
        f=dict(sequence=0,boot_id='a',v4l2_flags=73729,v4l2_mono_ns=10,board_dequeue_mono_ns=32)
        g=dict(f,sequence=1,v4l2_mono_ns=30,board_dequeue_mono_ns=51)
        self.assertEqual(sl.intervals(f,g),(22,20,2))
        for change in [dict(sequence=2),dict(boot_id='b'),dict(v4l2_flags=8193),dict(board_dequeue_mono_ns=29)]:
            with self.assertRaises(ValueError):sl.intervals(f,dict(g,**change))
    def test_components(self):
        self.assertTrue(callable(sl.components))
        row=dict(views={'a':dict(estimate_ns=100,dequeue_ns=50,host_ns=172),
                        'b':dict(estimate_ns=116,dequeue_ns=45,host_ns=161)},
                 rx_ns=172,ready_ns=192,age_ns=92)
        self.assertEqual(sl.components(row,181),(50,22,9,11))
        with self.assertRaises(ValueError):sl.components(row,193)
        with self.assertRaises(ValueError):sl.components(dict(row,age_ns=94),180)
