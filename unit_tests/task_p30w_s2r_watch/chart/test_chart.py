import unittest
from s2r_watch import chart
class Timeline(unittest.TestCase):
    def tick(self,**kw):
        return dict(dict(t=0,inside_ms=.5,graph=1,graph_overlap_ms=.5,enabled=0,overlap_ms=0,blocked=0,
                    stopped=1,peak=.008,spin=.02,cmd=0.,free=0,age=110,stamp=-20),**kw)
    def test_authority(self):
        with self.assertRaises(ValueError):
            chart.pack(self.tick(graph=0,graph_overlap_ms=0,enabled=1,overlap_ms=.5),0)
    def test_partial(self):
        z=chart.pack(self.tick(),0)
        self.assertEqual(z[1],1)
        self.assertTrue(z[0]&1 and not z[0]&2)
        self.assertTrue(chart.still([z]*26,500.5))
        self.assertFalse(chart.still([z]*25,500.5))
        m=chart.pack(self.tick(peak=.01001),0)
        self.assertFalse(chart.still([z]*25+[m],500.5))
        self.assertTrue(chart.still([z]*25+[m],500))
    def test_data_validation(self):
        for kw in (dict(peak='nan'),dict(t=1),dict(inside_ms=.7),dict(overlap_ms=.5),dict(graph_overlap_ms=0)):
            with self.assertRaises(ValueError):
                chart.pack(self.tick(**kw),0)
    def test_first(self):
        self.assertFalse(chart.still([],None))
        self.assertFalse(chart.still([],499.5))
