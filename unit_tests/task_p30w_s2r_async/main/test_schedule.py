import unittest
from s2r_async.schedule import Calendar,MS,simulate_ready


class Schedule(unittest.TestCase):
    def test_clock(self):
        self.assertEqual(simulate_ready(31,22,10,24,80),43)

    def test_serial(self):
        self.assertEqual(simulate_ready(31,100,10,24,100),114)

    def test_unchanged(self):
        self.assertEqual(simulate_ready(31,100,10,24,None),100)

    def test_delayed(self):
        c=Calendar()
        c.add((0,0,100*MS,0,(0,1),True))
        self.assertIsNone(c.sample(80*MS)['serial'])
        self.assertTrue(c.sample(100*MS)['alarm'])

    def test_early_positive(self):
        c=Calendar()
        c.add((0,0,100*MS,0,(0,0),True),[(45*MS,True)])
        self.assertFalse(c.sample(40*MS)['alarm'])
        self.assertTrue(c.sample(60*MS)['alarm'])

    def test_delivery_silence(self):
        c=Calendar()
        c.add((0,0,100*MS,0,(0,0),True))
        for t in range(100,241,20):last=c.sample(t*MS)
        self.assertEqual(last['fault'],'image_deadline')
