import unittest
from s2r_jointloop.bus import PairBus


class Bus(unittest.TestCase):
    def pair(self,b,i,lag=12,flag=0):
        for c in [0,1]:
            b.push(i,c,i*20-4*c,i*20+lag,flag)

    def test_sort(self):
        b=PairBus()
        for i,d in enumerate((55,4,32,11,5,44)):self.pair(b,i,d)
        self.assertEqual([b.tick(t)['serial'] for t in (80,100,120)],[0,1,2])

    def test_alarm_first(self):
        b=PairBus()
        for i in range(6):self.pair(b,i,11 if i!=3 else 21,int(i==3))
        self.assertEqual(b.tick(80)['block'],False)
        self.assertTrue(all(b.tick(t)['block'] for t in (100,120,140)))
        self.assertFalse(b.tick(160)['block'])

    def test_missing(self):
        b=PairBus()
        self.pair(b,1)
        self.assertEqual(b.tick(80)['fault'],'pair_missing')
        self.assertEqual(b.tick(100)['fault'],'pair_missing')

    def test_age_next(self):
        b=PairBus(220)
        self.pair(b,0)
        self.assertFalse(b.tick(220)['fault'])
        with self.assertRaises(ValueError):PairBus(240)

    def test_duplicate(self):
        b=PairBus()
        self.pair(b,0);self.pair(b,0)
        self.assertEqual(b.tick(80)['fault'],'duplicate')

    def test_gap(self):
        b=PairBus()
        self.pair(b,0);self.pair(b,2)
        b.tick(80)
        self.assertEqual(b.tick(120)['fault'],'clock')

    def test_future(self):
        b=PairBus()
        b.push(0,1,100,41,0)
        self.assertEqual(b.tick(80)['fault'],'malformed')

    def test_deadline_ms(self):
        b=PairBus();self.pair(b,0,81)
        self.assertEqual(b.tick(80)['fault'],'pair_missing')
