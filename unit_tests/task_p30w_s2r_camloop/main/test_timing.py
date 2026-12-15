import unittest
from s2r_camloop import timing as t

class Clock(unittest.TestCase):
    def test_actual_times(self):
        row=(10,12,15,19)
        self.assertEqual(t.times(row,12,'native',100),(-2,0,7,98))
        self.assertEqual(t.times(row,12,'edge20',100),(-2,0,7,20000007))
        self.assertEqual(t.times(row,12,'edge10',100),(-2,0,7,10000007))
    def test_grid(self):
        self.assertEqual([t.tick(i) for i in (0,1,19_999_999,20_000_000,20_000_001)],[0,20,20,20,40])
    def test_fail_closed(self):
        for x in [(10,10,20,20),(11,10,20,20),(10,15,9,20),(10,15,20,14),(10,15,20,130)]:
            with self.assertRaises(ValueError):t.times(x,0,'native',100)
        with self.assertRaises(ValueError):t.times((1,2,12,13),3,'fast',20)
    def test_pairs(self):
        rows=t.source()
        self.assertEqual(len(rows),5301)
        self.assertEqual(rows[7][0],2723216106000)
        self.assertGreater(rows[1][0]-rows[0][0],10**9)

class Consistency(unittest.TestCase):
    def test_measured_gate(self):
        from s2r_watch.order import OrderedGate
        C=t.clock_gate(t.timeline('edge10'))
        for variant in ['normal','retag','stale','skip','reverse']:
            g=C()
            for at,seq,age in [(k,5,k+104.002188) for k in range(0,120,20)]+[(120,6,125.257042)]:
                if at==120:
                    if variant=='retag':age+=.1
                    if variant=='stale':age=231.
                    if variant=='skip':seq=7
                    if variant=='reverse':seq=4
                g.sample(at,xy=(1.,4.),yaw=0.,still=True,healthy=True,range_ms=at,age_ms=age,serial=seq,free=True,blocked=False,ok=True)
            self.assertEqual(g.phase=='observe',variant=='normal')
