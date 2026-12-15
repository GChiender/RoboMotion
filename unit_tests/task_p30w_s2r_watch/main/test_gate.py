import unittest
from s2r_watch.stage import Gate


def step(g,t,**kw):
    data=dict(xy=(1.,4.),yaw=0.,still=True,healthy=True,range_ms=t-40,
              age_ms=100.+t%100,serial=t//100,free=True,blocked=False,ok=True)
    data.update(kw)
    return g.sample(t,**data)


def ready(n=3000):
    g=Gate()
    for t in range(0,n,20):
        assert not step(g,t)
    return g


class TestGate(unittest.TestCase):
    def test_clear(self):
        g=ready()
        self.assertTrue(step(g,3000))
        self.assertEqual(g.release,3000)
        self.assertFalse(step(g,3020,ok=False))
        self.assertFalse(step(g,3040,healthy=False))

    def test_missing(self):
        for field in (dict(age_ms=float('nan')),dict(age_ms=231),dict(age_ms=-1),
                      dict(range_ms=3001),dict(range_ms=2899),dict(healthy=False),dict(serial=4),
                      dict(xy=(float('inf'),4)),dict(yaw=float('nan'))):
            g=ready()
            self.assertFalse(step(g,3000,**field))
            self.assertFalse(any(step(g,t) for t in range(3020,7200,20)))
        for t in [3001,3020,2980]:
            self.assertFalse(step(ready(),t))

    def test_dwell(self):
        for f in (dict(still=False),dict(xy=(1.081,4)),dict(yaw=.09)):
            g=ready()
            self.assertFalse(step(g,3000,**f))
            self.assertFalse(any(step(g,t) for t in range(3020,6200,20)))
            self.assertTrue(step(g,6200))

    def test_occupied(self):
        g=ready()
        self.assertFalse(step(g,3000,free=False))
        self.assertFalse(any(step(g,t) for t in range(3020,5200,20)))
        self.assertFalse(step(g,5200,blocked=True))
        self.assertFalse(any(step(g,t) for t in range(5220,5400,20)))
        self.assertTrue(step(g,5400))

    def test_blocked_or_other_denial(self):
        for f in (dict(ok=False),dict(blocked=True)):
            self.assertFalse(step(ready(),3000,**f))
