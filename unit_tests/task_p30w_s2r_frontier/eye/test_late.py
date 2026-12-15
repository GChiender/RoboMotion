from test_event import unittest,feed,IntentGate,M,photo
from dataclasses import replace


def queued(change=lambda x:x):
    g=feed(IntentGate(),end=655,lost=(600,))
    assert g.check(655*M)==('image_silent',False)
    g.pair(660*M,change(photo(660,lag=60)))
    return g


class Queue(unittest.TestCase):
    def test_contiguous(self):
        self.assertEqual(queued().check(660*M),('quiet',True))

    def test_invalid(self):
        for fn in [lambda p:replace(p,digest=photo(500).digest),lambda p:replace(p,seq=(7,7)),
                   lambda p:replace(p,valid=False),lambda p:replace(p,stamp=(599*M,560*M)),
                   lambda p:replace(p,arrived=(660*M,660*M))]:
            with self.subTest(fn=fn):
                self.assertNotEqual(queued(fn).check(660*M)[0],'quiet')

    def test_imu_fault(self):
        g=feed(IntentGate(),end=500)
        g.sample(655*M,655*M,0.)
        g.pair(660*M,photo(660,lag=60))
        self.assertFalse(g.check(660*M)[1])
