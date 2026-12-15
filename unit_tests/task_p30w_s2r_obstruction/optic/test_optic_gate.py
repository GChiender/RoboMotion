import unittest
from s2r_obstruction.optic_gate import StationGate
from test_optic_signal import frame

OPEN=frame()
CLOSED=frame('red','horizontal')


class StationGateTest(unittest.TestCase):
    def setUp(self):
        self.g = StationGate()

    def call(self,t,image=OPEN,offset=0,still=True):
        return self.g.sample(t+offset,still,t,image)['decision']

    def test_confirmation(self):
        self.assertEqual(['hold','hold','review_open'],[self.call(t) for t in (0,100,200)])
        self.assertEqual(['hold','hold','review_closed'],[self.call(t,CLOSED) for t in (300,400,500)])

    def test_minimum_span(self):
        self.assertEqual(['hold']*3,[self.call(t) for t in (0,100,199)])
        self.assertEqual('review_open',self.call(200))

    def test_maximum_gap(self):
        self.assertEqual(['hold','hold','review_open'],[self.call(t) for t in (0,125,250)])
        self.assertEqual('hold',self.call(376))

    def test_age_bound(self):
        self.assertEqual(['hold','hold','review_open'],[self.call(t,offset=125) for t in (0,100,200)])
        self.assertEqual('hold',self.call(300,offset=126))

    def test_loss_and_recovery(self):
        for action in ('moving','unknown','lost','late','duplicate','future','tick','reordered'):
            self.g = StationGate()
            for t in (0,100,200):
                result=self.call(t)
            self.assertEqual('review_open',result)
            now = 330
            values = dict(moving=(False,300,OPEN),unknown=(True,300,frame(mark='solid')),
                          lost=(True,300,None),late=(True,201,OPEN),duplicate=(True,200,OPEN),
                          future=(True,340,OPEN),tick=(True,None,None),reordered=(True,150,OPEN))
            self.assertEqual('hold',self.g.sample(now,*values[action])['decision'],action)
            self.assertEqual(['hold','hold','review_open'],[self.call(t) for t in (400,500,600)],action)

    def test_invalid_clock(self):
        for t in (0,100,200):
            self.call(t)
        for t in (-2,True,100,199.,float('nan')):
            self.assertEqual('hold',self.g.sample(t,True,300,OPEN)['decision'])
