from test_event import unittest,M,photo
from s2r_frontier.eye_stream import run, make_stream
from s2r_margin.timing_source import Image
import numpy as np


def source():
    return ([(i*M,i*M,.2 if i<=100 else 0.) for i in range(0,1001,5)],
        [(i*M,0.) for i in range(0,1001,20)],
        [Image(photo(i,10 if i==100 else 0.),6*M,False,False) for i in range(0,1001,100)],
        0,1001*M)


class Prefix(unittest.TestCase):
    def test_late_not_delivered(self):
        stream=make_stream(source(),('clean',0,0,0),[])
        mat=run([605*M,606*M,607*M],stream,'rejoin')
        self.assertEqual(mat[:,1].tolist(),[0,1,0])
        self.assertTrue(np.array_equal(mat[:1],run([605*M],stream[:-1],'rejoin')))

    def test_no_pad(self):
        stream=make_stream(source(),('clean',0,0,0),[])
        self.assertEqual(run([700*M],stream,'guard')[0,1],0)

    def test_muting(self):
        side=[(310*M,3,(k,1.0)) for k in ('pad','target','state')]
        stream=make_stream(source(),('mute_pad_target',1,0,500*M),side)
        self.assertEqual([x[2] for x in stream if x[1]==3],[('pad',0.),('target',0.),('state',1.)])
