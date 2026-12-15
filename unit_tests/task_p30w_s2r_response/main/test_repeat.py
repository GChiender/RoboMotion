import numpy as np
from unittest import TestCase
from s2r_response.repeat import triples,adjust
class Holds(TestCase):
    def test_only_threes(self):
        np.testing.assert_array_equal(triples([0,1,1,0,1,1,1,0,1,1,1,1,0]),[4])
    def test_causal(self):
        q=np.array([[0.],[0.],[0.],[0.],[16.]])
        v=np.array([[1.],[1.],[1.],[1.],[5.]])
        t=np.arange(5)*1000000000
        a=np.array([1,3,4])
        h=np.array([1,3,0])
        y,s=adjust(q,v,t,a,h,'advance')
        np.testing.assert_array_equal(y[:,0],[1.,3.,16.])
        np.testing.assert_array_equal(s[:,0],[1.,1.,5.])
        b,w=adjust(q,v,t,a,h,'bridge')
        np.testing.assert_array_equal(b[:,0],[4.,12.,16.])
        np.testing.assert_array_equal(w[:,0],[2.,4.,5.])
