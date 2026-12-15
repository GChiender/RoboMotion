from unittest import TestCase
import numpy as np
from s2r_wheelhold.decay import limit
class Decay(TestCase):
 def test_values(self):
    w=np.array([0,1,-1,10])
    np.testing.assert_allclose(limit(w,.25,1.),[.75,.25+.5/np.e,.25+.5/np.e,.25])
 def test_converges(self):
    np.testing.assert_array_equal(limit(np.array([0,1,5,50.]),.75,.2),np.full(4,.75))
 def test_order(self):
    d=limit(np.arange(4)*.05,.05,.05)
    self.assertTrue((np.diff(d)<0).all())
 def test_partial(self):
    with self.assertRaises(ValueError):limit(np.zeros(3),.05,.2)
 def test_bad(self):
    for a,b in [(1,.2),(.05,0),(.25,-1),(.5,float('nan'))]:
        with self.assertRaises(ValueError):limit(np.ones(4),a,b)
    with self.assertRaises(ValueError):limit([np.nan]*4,.05,.5)
