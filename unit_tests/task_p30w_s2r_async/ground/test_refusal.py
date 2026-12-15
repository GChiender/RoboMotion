import numpy as np,unittest
from s2r_async.ground_refusal import final_stop

class Refusal(unittest.TestCase):
    def test_fault_retracts_same_tick(self):
        g=np.array([1,1,1,1,0,0])
        self.assertTrue(np.array_equal(final_stop(g,[0,0,1,1]),[True,True,False,False]))
        with self.assertRaises(ValueError):final_stop(g,[0,0,1,0])
