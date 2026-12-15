import unittest
import numpy as np

class Truth(unittest.TestCase):
    def test_history_25(self):
        from s2r_traction.hold_check import samples
        q=np.zeros((60,13))
        q[26,7]=.0101
        ok=samples(q)[0]
        self.assertFalse(ok[25].item() and ok[26].item())
        self.assertFalse(ok[50].item())
        self.assertTrue(ok[51].item())

    def test_renew_release(self):
        from s2r_traction.hold_check import permit
        clear=np.ones(250,dtype=bool)
        ok=clear.copy()
        self.assertTrue(permit(ok,clear,200))
        ok[100]=False
        self.assertFalse(permit(ok,clear,200))
        self.assertTrue(permit(ok,clear,201))
        clear[199]=False
        self.assertFalse(permit(ok,clear,201))
        self.assertFalse(permit(ok,clear,None))

    def test_false_accept(self):
        from s2r_traction.hold_check import classify
        self.assertEqual(classify(True,.08001,4,True,None),'false_accept')
        self.assertEqual(classify(False,.08,4,True,None),'false_reject')
        self.assertEqual(classify(False,.05,4,True,'wrong_id'),'protocol_refused')
        self.assertEqual(classify(True,.05,4,True,'bad_arrival'),'false_accept')
        self.assertEqual(classify(True,.08,5,True,None),'valid')
        self.assertEqual(classify(True,.08,5,False,None),'false_accept')
