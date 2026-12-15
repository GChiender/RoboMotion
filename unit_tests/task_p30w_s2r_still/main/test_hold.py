from unittest import TestCase
from s2r_still.hold import Rear
class State(TestCase):
    def test_keep_until_resumed(self):
        r=Rear()
        self.assertEqual([r.update(b,v,False,True) for b,v in [(False,1),(True,0),(True,1),(True,0),(False,0),(True,0)]],
                         [False,False,True,True,False,False])
    def test_fault_disconnect_clear_alarm(self):
        for fault,conn in [(True,True),(False,False)]:
            r=Rear()
            self.assertTrue(r.update(True,1,False,True))
            self.assertFalse(r.update(True,1,fault,conn))
            self.assertFalse(r.update(True,0,False,True))
    def test_invalid_is_not_observation(self):
        r=Rear()
        self.assertFalse(r.update(True,2,False,True))
        self.assertFalse(r.update(True,None,False,True))
