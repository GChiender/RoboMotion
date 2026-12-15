import unittest

class Window(unittest.TestCase):
    def test_force_period(self):
        from s2r_traction.hold_push import clock
        self.assertEqual([t for t in range(0,4400,20) if clock(t,'clearance',None)],list(range(3000,3100,20)))
        self.assertEqual([t for t in range(0,4400,20) if clock(t,'handoff',4000)],list(range(4020,4120,20)))
        self.assertFalse(clock(10,'handoff',None))
