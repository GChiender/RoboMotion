import unittest,math
from patrol30.coupled import control,arrived
class Check(unittest.TestCase):
    def test_stop(self):
        q=[0,0,.5,1,0,0,0]
        self.assertEqual(list(control(q,[2,0],0,False)),[0.,0.,0.])
        self.assertGreater(control(q,[2,0],0,True)[0],0)
        self.assertLessEqual(control(q,[2,0],0,True)[0],.20)
    def test_turn(self):
        q=[0,0,.5,1,0,0,0]
        self.assertGreater(control(q,[0,2],math.pi/2,True)[2],0)
        self.assertLess(control(q,[0,-2],-math.pi/2,True)[2],0)
    def test_gate(self):
        good=[.08,5,.01,.05]
        self.assertTrue(arrived(*good))
        for i in range(4):
            bad=good.copy();bad[i]+=.0001
            self.assertFalse(arrived(*bad))
            bad[i]=math.nan
            self.assertFalse(arrived(*bad))
    def test_lateral_settle(self):
        from patrol30 import coupled
        q=[0,0,.55,1,0,0,0]
        fn=getattr(coupled,'settle_control',control)
        self.assertLess(abs(fn(q,[.045,.024],0,True)[1]),.005)
        self.assertGreater(fn(q,[1.,.024],0,True)[1],.05)
    def test_precise(self):
        from patrol30 import coupled
        fn=getattr(coupled,'align_control',coupled.settle_control)
        q=[0,0,.55,1,0,0,0]
        for angle in (2.,-2.):
            x,y,z=fn(q,[.02,.001],math.radians(angle),True)
            self.assertEqual((x,y),(0,0));self.assertGreater(z*angle,0)
            self.assertLessEqual(abs(z),.22)
            self.assertEqual(list(fn(q,[.02,.001],math.radians(angle),False)),[0,0,0])
        self.assertEqual(list(fn(q,[.02,.001],math.radians(.8),True)),[0,0,0])
    def test_deviation(self):
        from patrol30 import coupled
        guard=getattr(coupled,'deviated',lambda *a:False)
        self.assertTrue(guard([0,0],[1,0],[.5,.121]))
        self.assertTrue(guard([0,0],[1,0],[1.13,0]))
        self.assertFalse(guard([0,0],[1,0],[.5,.119]))
        self.assertTrue(guard([0,0],[0,0],[0,.13]))
    def test_no_pivot_at_stop(self):
        from patrol30 import coupled
        fn=getattr(coupled,'approach',coupled.align_control)
        self.assertEqual(fn([0,0,.5,1,0,0,0],[.02,.001],math.radians(2.),True),[0,0,0])
