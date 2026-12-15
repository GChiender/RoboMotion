import unittest
from s2r_camloop.fault import PairGate,Gate

class Repeats(unittest.TestCase):
    def stream(self,mode='still',kind=PairGate):
        rear={j:'q' for j in range(30)}
        g=kind(rear) if kind==PairGate else kind()
        for i in range(36):
            serial=i//5 if mode!='same' else 0
            if mode=='rear':rear[serial]=str(serial)
            if mode=='future':rear[serial+1]=str(i)
            front=str(serial) if mode=='front' else 'f'
            depth=[] if i%2 or mode=='none' else [(i*20,str(i) if mode=='depth' else 'd')]
            if mode=='future':rear[serial]='q'
            yield g.tick(i*20,serial,front,depth,(.001*i if mode=='move' else 0.,0.))
    def test_stationary(self):
        self.assertFalse(any(self.stream(kind=Gate)))
        self.assertEqual(list(self.stream()),[False]*25+[True]*11)
    def test_moving(self):
        self.assertEqual(list(self.stream('move')),list(self.stream('move',Gate)))
        self.assertTrue(any(self.stream('move')))
    def test_unconfirmed(self):
        for mode in ('rear','same','depth','front','none'):
            self.assertFalse(any(self.stream(mode)),mode)
    def test_never_uses_future(self):
        self.assertEqual(list(self.stream('future')),[False]*25+[True]*11)
    def test_recovery_not_resume(self):
        g=PairGate({i:('a' if i<=5 else str(i)) for i in range(50)})
        for i in range(50):
            value='x' if i<=5 else str(i)
            self.assertEqual(g.tick(i*100,i,value,[(i*2,value),(i*2+1,value)],(0.,0.)),i>=5)

class Prestart(unittest.TestCase):
    def test_offset_only(self):
        from s2r_camloop.fault_early import Early
        from s2r_crossdepth.common import Freeze
        before=Early('total');old=Freeze('total')
        for t in range(-120,16000,20):
            for stream in ('front','rear','depth'):
                self.assertEqual(before.active(stream,t),old.active(stream,t+2000))
            self.assertEqual(before.range_read(t,t%80==0),old.range_read(t+2000,t%80==0))

    def test_repeat_and_restore(self):
        from s2r_camloop.fault_early import Early
        f=Early('total')
        self.assertTrue(f.range_read(6760,True))
        self.assertTrue(f.range_read(6800,False))
        self.assertTrue(f.range_read(12480,False))
        self.assertFalse(f.range_read(12520,False))

class Timing(unittest.TestCase):
    def test_excludes_previous_activity(self):
        from s2r_camloop.fault_metrics import transitions
        self.assertIsNone(transitions([0,1,1,1,0,1],40,100))
        self.assertEqual(transitions([0,1,1,1,0,1],40,120),100)
        self.assertEqual(transitions([0,0,1,1,0,1],40,120),40)
    def test_clock_rejection(self):
        from s2r_camloop.fault_metrics import transitions
        for t in (21,0,-20,120):
            with self.assertRaises(ValueError):transitions([1,1,0],t,60)
    def test_entry_time(self):
        from s2r_camloop.fault_metrics import stationary
        self.assertEqual(stationary([1,0,0,1],60),20)
        self.assertEqual(stationary([1,0,0,1],60.5),80)
        self.assertIsNone(stationary([1,0,0,1],None))
    def test_body_threshold_chatter_is_not_restart(self):
        from s2r_camloop.fault_metrics import rested_start
        self.assertEqual(rested_start([1]+[0]*24+[1]+[0]*25+[1],20,1040),1020)
        self.assertIsNone(rested_start([1]+[0]*24+[1]+[0]*25+[1],20,1020))
