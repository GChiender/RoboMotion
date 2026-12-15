import unittest
from s2r_async import route
from s2r_recovery.delivery import Range
from s2r_refuge.fault_sensor import injection, ONSET


class Sensor(unittest.TestCase):
    def test_f1_range(self):
        r=Range()
        with injection('range') as dropped:
            for t in range(ONSET-120,ONSET+140,20):
                r.read(t,True)
            self.assertEqual(r.stamp,ONSET-40)
            self.assertEqual(r.records[-4][-1],1)
            self.assertEqual(r.records[-3][-1],0)
            self.assertEqual(dropped,[ONSET+40*i for i in range(4)])
        self.assertTrue(Range.read.__module__=='s2r_recovery.delivery')

    def test_f1_camera(self):
        camera=route.Camera([dict(age_ns=100000000,conversion_ns=1)]*150,'native','normal')
        with injection('rgb') as dropped:
            for t in range(-600,ONSET+200,100):
                camera.capture(t,[0,0])
            self.assertEqual(dropped,[ONSET,ONSET+100])
            self.assertEqual(camera.records[-3][-1],1)
            self.assertEqual(camera.records[-2][-1],0)
            self.assertEqual(len(camera.c.queue),len(camera.records)-2)
            self.assertEqual([r[-1] for r in camera.exposures[-4:]],[0]*4)
        self.assertEqual(route.Camera.capture.__module__,'s2r_async.route')


class Window(unittest.TestCase):
    def evaluate(self,n=30,relapse=False,threshold=.01):
        import numpy as np
        from s2r_refuge.fault_audit import windows
        enabled=np.arange(n)<2
        request=np.zeros((n,3)); request[:2,0]=.04
        command=request.copy(); command[2,0]=.02
        xy=np.full(n,threshold); spin=np.full(n,.05)
        xy[:5]=.15
        if relapse:
            spin[-1]=.05001
        return windows(enabled,request,command,xy,spin,0)

    def test_f2_distinct_events(self):
        r=self.evaluate()
        self.assertEqual((r['disable_ms'],r['request_ms'],r['zero_ms']),(40,40,60))

    def test_f3_threshold(self):
        self.assertEqual(self.evaluate()['confirmed_ms'],600)
        self.assertIsNone(self.evaluate(29)['confirmed_ms'])
        self.assertIsNone(self.evaluate(threshold=.010001)['confirmed_ms'])

    def test_f3_relapse(self):
        r=self.evaluate(31,True)
        self.assertTrue(r['relapse'])
        self.assertEqual(r['confirmed_ms'],600)


class Evidence(unittest.TestCase):
    def test_f4_time_alignment(self):
        from s2r_refuge.fault_audit import measure,TEST
        from s2r_refuge.fault_sensor import ONSET
        for site in ('R501','R502'):
            for mode,wait in (('rgb',140),('range',80)):
                result,_=measure(TEST/'正式',site,mode)
                self.assertTrue(result['same_prefix'])
                self.assertEqual(result['trip_ms'],ONSET+wait)
                self.assertEqual(result['first_body_change_ms'],ONSET+wait+.5)
                self.assertTrue(result['disabled'])
                self.assertTrue(result['graph_stop'])
                self.assertGreaterEqual(result['confirmed_ms']-result['zero_ms'],500)

    def test_f4_unknown_input(self):
        with self.assertRaises(ValueError):
            with injection('lossy'):
                pass
