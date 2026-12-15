from unittest import TestCase
from s2r_station.evidence import split,terminal
class Boundaries(TestCase):
    def test_arrival(self):
        self.assertEqual(split({'present':0,'angle':None}), 'not_reached')
        self.assertEqual(split({'present':1,'angle':4.3}),'margin')
        self.assertEqual(split({'present':1,'angle':5.}),'thin')
        self.assertEqual(split({'present':1,'angle':5.00001}),'outside')
        with self.assertRaises(ValueError):split({'present':1,'angle':float('nan')})
    def test_veto(self):
        def event(ms,status):
            return dict(ms=ms,status=status,requested=8,permit=False,upstream=False,effects=['STOP','ALERT'])
        log=[event(200,'RUNNING'),event(400,'REVIEW'),event(600,'REVIEW')]
        self.assertTrue(terminal(log,400,8))
        for key,value in [('status','STEP_DONE'),('requested',9),('upstream',True),('permit',True),('effects',['STOP'])]:
            self.assertFalse(terminal(log[:-1]+[dict(log[-1],**{key:value})],400,8))
        self.assertFalse(terminal(log,800,8))
        self.assertFalse(terminal(log,200,8))
