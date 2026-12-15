import unittest
from s2r_contactbias.veto import trigger
class Observation(unittest.TestCase):
    def test_cases(self):
        for kind,delay,why in [('second_close',40,'occupied'),('late_close',40,'late'),('pause',20,'missing'),('frozen',20,'frozen')]:
            row=dict(case=kind,commit_ms=0,move_ms=20,onset_ms=80,solid_ms=80,capture_ms=80+(delay-20)//2,stop_ms=80+delay,reason=why)
            self.assertEqual(trigger(60+delay,row),'')
            self.assertEqual(trigger(80+delay,row),why)
            self.assertEqual(trigger(200,row),why)
            for bad in [dict(stop_ms=80),dict(capture_ms=100),dict(commit_ms=20,move_ms=0),dict(solid_ms=60),dict(reason='unknown'),dict(case='common_miss')]:
                with self.assertRaises(ValueError):trigger(100,{**row,**bad})
            with self.assertRaises(ValueError):trigger(119,row)
