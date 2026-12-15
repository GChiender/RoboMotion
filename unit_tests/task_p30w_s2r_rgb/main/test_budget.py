import unittest
from s2r_rgb import budget as b
import numpy as np
M=1000000

class Timing(unittest.TestCase):
    def test_serial_and_zero(self):
        self.assertTrue(callable(b.completions))
        self.assertEqual(b.completions([0,1,7],[1.5,1,0]),[1500000,2500000,2500000])
        self.assertEqual(b.completions([0,2,7],[0,0,0]),[0,2,7])
        with self.assertRaises(ValueError):b.completions([1],[-1])
        with self.assertRaises(ValueError):b.completions([2,1],[1,1])

    def test_strictly_causal_including_boundary(self):
        self.assertTrue(callable(b.trace))
        t,a=b.trace([0,100*M],[200*M,260*M],200*M,280*M,0)
        np.testing.assert_array_equal(a,[200,220,240,160])
        self.assertEqual(b.longest(a<=250),4)
        t,a=b.trace([0,100*M],[200*M,260*M],200*M,280*M,11)
        np.testing.assert_array_equal(a,[211,231,251,171])
        self.assertEqual(b.longest(a<=250),2)
        with self.assertRaises(ValueError):b.trace([0],[200*M],100*M,280*M,0)

    def test_mismatch(self):
        self.assertTrue(callable(b.match))
        f=dict(camera='video2',segment=1,idx=2,sequence=3,sha256='abc',alarm=False)
        q=dict(f,batch=3,size=1,pair_ms=9,decode_ms=2,v10_alarm=False)
        r=dict(views={'video2':f},batch=3)
        self.assertEqual(b.match(r,[q]),11)
        for fault in [dict(sha256='other'),dict(batch=1),dict(v10_alarm=True)]:
            with self.assertRaises(ValueError):b.match(r,[dict(q,**fault)])
