from unittest.mock import patch
from s2r_jointpatrol import record
import unittest
class Recorder(unittest.TestCase):
    def test_tail(self):
        def generate(c,arm,log):
            def packet(o,b,t,q,p,cam,rng):
                if t<=record.world.MS and t%100==0:log.append((t,cam,3,4,'frame'))
                return 4,22,'frame'
            return packet
        history=[]
        with patch.object(record,'original',generate),patch.object(record.world,'MS',20000),patch.object(record.world.sight,'interpret',lambda image:3):
            cam=record.extended({},'lookout',history)
            for t in [20000,20020,20100]:
                for i in [0,1]:
                    self.assertEqual(cam(None,None,t,None,None,i,None),(4,22,'frame'))
        self.assertEqual([r[:4] for r in history],[(t,i,3,4) for t in (20000,20100) for i in [0,1]])

    def test_terminal_pair(self):
        from s2r_jointpatrol.audit import rgb_complete
        self.assertTrue(rgb_complete(2095,209400))
        self.assertFalse(rgb_complete(2094,209400))
        self.assertFalse(rgb_complete(2096,209400))
