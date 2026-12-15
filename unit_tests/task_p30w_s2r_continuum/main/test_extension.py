import unittest
from s2r_continuum.long_source import stream
from s2r_headstart.source import inputs

class Extension(unittest.TestCase):
    def test_long_is_new(self):
        old,events=inputs()
        frames,dues,clocks,ids=stream()
        self.assertEqual(clocks[:8082],events)
        self.assertEqual(dues[:8082],[int(r['due_ns']) for r in old])
        self.assertEqual(ids[:8082],[int(r['seq']) for r in old])
        self.assertEqual(len(ids),len(frames)+8)
        self.assertGreater(frames[-1][2],900000000000)
        self.assertLessEqual(frames[-2][2],900000000000)
        self.assertTrue(all(i==(4465+n)%5301 for n,i in enumerate(ids)))
        self.assertTrue(all(v==i+7 for i,(v,*_) in enumerate(frames)))
        self.assertTrue(all(max(a)<min(b) for a,b in zip(clocks,clocks[1:])))
        self.assertTrue(all(a<=max(b) for a,b in zip(dues,clocks,strict=True)))
