import unittest
from s2r_continuum import long_source
from s2r_sameworld.run import PARENT
from s2r_endtour.source import stream
class Extend(unittest.TestCase):
    def test_horizon(self):
        frames,due,sides,ids=stream()
        self.assertLessEqual(frames[-2][2],1_200_000_000_000)
        self.assertGreater(frames[-1][2],1_200_000_000_000)
        baseline=long_source.model_inputs(PARENT/'长测/输入.csv')
        self.assertEqual(len(due),len(frames)+8)
        self.assertEqual(len(baseline[0]),13464)
        self.assertEqual((due[:13464],sides[:13464],ids[:13464]),baseline)
        self.assertEqual(long_source.END,900_000_000_000)
