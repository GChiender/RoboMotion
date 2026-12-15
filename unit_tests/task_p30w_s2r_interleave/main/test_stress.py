import unittest
from s2r_interleave.stress import sequence
class Source(unittest.TestCase):
    def test_wrap(self):
        ids=sequence(5301,8074)
        self.assertEqual((len(ids),ids[:9],ids[583],ids[835:837]),(8082,list(range(4465,4474)),5048,[5300,0]))
        self.assertEqual(len(set(ids[8:])),5301)
    def test_wrong(self):
        for n in (5300,5302,0):
            with self.assertRaises(ValueError):sequence(n,8074)
