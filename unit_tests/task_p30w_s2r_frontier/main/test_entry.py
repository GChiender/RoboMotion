import unittest
from s2r_frontier import patrol

class Entry(unittest.TestCase):
    def test_select(self):
        self.assertEqual(patrol.request('F04','GPTAgent','参考校时'),('F04','gpt','sync100','sr9'))
    def test_original(self):
        self.assertEqual(patrol.request('F01'),('F01','hybrid','base','sr9'))
    def test_no_transport(self):
        for s in ('F00','F33','192.0.2.100','F01/..','P31','F1'):
            with self.assertRaises(ValueError):patrol.request(s)
    def test_unmeasured(self):
        for mode,k,d in [('live','参考校时','sr9'),('GPTAgent','参考校时','fit1'),('混合架构','原策略','live'),('GPTAgent','直线','sr9')]:
            with self.assertRaises(ValueError):patrol.request('F11',mode,k,d)
