import unittest
from s2r_frontier import patrol

class Combined(unittest.TestCase):
    def test_valid(self):
        for s,d in [('F32','fit1'),('P01','sr9'),('F01','sr9')]:
            try: ans=patrol.request(s,'GPTAgent','接近校时',d)
            except ValueError: ans='rejected'
            self.assertEqual(ans,(s,'gpt','screen',d))
    def test_unstudied(self):
        for s,d in [('F32','live'),('P01','fit1'),('P49','sr9'),('../F01','sr9')]:
            with self.assertRaises(ValueError):patrol.request(s,'混合架构','接近校时',d)
