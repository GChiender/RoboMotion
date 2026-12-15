import unittest
from s2r_arrival import patrol as p
class Offline(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(p.request('P46'),('P46','hybrid','baseline','sr9','DW'))
        self.assertEqual(p.request('K212','GPTAgent','停车补偿','sr9','W'),('K212','gpt','hold','sr9','W'))
    def test_registered(self):
        self.assertEqual(p.request('F01','GPTAgent','限时补偿','fit1')[2],'pulse')
        self.assertEqual(p.request('P04','混合架构','提前修正')[2],'predict')
    def test_no_implicit_registration(self):
        for a in [('K213',),('K201','GPTAgent','限时补偿'),('K201','GPTAgent','提前修正','fit1'),
                  ('P04','混合架构','提前修正','sr9','W'),('P04','GPTAgent','提前修正','fit1'),
                  ('F01','other'),('F01','混合架构','真实'),('F01','混合架构','提前修正','fit1','F'),('../P04',)]:
            with self.assertRaises(ValueError):p.request(*a)
