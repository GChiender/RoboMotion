import unittest
from s2r_isolation.clock import charges, event_window
class Causal(unittest.TestCase):
    def test_order(self):
        items=[{'seq':4465+i,'index':i-8,'order':i,'due_ns':i,'finish_ns':i+13} for i in range(11)]
        self.assertEqual(charges(items,[8,9,10]),[13]*3)
        for key in ('seq','order','due_ns','index','finish_ns'):
            r=items[:-1]+[dict(items[-1],**{key:0})]
            with self.assertRaises(ValueError):charges(r,[8,9,10])
    def test_partial(self):
        self.assertFalse(event_window(13000,700))
        self.assertTrue(event_window(12560,700))
