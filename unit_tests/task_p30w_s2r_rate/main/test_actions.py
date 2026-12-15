import unittest
from s2r_rate.queue import parse
class Actions(unittest.TestCase):
    def test_mixed(self):
        self.assertEqual(parse(['V702=v10','V703=high'],['V702','V703']),dict(V702='v10',V703='high'))
    def test_bad(self):
        for args in ([],['V702=live'],['V702=high']*2,['V701=v10'],['V702=v10=15']):
            with self.subTest(args=args), self.assertRaises(ValueError):parse(args,['V702'])
