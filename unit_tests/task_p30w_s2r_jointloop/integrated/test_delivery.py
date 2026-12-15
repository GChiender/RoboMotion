import unittest
from s2r_jointloop import catalog


class Delivery(unittest.TestCase):
    def test_link(self):
        r=dict(fault='',person=0)
        self.assertEqual(catalog.validity(r,False),dict(strict_links=0,valid=0))
        self.assertEqual(catalog.validity(r,True),dict(strict_links=1,valid=1))
        self.assertEqual(catalog.validity(dict(r,fault='age'),True),dict(strict_links=1,valid=0))
