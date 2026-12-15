import unittest
from s2r_rate.receipts import confirmed
class Receipt(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(slot=1,captured=120,decision=120,reason='pending',allow=False,action='abc')]
        self.photos=[dict(station=1,ms=120,action_id='abc')]
    def test_end(self):
        self.assertEqual(confirmed(self.rows,self.photos,[],[],200),0)
    def test_reject(self):
        for rest in [([],[],None),([],[],100),([1],[],200),([],[dict(id='abc')],200)]:
            with self.assertRaises(ValueError):confirmed(self.rows,self.photos,*rest)
    def test_changes(self):
        for change in [dict(slot=2),dict(decision=140),dict(reason='matched'),dict(allow=True),dict(action='def')]:
            with self.assertRaises(ValueError):confirmed([{**self.rows[0],**change}],self.photos,[],[],200)
    def test_prior(self):
        first=dict(slot=1,captured=120,decision=300,reason='matched',allow=True,action='abc')
        self.assertEqual(confirmed([first],self.photos,[{}],[dict(id='abc')],None),1)
