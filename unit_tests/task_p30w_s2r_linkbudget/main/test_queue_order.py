from unittest import TestCase
from s2r_linkbudget.queue_order import request, qualify
class Orders(TestCase):
    def setUp(self):
        self.allowed=['V702','V703']
    def test_empty(self):
        with self.assertRaises(ValueError):request([],self.allowed)
    def test_normal(self):self.assertEqual(request(['V703=late','V702=budget'],self.allowed),{'V703':'late','V702':'budget'})
    def test_duplicate(self):
        with self.assertRaises(ValueError):request(['V702=native','V702=late'],self.allowed)
    def test_unlisted(self):
        for r in ('V701=budget','V702=real','V702','V702=budget=late',''):
            with self.assertRaises(ValueError):request([r],self.allowed)
    def test_score(self):
        base=dict(site='V702',qualified='1',complete='1',reason='complete',first_unknown_ms='',restarts='1',fault_ms='')
        stops=[dict(site='V702',station=str(i+1),within='1') for i in range(3)]
        for key in ('site','qualified','complete','reason','first_unknown_ms','restarts','fault_ms'):
            self.assertFalse(qualify('V702',dict(base,**{key:'x'}),stops))
        self.assertTrue(qualify('V702',base,stops))
        self.assertFalse(qualify('V702',base,stops[::-1]))
        stops[0]['within']='0'
        self.assertFalse(qualify('V702',base,stops))
