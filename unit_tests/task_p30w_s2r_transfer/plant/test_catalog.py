from s2r_transfer import catalog
import unittest
class Catalog(unittest.TestCase):
    def test_axes(self):
        self.assertTrue(callable(getattr(catalog,'join',None)))
        a=[dict(segment='C79',model='lag6',phase='release',joint=j) for j in ('FR','RL')]
        b=[dict(a[1],sim_ms=''),dict(a[0],sim_ms='8')]
        self.assertEqual([x['sim_ms'] for x in catalog.join(a,b)],['8',''])
        for broken in (b[:1],b+b,a+a):
            with self.assertRaises(ValueError):catalog.join(a,broken)
