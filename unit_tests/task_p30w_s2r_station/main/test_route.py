from copy import deepcopy
from unittest import TestCase
from math import dist
from s2r_foresight.run import bank
from s2r_station.rooms import extend,geom
class Route(TestCase):
    def test_reference(self):
        b=bank()
        for s in ('J504','J506'):
            m=b['maps'][s];c=b['closures'][s];old=deepcopy(c)
            n=extend(m,c)
            self.assertEqual(old,c)
            self.assertEqual(n['legs'][2][-2],[16.4,8.4])
            n['legs'][2][-2]=c['legs'][2][-2]
            self.assertEqual(n,c)
    def test_invalid(self):
        b=bank();c=b['closures']['J506']
        c['legs'][2][-2]=c['legs'][2][-1]
        with self.assertRaises(ValueError):extend(b['maps']['J506'],c)
    def test_last_segment_must_stay_clear(self):
        b=bank();m=b['maps']['J506'];m['boxes'].append([17.1,8.2,17.6,8.6,1.6])
        with self.assertRaises(ValueError):extend(m,b['closures']['J506'])
    def test_invalid_destination(self):
        b=bank();c=b['closures']['J504'];c['legs'][2][-1]=[12.,8.]
        with self.assertRaises(ValueError):extend(b['maps']['J504'],c)
