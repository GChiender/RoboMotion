import unittest
import numpy as np
from s2r_endtour.motion_settle import select,settings
class Settle(unittest.TestCase):
    def test_select_nonmonotone(self):
        z=np.arange(16)*100.
        z[3]=500.
        self.assertEqual(select(z,501.),3)
        self.assertEqual(select(z,999.),10)

    def test_cap(self):
        self.assertEqual(select(np.arange(16.),200.),15)
        self.assertEqual(select(np.arange(16.),-100.),0)
        for x in (np.arange(14.),np.arange(16.)-1,np.full(16,np.nan)):
            with self.assertRaises(ValueError):select(x,50.)
        with self.assertRaises(ValueError):select(np.arange(16.),float('nan'))

    def test_split(self):
        conf=settings(-.003,-.11,.02)
        self.assertEqual(conf['base'],(0.,0.))
        self.assertEqual(conf['carry'],(-.003,-.11))
        self.assertEqual(conf['gap'],(-.003,0.))
        self.assertEqual(conf['coupled'],(-.003,.02))
        self.assertEqual(conf['speed'],(0.,-.11))
        self.assertEqual(conf['depth2'],(-.002,0.))
        self.assertEqual(conf['depth5'],(-.005,0.))
        with self.assertRaises(ValueError):settings(.1,np.nan,.2)
