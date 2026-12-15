import struct
import unittest
import numpy as np
from s2r_driveclock import spec
from s2r_transfer.sessions import NAMES, SCHEMA


class Protocol(unittest.TestCase):
    def wire(self,names):
        b=struct.pack('<4sBBHQbqB',b'LOCD',1,0,0,SCHEMA['target'],1,101,16)
        b+=b''.join(struct.pack('<I',len(n))+n.encode() for n in names)
        return b+struct.pack('<96d16h',*range(112))

    def test_permute(self):
        t,x=spec.wheels(self.wire(NAMES[::-1]),'target')
        self.assertEqual(t,101)
        np.testing.assert_array_equal(x[:,1],[28,24,20,16])

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            spec.wheels(self.wire([NAMES[1]]+NAMES[1:]),'target')

    def test_causal(self):
        np.testing.assert_array_equal(spec.prior(np.array([10,12,5000000]),np.array([9,10,11,13,4000013])),[-1,0,0,1,-1])

    def test_reverse_clock(self):
        with self.assertRaises(ValueError):
            spec.prior(np.array([12,10]),np.array([13]))

    def test_unclipped(self):
        u=np.array([[5,17,1,0,5,60],[2,-4,1,3,3,60]])
        x=np.array([[1,2,0],[1,1,0]])
        np.testing.assert_allclose(spec.drive(u,x),[76,-11])

    def test_lattice(self):
        self.assertEqual(spec.lattice(np.array([[25,130,100],[50,-130,-100]])/65536),0)
        self.assertEqual(spec.lattice(np.array([[25,130,100]])/65535),1)

class CheckModel(unittest.TestCase):
    def test_saturation(self):
        rows=spec.simulation()
        self.assertEqual([r['name'][:2] for r in rows],['FL','FR','RL','RR'])
        np.testing.assert_allclose([r['tau_Nm'] for r in rows],[60,-60,7,-4.5])
        np.testing.assert_allclose([r['gear'] for r in rows],[1]*4)
        np.testing.assert_allclose([r['delay_steps'] for r in rows],[0]*4)
