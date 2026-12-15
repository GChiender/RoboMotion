import unittest, tempfile, csv
from pathlib import Path
import numpy as np
from s2r_continuum.runclock_audit import parse,first_expiry,exposure_slice
from s2r_continuum.runclock_external import FIELDS
from s2r_continuum.runclock import MS
class Clock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.r=parse(None)
    def test_last_pair_is_not_recycled(self):
        rows=np.array([(7,-5*MS,0,32*MS,113*MS,0),(8,61*MS,66*MS,91*MS,177*MS,0)])
        self.assertEqual(first_expiry(rows),300)
    def test_exact_control_edge(self):
        self.assertEqual(first_expiry([(7,-5*MS,0,32*MS,140*MS,0)]),240)
        self.assertEqual(first_expiry([(7,-5*MS,0,32*MS,140*MS+1,0)]),140)
    def test_shift(self):
        w,t=exposure_slice(self.r,412200)
        self.assertEqual(first_expiry(self.r),539460)
        self.assertEqual(first_expiry(np.vstack([w,t])),124060)
        self.assertEqual(t[0,4]+415400*MS,415535260966)
    def test_empty_late(self):
        with self.assertRaises(ValueError):exposure_slice(self.r,540060)
    def test_external(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'c.csv'
            def write(rows):
                with p.open('w') as f:
                    writer=csv.writer(f)
                    writer.writerow(FIELDS)
                    writer.writerows(rows)
            write(self.r)
            self.assertEqual(parse(p),self.r)
            write(self.r[:-1])
            with self.assertRaises(ValueError):parse(p)
            changed=list(self.r)
            a,b,c,q,k,z=changed[1]
            changed[1]=(a,b,c,q,changed[0][4]+19*MS,z)
            write(changed)
            with self.assertRaises(ValueError):parse(p)
            changed[1]=(a,b+1,c,q,k,z)
            write(changed)
            with self.assertRaises(ValueError):parse(p)
