import unittest
from s2r_impact.objects import Registry
class RegistryChecks(unittest.TestCase):
    def setUp(self):
        self.r=Registry()
        self.h='a'*64
        self.p='2026-12-12/运控/batch/仿真/Épreuve'
        self.r.put(1,self.p,self.h,1)
    def test_identical(self):
        self.assertFalse(self.r.put(2,self.p,self.h,1))
    def test_duplicate(self):
        with self.assertRaises(ValueError):self.r.put(1,self.p,self.h,1)
    def test_size(self):
        with self.assertRaises(ValueError):self.r.put(2,self.p,self.h,2)
    def test_hash(self):
        with self.assertRaises(ValueError):self.r.put(2,self.p,'b'*64,1)
    def test_alias(self):
        with self.assertRaises(ValueError):self.r.put(2,self.p.lower(),self.h,1)
    def test_unicode(self):
        with self.assertRaises(ValueError):self.r.put(2,self.p.replace('É','E\u0301'),self.h,1)
    def test_other_file(self):
        self.assertTrue(self.r.put(2,self.p+'2',self.h,1))
    def test_new_directory(self):
        with self.assertRaises(ValueError):self.r.put(2,self.p+'/a',self.h,1)
    def test_file_instead_of_dir(self):
        with self.assertRaises(ValueError):self.r.put(2,self.p.rsplit('/',1)[0],self.h,1)
    def test_bad_digest(self):
        with self.assertRaises(ValueError):self.r.put(2,self.p+'2','x'*64,1)
    def test_traversal(self):
        with self.assertRaises(ValueError):self.r.put(2,self.p+'/../b',self.h,1)
