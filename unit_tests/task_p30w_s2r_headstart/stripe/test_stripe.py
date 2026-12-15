from unittest import TestCase
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np
from s2r_headstart.stripe import resize
cv2.setNumThreads(1)

class Resize(TestCase):
    def setUp(self):
        self.x=np.random.default_rng(63).integers(0,256,(720,1280,3),dtype=np.uint8)
        self.x[179:181]=[12,4,173]
        self.ref=cv2.resize(self.x,(576,320),interpolation=cv2.INTER_AREA)
    def test_native(self):
        self.assertTrue(np.array_equal(resize(self.x,1,None),self.ref))
    def test_two(self):
        with ThreadPoolExecutor(max_workers=3) as p:self.assertTrue(np.array_equal(resize(self.x,2,p),self.ref))
    def test_four(self):
        with ThreadPoolExecutor(max_workers=3) as p:self.assertTrue(np.array_equal(resize(self.x,4,p),self.ref))
    def test_bad_size(self):
        with self.assertRaises(ValueError):resize(self.x[1:],2,None)
    def test_wrong_divisor(self):
        with self.assertRaises(ValueError):resize(self.x,3,None)

from s2r_headstart.stripe_pair import work

class Pool(TestCase):
    def setUp(self):
        self.seq=[np.full((720,1280,3),i,dtype=np.uint8) for i in (61,17)]

    def test_both(self):
        with ThreadPoolExecutor(2) as p,ThreadPoolExecutor(1) as workers:
            t,z=work(self.seq,p,2,workers)
            self.assertGreater(t,0)
            self.assertEqual([int(im[0,0,0]) for im in z],[61,17])
    def test_unshared(self):
        with ThreadPoolExecutor(1) as p:
            with self.assertRaises(ValueError):work(self.seq,p,2,p)
    def test_missing(self):
        with self.assertRaises(ValueError):work([],None,1,None)

from s2r_headstart.stripe_results import gains,check

class Gate(TestCase):
    def test_abba(self):
        self.assertEqual(gains([1,2,2,1],[8,3,5,10],2),5)
    def test_baab(self):
        self.assertEqual(gains([4,1,1,4],[3,8,10,5],4),5)
    def test_order(self):
        with self.assertRaises(ValueError):gains([1,1,2,2],[1]*4,2)
    def test_incomplete(self):
        with self.assertRaises(ValueError):gains([1,2,2],[1]*3,2)
    def test_different(self):
        with self.assertRaises(ValueError):check('a'*64,'b'*64,0)
    def test_mismatch(self):
        with self.assertRaises(ValueError):check('a'*64,'a'*64,1)
    def test_exact(self):
        self.assertTrue(check('a'*64,'a'*64,0))
