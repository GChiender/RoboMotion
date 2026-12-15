from s2r_headstart.source import release
import unittest
class Source(unittest.TestCase):
    def test_front(self):
        self.assertEqual(release(100,(20,10),(100,55),(None,49)),(100,59))
    def test_prior(self):
        self.assertEqual(release(120,(20,10),(100,55),(79,None)),(120,75))
    def test_later(self):
        self.assertEqual(release(100,(20,10),(100,55),(82,102)),(102,112))
    def test_equal(self):
        self.assertEqual(release(100,(20,10),(100,100),(None,None)),(100,100))
    def test_invalid(self):
        for args in [(-1,(2,3),(4,5),(None,None)),(12,(2,3),(4,1),(None,None)),(5,(2,),(4,5),(None,None)),
                     (10,(2,3),(4,5),(-1,None)),(10,(2,3),(4,5),(True,None))]:
            with self.assertRaises(ValueError):release(*args)
