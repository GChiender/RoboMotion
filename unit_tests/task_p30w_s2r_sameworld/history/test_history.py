from s2r_sameworld.history import observe
import unittest,hashlib

class Observer(unittest.TestCase):
    def test_preserve_details(self):
        x={}
        r=observe(({'q':1},{'id':77}),x)
        self.assertEqual(r,hashlib.sha256(b'[{"q":1},{"id":77}]').hexdigest())
        self.assertEqual(x,{r:'[{"q":1},{"id":77}]'})
    def test_skip_summary(self):
        x={}
        observe({'ego_valid':True},x)
        self.assertFalse(x)
    def test_corruption(self):
        x={}
        r=observe(([5],2),x)
        x[r]='bad'
        with self.assertRaises(ValueError):observe(([5],2),x)
