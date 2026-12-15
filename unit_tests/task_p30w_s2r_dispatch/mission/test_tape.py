from s2r_dispatch.tape import cut
from unittest import TestCase

class Slice(TestCase):
    rows=[dict(ready_ns=100+i*10,seq=i) for i in range(3)]
    def test_keep_present(self):
        rows,f=cut(self.rows,[(109,'prior'),(110,'now'),(111,'after')],1)
        self.assertEqual(rows,self.rows[1:])
        self.assertEqual(f,[(110,'now'),(111,'after')])
    def test_missing(self):
        with self.assertRaises(ValueError):cut(self.rows,[],-1)
        with self.assertRaises(ValueError):cut(self.rows,[],3)
        with self.assertRaises(ValueError):cut(self.rows[::-1],[],0)
