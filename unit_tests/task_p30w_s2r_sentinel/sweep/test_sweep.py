import tempfile,unittest
from pathlib import Path
from s2r_sentinel import breadth,casebook

class Order(unittest.TestCase):
    def test_first(self):
        rows=[dict(family=f,site=s) for f,s in [('d','a'),('d','c'),('a','b')]]
        self.assertEqual(breadth.pick(rows),[rows[0],rows[2]])
    def test_path(self):
        for v in ['a/../x','../x','/bad','a//b','a/./b','a/','',r'x\a']:
            self.assertRaises(ValueError,casebook.relative,v)
        self.assertEqual(casebook.relative('F01/F01-link.json.gz'),Path('F01/F01-link.json.gz'))
    def test_conflict(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            self.assertRaises(FileExistsError,casebook.recover,root/'missing',root,'0'*64)
    def test_bad_digest(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            f=root/'payload'
            f.write_text('data')
            self.assertRaises(ValueError,casebook.recover,f,root/'out','0'*64)
            self.assertFalse((root/'out').exists())
