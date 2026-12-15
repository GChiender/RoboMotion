import unittest,sqlite3,tempfile
from pathlib import Path
from s2r_clock import catalog as c

class Archive(unittest.TestCase):
    def test_paths(self):
        self.assertEqual(c.relative('./复验/时钟.csv'),Path('复验/时钟.csv'))
        for p in ['../x','/root','']:
            with self.assertRaises(Exception):c.relative(p)
    def test_columns(self):
        self.assertEqual(c.columns(['a','A','b°','c001','c002','d']),['a','c001','c002','c003','c004','d'])
    def test_reject_duplicate(self):
        with self.assertRaises(Exception):c.columns(['n','n'])
    def test_bad_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); (p/'x').write_text('hello')
            (p/'y').symlink_to(p/'x')
            with self.assertRaises(Exception):c.files(p)
    def test_nanoseconds(self):
        with sqlite3.connect(':memory:') as cx:
            with tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp)/'x.csv';p.write_text('time,结果\n1797070548480009599,\n')
                n,names=c.table(cx,p,'t')
                self.assertEqual(n,1)
                self.assertEqual(names,{'time':'time','c001':'结果'})
                self.assertEqual(cx.execute('select * from t').fetchone(),(1797070548480009599,None))
