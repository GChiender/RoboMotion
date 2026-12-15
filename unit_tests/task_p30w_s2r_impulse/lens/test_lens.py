import csv,unittest
from pathlib import Path
from s2r_impulse.lens import offset,collect

def table(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
class Lens(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h=Path(__file__).resolve().parent
        cls.a=table(h.parent/'sight/正式/同帧.csv')
        cls.b=table(h/'正式/帧索引.csv')
        cls.c=table(h.parent/'main/整段/双摄.csv')
    def test_ns(self):
        self.assertEqual(offset('1797045558568422105','1797045558568422107'),-.000002)
    def test_pairs(self):
        x=collect(self.a,self.b,self.c)
        self.assertEqual(len(x),12)
        self.assertEqual(sum(len(q['rows']) for q in x),963)
        self.assertEqual(sum(len(q['metrics']) for q in x),36)
    def test_hash(self):
        bad=[dict(self.b[0],sha256='bad'),*self.b[1:]]
        with self.assertRaises(ValueError):collect(self.a,bad,self.c)
    def test_drop(self):
        with self.assertRaises(ValueError):collect(self.a[:-1],self.b,self.c)
    def test_dup(self):
        with self.assertRaises(ValueError):collect(self.a,self.b,self.c+self.c[:1])
    def test_nonfinite(self):
        with self.assertRaises(ValueError):collect([dict(self.a[0],image_x='nan'),*self.a[1:]],self.b,self.c)
    def test_denominator(self):
        with self.assertRaises(ValueError):collect(self.a,self.b,[dict(self.c[0],n='8'),*self.c[1:]])
    def test_moved(self):
        with self.assertRaises(ValueError):collect(self.a,[dict(self.b[0],board_ns='0'),*self.b[1:]],self.c)
