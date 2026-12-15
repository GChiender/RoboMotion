from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import unittest
from s2r_refuge import view


class Report(unittest.TestCase):
    def test_encoding(self):
        self.assertEqual(view.mm('1.2346'),1235)
        self.assertIsNone(view.mm(''))
        for val in ('inf','-inf','nan'):
            with self.assertRaises(ValueError):
                view.mm(val)

    def test_safety(self):
        report=view.html({'map':'</script><script>bad()'})
        self.assertNotIn('<script>bad()',report)
        for link in ('http:', 'https:', 'file:', 'fetch('):
            self.assertNotIn(link,report)
        self.assertIn("connect-src 'none'",report)

    def test_sequence(self):
        row=dict(x='1',y='2',heading='0',person_x='',person_y='',speed='.12',
                 graph='1',enabled='1',stopped='0',range_received='0',early_alarm='0',rgb='1',
                 inside_ms='1.5',overlap_ms='1.5',graph_overlap_ms='1.5',t='0')
        sample=view.tick(row,0)
        self.assertEqual(sample[:6],[1000,2000,0,None,None,120])
        self.assertEqual(sample[6],1+2+16+32+64+128)
        for k,v in (('t','20'),('person_x','1.2'),('enabled','2'),('overlap_ms','2')):
            with self.assertRaises(ValueError):
                view.tick({**row,k:v},0)

    def test_traversal(self):
        with self.assertRaises(ValueError):
            view.full(Path.cwd(),dict(source='../bad'),[],None)

    def test_trajectory(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            dest=root/'巡检/direct_clear/R501_sr9_flat_clean/trace.npz'
            dest.parent.mkdir(parents=True)
            pos=np.tile([1.,2.],(41,1))
            pos[-1]=[1.,2.55]
            np.savez(dest,plant=pos)
            row=dict(site='R501',kind='direct_clear',source=str(dest.relative_to(root)),
                     trace=sha256(dest.read_bytes()).hexdigest(),primary_steps=41)
            seq=[[1000,2000]]*7
            route=view.full(root,row,seq,[8,8])
            self.assertEqual(route[-1],[1000,2550])
            for test,bad in (({**row,'trace':'xxx'},seq),(row,[*seq,[123,456]])):
                with self.assertRaises(ValueError):
                    view.full(root,test,bad,[8,8])

    def test_shape(self):
        for item in ('N411','R500','R533'):
            with self.assertRaises(ValueError):
                view.key(dict(site=item,kind='direct_clear'))
        self.assertEqual(view.key(dict(site='R502',kind='avoid_left')),('R502','avoid_left'))
