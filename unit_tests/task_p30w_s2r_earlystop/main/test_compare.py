import unittest
from pathlib import Path
import tempfile
import numpy as np
from s2r_earlystop import compare as cmp

class TestPrefix(unittest.TestCase):
    def test_duplicate(self):
        r=dict(batch='once_early_direct',site='V910',kind='avoid_right')
        with self.assertRaises(ValueError):cmp.at([r,r])
    def test_history_or_route(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            def run(tag,step):
                f=p/tag/'trace.npz';f.parent.mkdir()
                a=np.zeros((220,3));a[step,1]=1
                np.savez(f,**{k:a for k in ('requested','command','plant','mit','observations')},
                         warm=[2],columns=['test'],axis=[4])
                cmp.write(f.with_name('review.json'),dict(events=[]))
                return dict(source=tag+'/trace.npz',trace=cmp.sha(f),route='test',appearance_ms='51',
                    resume_ms='4600',review_ms='8800',local_span_ms='8000')
            a=run('A',168);b=run('B',130)
            self.assertEqual(cmp.align(p,a,b)['first_cmd_diff_ms'],2600)
            with self.assertRaises(ValueError):cmp.align(p,a,run('C',129))
            with self.assertRaises(ValueError):cmp.align(p,a,dict(b,route='other'))
            with self.assertRaises(ValueError):cmp.align(p,a,dict(b,trace='wrong'))
