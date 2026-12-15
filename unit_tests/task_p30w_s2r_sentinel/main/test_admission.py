from unittest import TestCase
from s2r_sentinel import admission as a

class Review(TestCase):
    def test_nominal(self):
        self.assertEqual(a.assess(True,True,'wide',True,True,True,True),'OFFLINE_ONLY')
    def test_unknown(self):
        for mode in ('native','screen','',None):
            self.assertNotEqual(a.assess(True,True,mode,True,True,True,True),'OFFLINE_ONLY')
    def test_missing(self):
        for i in (0,1,3,4,5,6):
            for v in (0,None,'OK'):
                args=[True,True,'wide',True,True,True,True]
                args[i]=v
                self.assertNotEqual(a.assess(*args),'OFFLINE_ONLY')
    def test_mixed_sites(self):
        rows=[dict(site='N414',side=side,lead_ms=n,accepted=1,kind=side+str(n),sensor='wide') for side in ('plus','minus') for n in a.LAGS]
        rows.append(dict(site='N414',side='clear',lead_ms=0,accepted=1,kind='clear',sensor='wide'))
        self.assertTrue(a.complete(rows))
        self.assertFalse(a.complete(rows[:-1]))
        self.assertFalse(a.complete(rows+[rows[0]]))
        self.assertFalse(a.complete(rows[:-1]+[dict(rows[-1],site='N413')]))
        self.assertFalse(a.complete(rows[:-1]+[dict(rows[-1],accepted=0)]))
    def test_digest(self):
        import tempfile
        from pathlib import Path
        from hashlib import sha256
        with tempfile.TemporaryDirectory() as d:
            pins={}
            for k in ('路线','调度','任务'):
                p=Path(d)/(k+'.csv')
                p.write_text('site\nN411\n')
                pins[k]=sha256(p.read_bytes()).hexdigest()
            self.assertEqual(len(a.read_verified(Path(d),pins)),3)
            p.write_text('site\nN412\n')
            self.assertRaises(ValueError,a.read_verified,Path(d),pins)
    def test_unknown_site(self):
        self.assertEqual(a.review({'路线':[]},'N999','wide',True),'unverified')
