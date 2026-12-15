import hashlib, tempfile, unittest
from pathlib import Path
from s2r_horizon import portable as p

class Sealed(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.f=self.root/'input'
        self.f.write_bytes(b'test')
        self.item=dict(path='input',sha256=hashlib.sha256(b'test').hexdigest(),bytes=4)

    def test_positive(self):
        self.assertEqual(p.verify_tree(self.root,[self.item]),[self.f])
    def test_syntax(self):
        for x in ('../x','/x','','x/../y','a//b','./x','C:\\x','x\\b'):
            with self.subTest(x=x),self.assertRaises(ValueError):p.relative(x)
    def test_alias(self):
        (self.root/'alias').symlink_to(self.f)
        with self.assertRaises(ValueError):p.check_file(self.root,dict(self.item,path='alias'))
    def test_alias_dir(self):
        (self.root/'alias').symlink_to(self.root,target_is_directory=True)
        with self.assertRaises(ValueError):p.check_file(self.root,dict(self.item,path='alias/input'))
    def test_changed(self):
        self.f.write_bytes(b'five')
        with self.assertRaises(ValueError):p.check_file(self.root,self.item)
    def test_size(self):
        with self.assertRaises(ValueError):p.check_file(self.root,dict(self.item,bytes=1))
    def test_collision(self):
        with self.assertRaises(ValueError):p.verify_tree(self.root,[self.item,self.item])
    def test_missing(self):
        with self.assertRaises(ValueError):p.verify_tree(self.root,[dict(self.item,path='unknown')])
    def test_extra(self):
        (self.root/'other').touch()
        with self.assertRaises(ValueError):p.verify_tree(self.root,[self.item])
    def test_empty(self):
        with self.assertRaises(ValueError):p.verify_tree(self.root,[])
    def test_no_credentials(self):
        self.assertTrue(p.safe_text(b'print(42)'))
        self.assertTrue(p.safe_text(b"token=footprint(t)"))
        self.assertTrue(p.safe_text(b"if x==token:\n  return cached"))
        for bad in (b'pass'+b'word=hunter', b'TO'+b'KEN = "example"',b'Bearer '+b'a'*20,b'-----BEGIN RSA '+b'PRIVATE KEY-----'):
            with self.subTest(value=len(bad)):self.assertFalse(p.safe_text(bad))
    def test_receipt(self):
        ref='a'*64
        r=dict(offline=True,mode='hybrid',site='P101',arm='base',same_trace=True,status='完成',summary=dict(trace=ref,home_mm=35.96,invalid_steps=0,invalid_restarts=0,steps=20,tasks=20,signed=3,strict=1,reason='complete'))
        self.assertTrue(p.accepted(r,ref))
        for k,v in dict(arm='policy',site='P06',mode='gpt',same_trace=False,offline=False).items():
            with self.subTest(k=k):self.assertFalse(p.accepted(dict(r,**{k:v}),ref))
        for k,v in dict(trace='b'*64,signed=2,steps=19,tasks=21,strict=0,reason='declined').items():
            with self.subTest(k=k):self.assertFalse(p.accepted(dict(r,summary=dict(r['summary'],**{k:v})),ref))

class FullReceipt(unittest.TestCase):
    def test_complete_return_requires_receipt(self):
        r=dict(offline=True,mode='hybrid',site='P101',arm='base',same_trace=True,status='完成',summary=dict(trace=p.EXPECTED,steps=20,tasks=20,signed=3,strict=1,reason='complete',home_mm=120,invalid_restarts=1,invalid_steps=0))
        self.assertFalse(p.accepted(r,p.EXPECTED))

    def test_archive_invariants(self):
        import tarfile
        dest=Path(__file__).resolve().parent/'frozen'
        meta=p.pinned(dest,Path('inputs.json'),p.INPUTS)
        self.assertEqual(len(meta['rows']),258)
        self.assertEqual(meta['by_kind']['simulation'],33)
        self.assertEqual(meta['by_kind']['master'],1)
        tar=dest/'supplement.tar'
        self.assertEqual(meta['supplement_sha256'],p.sha(tar))
        with tarfile.open(tar,'r:') as archive:
            entries=archive.getmembers()
            self.assertEqual(len(entries),224)
            self.assertTrue(all(r.isfile() and r.size<p.LIMIT and 'site-packages' not in r.name and not r.name.endswith('.npz') for r in entries))
            self.assertEqual(sum(r.name.endswith('.urdf') for r in entries),1)
            self.assertEqual(sum(r.name.endswith('.onnx') for r in entries),2)
    def test_pinned_invalid_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            p.write(Path(tmp)/'items',dict(arbitrary=True))
            with self.assertRaises(ValueError):p.pinned(Path(tmp),Path('items'),p.INPUTS)
