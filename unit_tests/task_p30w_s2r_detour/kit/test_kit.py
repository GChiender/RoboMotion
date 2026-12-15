import unittest
from s2r_detour import kit_freeze as freeze
class Packing(unittest.TestCase):
    def test_exclude_local_installation_source(self):
        self.assertFalse(freeze.retain('demo-1.dist-info/direct_url.json'))
    def test_exclude_symlink_escapes(self):
        for n in ['../app','a/../../bin','/abs','win\\path','a//b','x/./e']:
            with self.subTest(n=n):self.assertFalse(freeze.retain(n))
    def test_exclude_caches(self):
        for n in ['demo/__pycache__/data.py','demo/C.pyc','d.dist-info/RECORD','d.dist-info/INSTALLER','d.dist-info/REQUESTED']:
            with self.subTest(n=n):self.assertFalse(freeze.retain(n))
    def test_source(self):
        self.assertTrue(freeze.retain('demo/package.py'))
    def test_dist(self):
        self.assertTrue(freeze.retain('demo-2.dist-info/WHEEL'))
    def test_changed_record(self):
        with self.assertRaisesRegex(ValueError,'RECORD'):
            freeze.checked_bytes(b'a','sha256=boo')
    def test_exact_record(self):
        self.assertEqual(freeze.checked_bytes(b'abc','sha256=ungWv48Bz-pBQUDeXa4iI7ADYaOWF3qctBD_YfIAFa0'),b'abc')

import tempfile,sys,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(freeze.__file__).parent))
import kit_seed as seed, kit_trial as trial,kit_build as build

class Seed(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.temp=Path(d.name)

    def test_valid_header(self):
        raw=b'#!/xyz/bin/python'
        self.assertEqual(seed.rebase(raw,'/xyz','text'),b'#!/opt/p30/bin/python')

    def test_noarch(self):
        self.assertEqual(str(seed.item_name('site-packages/data',True)),'lib/python3.11/site-packages/data')

    def test_arch(self):
        self.assertEqual(str(seed.item_name('site-packages/data',False)),'site-packages/data')

    def test_tar_escape(self):
        for s in ['../x','/lib/test','f/../x','./name','a//b']:
            with self.subTest(s=s),self.assertRaises(ValueError):
                seed.item_name(s,False)

    def test_binary(self):
        data=b'1234longer-path/x\0tail'
        out=seed.rebase(data,'longer-path','binary')
        self.assertEqual(out,b'1234/opt/p30/x\0\0\0\0tail')
        self.assertEqual(len(out),len(data))

    def test_binary_long(self):
        with self.assertRaises(ValueError):seed.rebase(b'x\0','x','binary')

    def test_malformed(self):
        with self.assertRaises(ValueError):seed.unpack(b'not an archive')

    def test_hash_mismatch(self):
        f=self.temp/'file'
        f.write_bytes(b'demo')
        with self.assertRaisesRegex(ValueError,'mismatch'):
            seed.pinned(f,'0'*64)

    def test_reject_symlink(self):
        f=self.temp/'file'
        f.write_bytes(b'demo')
        obj=self.temp/'alias'
        obj.symlink_to(f)
        with self.assertRaisesRegex(ValueError,'mismatch'):
            seed.pinned(obj,build.sha(f))

    def test_unexpected_file(self):
        with self.assertRaises(ValueError):
            trial.safe('t/../a')

    def test_stage_no_replace(self):
        f=self.temp/'tree'
        f.mkdir()
        with self.assertRaises(FileExistsError):
            trial.recover(self.temp,f)

    def test_namespace(self):
        cmd=trial.clean(self.temp,self.temp,self.temp)
        self.assertIn('--unshare-all',cmd)
        self.assertIn('--clearenv',cmd)
        self.assertIn('/opt/p30/bin/python',cmd)
        self.assertTrue(all('miniconda3' not in arg and '.venv' not in arg for arg in cmd))

    def test_repack_repeatable(self):
        items={'d/z.py':b'b','d/a.py':b'a'}
        out1=self.temp/'first.whl'
        out2=self.temp/'second.whl'
        freeze.rebuild(items,'d.dist-info',out1)
        freeze.rebuild(dict(reversed(list(items.items()))),'d.dist-info',out2)
        self.assertEqual(build.sha(out1),build.sha(out2))
        self.assertEqual(freeze.choose(items,[out1]),out1)

    def test_extra_file_rejected(self):
        dest=self.temp/'extra.whl'
        freeze.rebuild({'d.py':b'test','extra.py':b'unexpected'},'d.dist-info',dest)
        self.assertIsNone(freeze.choose({'d.py':b'test'},[dest]))

    def test_changed_cache_rejected(self):
        dest=self.temp/'changed.whl'
        freeze.rebuild({'d.py':b'bad'},'d.dist-info',dest)
        self.assertIsNone(freeze.choose({'d.py':b'expected'},[dest]))

    def test_hidden_index_rejected(self):
        dest=self.temp/'leak.whl'
        freeze.rebuild({'d.py':b'good','d.dist-info/direct_url.json':b'{}'},'d.dist-info',dest)
        self.assertIsNone(freeze.choose({'d.py':b'good'},[dest]))

    def test_traversal_cache_rejected(self):
        dest=self.temp/'outside.whl'
        freeze.rebuild({'d.py':b'good','../outside':b'test'},'d.dist-info',dest)
        self.assertIsNone(freeze.choose({'d.py':b'good'},[dest]))

    def test_upstream_cache_name_is_not_a_pin(self):
        dest=self.temp/'unauthenticated.whl'
        freeze.rebuild({'d.py':b'good','numpy/distutils/__pycache__/conv_template.cpython-311.pyc':b'pretend'},'d.dist-info',dest)
        self.assertIsNone(freeze.choose({'d.py':b'good'},[dest]))
