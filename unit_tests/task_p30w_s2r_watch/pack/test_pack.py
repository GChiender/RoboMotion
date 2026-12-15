import unittest
from s2r_watch import pack_scan as scan
class TestTrace(unittest.TestCase):
    def test_unsafe_source(self):
        self.assertFalse(scan.is_source('Tools/p30w_motion/../outer.py'))
    def test_reject_other_sources(self):
        for name in ('Tools/p30w_motion/../app.py','Tools/p30w_motion/raw.jpeg','Tools/patrol_agent/main.py',
                     'Tools/p30w_motion/page.pyc','unit_tests/other/test.py','/Tools/p30w_motion/test.py'):
            with self.subTest(name=name): self.assertFalse(scan.is_source(name))
    def test_real_sources(self):
        for name in ('Tools/p30w_motion/s2r_blind/observe.py','unit_tests/task_p30w_sim_real/interactive/actor.py'):
            self.assertTrue(scan.is_source(name))
    def test_ignore_queries_and_failed_opens(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            (p/'access.3').write_text('openat(AT_FDCWD, "/etc/missing", O_RDONLY) = -1 ENOENT\n'
                                      'openat(AT_FDCWD, "/etc", O_RDONLY|O_DIRECTORY) = 4\n'
                                      'openat(AT_FDCWD, "/tmp/log", O_WRONLY|O_CREAT) = 4\n'
                                      'openat(AT_FDCWD, "/usr/lib/a", O_RDONLY) = 8\n'
                                      'openat(4, "cpu0/cache", O_RDONLY) = 9\n')
            self.assertEqual(scan.successful(p),[Path('/usr/lib/a')])
    def test_parse_utf8_trace(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            (p/'access.9').write_text(r'openat(AT_FDCWD, "/x/\346\235\277", O_RDONLY) = 3'+'\n')
            self.assertEqual(scan.successful(p),[Path('/x/板')])

from s2r_watch import pack_inventory as inv,pack_replay as replay
from pathlib import Path
from io import BytesIO
from hashlib import sha256
import tempfile

class TestDependencies(unittest.TestCase):
    def test_deny_cameras(self):
        with self.assertRaisesRegex(ValueError,'unapproved'):
            inv.classify(str(scan.SCENE/'视觉/example/video0.mjpg'))
    def test_deny_misc(self):
        with self.assertRaisesRegex(ValueError,'unapproved'):
            inv.classify(str(scan.BOARD/'other.yaml'))
    def test_route(self):
        kind,_,key=inv.classify(str(scan.BASE/'候位/设计.json'))
        self.assertEqual((kind,key),('fixture','视觉/盲口观察01/候位/设计.json'))
    def test_no_hash_only_match(self):
        self.assertEqual(inv.archive_hit('', 'abc', 0,{'old':('k','abc',0)}),'')
    def test_no_wrong_size(self):
        with self.assertRaisesRegex(ValueError,'different'):
            inv.archive_hit('item', 'x', 1, {'item':('k','x',2)})
    def test_no_wrong_hash(self):
        with self.assertRaisesRegex(ValueError,'different'):
            inv.archive_hit('item', 'y', 2, {'item':('k','x',2)})
    def test_origin_and_hash(self):
        self.assertEqual(inv.archive_hit('item', 'x', 2, {'item':('k','x',2)}),'k')

class TestIsolated(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.row=dict(path='a/one',sha256=sha256(b'one').hexdigest(),bytes=3)
    def test_path_escape(self):
        for val in ['/abs','x/../x','./x','x//y','../inner','foo\\bar','foo:bar','a\n']:
            with self.subTest(val=val),self.assertRaisesRegex(ValueError,'invalid'):replay.safe(val)
    def test_unknown_target(self):
        with self.assertRaisesRegex(ValueError,'unexpected'):replay.name_of('here/model.bin')
    def test_archive_key(self):
        self.assertEqual(replay.name_of(replay.PREFIX+'frozen'),Path('.仿真对象/frozen'))
    def test_master_key(self):
        self.assertEqual(replay.name_of(replay.MASTER),Path('全场母源.npz'))
    def test_deposit(self):
        replay.deposit(self.root,BytesIO(b'one'),self.row)
        self.assertEqual((self.root/'a/one').read_bytes(),b'one')
    def test_no_overwrite(self):
        replay.deposit(self.root,BytesIO(b'one'),self.row)
        with self.assertRaises(FileExistsError):
            replay.deposit(self.root,BytesIO(b'two'),self.row)
    def test_changed(self):
        with self.assertRaisesRegex(ValueError,'changed'):
            replay.deposit(self.root,BytesIO(b'two'),self.row)
    def test_alias(self):
        (self.root/'a').symlink_to(self.root)
        with self.assertRaisesRegex(ValueError,'aliased'):
            replay.deposit(self.root,BytesIO(b'one'),self.row)
    def test_wrong_supplement(self):
        (self.root/'local.tar').write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError,'changed supplement'):
            replay.supplement(self.root,self.root,[])
    def test_wrong_receipt(self):
        (self.root/'验收.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'different acceptance'):
            replay.receipt(self.root)
    def test_manifest_tamper(self):
        (self.root/'直接依赖.csv').write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError,'changed dependency'):
            replay.load_inputs(self.root)
