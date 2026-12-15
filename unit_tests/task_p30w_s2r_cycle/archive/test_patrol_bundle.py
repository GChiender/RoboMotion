from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'Tools/p30w_archive'))
import patrol_bundle as p


class PatrolBundle(unittest.TestCase):
    def test_A_allowlist(self):
        for rel in ('调度验证_v1/P15/P15-camera.json.gz', '全身验证/P03.xml',
                    '全身调度_v3/P05-2.png', '新图复验/v5/P32.npz', '巡检索引.sqlite3'):
            self.assertTrue(p.eligible(rel), rel)
        for rel in ('../全身验证/P03.xml', '/homes/a.json', '全身调度_v1/P01.json',
                    '新图复验/v5/P17.npz', '全身调度_v3/secret.json', '调度验证_v1/P15/P16-cross.json.gz',
                    '验收证据/源码索引.json', '调度验证_v1/inputs.json', '全身调度_v3/P05-2.png.py',
                    '巡检交互回放.html', '验收证据/本轮程序与测试.tar.gz'):
            self.assertFalse(p.eligible(rel), rel)

    def test_B_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, dst = root / 'source', root / 'target'
            src.write_bytes(b'first')
            sha = p.ar.checksum(src)
            p.copy_once(src, dst, sha)
            self.assertTrue(dst.is_file())
            inode = dst.stat().st_ino
            p.copy_once(src, dst, sha)
            self.assertEqual(dst.stat().st_ino, inode)
            src.write_bytes(b'second')
            with self.assertRaises(ValueError):
                p.copy_once(src, dst, p.ar.checksum(src))
            self.assertEqual(dst.read_bytes(), b'first')
            link = root / 'link'
            link.symlink_to(src)
            with self.assertRaises(ValueError):
                p.copy_once(src, link, p.ar.checksum(src))
            with self.assertRaises(ValueError):
                p.copy_once(src, root / 'failed', sha)
            self.assertFalse((root / 'failed').exists())

    def test_C_namespace(self):
        from unittest.mock import patch
        self.assertTrue(p.key('全身调度_v3/P05-2.png').startswith('2026-12-12/图像/巡检30_20261212_01/'))
        self.assertTrue(p.key('全身验证/P03.xml').endswith('P03.xml.txt'))
        for bad in ('../a/b.txt', '/homes/anonymous', '全身验证/../P03.xml', '全身验证/P03.py'):
            with self.assertRaises(ValueError):
                p.key(bad)
        with patch.object(p.nas, 'ROOT', '/homes'):
            with self.assertRaises(ValueError):
                p.key('巡检索引.sqlite3')

    def test_C_check_content(self):
        import gzip
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel, data in (('P03.xml', b'<mujoco><include file="file"/></mujoco>'),
                              ('P03.json.gz', gzip.compress(b'{"token":"blocked"}')),
                              ('P03.json', b'{"path":"/home/operator/private"}')):
                file = root / rel
                file.write_bytes(data)
                with self.assertRaises(ValueError):
                    p.inspect(file)

    def test_D_database(self):
        import sqlite3
        with sqlite3.connect(':memory:') as db:
            db.execute('create table sessions(mission,digest,state,open)')
            db.execute('create table events(mission,event,digest,answer)')
            db.execute("insert into sessions values('P01','digest','{}',0)")
            data = p.export_db(db, False)
            self.assertEqual(data['sessions'], [['P01','digest','{}',0]])
            self.assertEqual(p.roundtrip(data, False), {'sessions':1, 'events':0})
            data['extra'] = []
            with self.assertRaises(ValueError):
                p.roundtrip(data, False)

    def test_E_pin(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'SHA256SUMS'
            path.write_text('a' * 64 + '  巡检索引.sqlite3\n')
            with self.assertRaises(ValueError):
                p.inventory(path)

    def test_E_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'a').touch()
            for targets in (set(), {'a','b'}):
                with self.assertRaises(ValueError):
                    p.coverage(root, targets)

    def test_F_persistent_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / 'index.sqlite3'
            data = {'environments': [['P01', 'room', 'F', 'map.json', 'map.xml']],
                    'runs': [], 'inspections': []}
            p.rebuild(data, True, file)
            self.assertTrue(file.is_file())
            self.assertEqual(p.read_db(file, True), data)
            import sqlite3
            with sqlite3.connect(file.absolute().as_uri()+'?mode=ro&immutable=1', uri=True) as db:
                self.assertEqual(db.execute('SELECT * FROM review').fetchall(), [])
            data['environments'][0][1] = 'conflict'
            with self.assertRaises(ValueError):
                p.rebuild(data, True, file)
