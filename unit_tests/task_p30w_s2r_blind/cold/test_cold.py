from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from s2r_blind import cold_stage as stage

class TestCopy(TestCase):
    def test_same_bytes_once(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            prior={}
            for label in ('a','b'):
                stage.put(root,label,b'123',sha256(b'123').hexdigest(),3,prior)
            self.assertEqual((root/'a').read_bytes(),b'123')
            self.assertTrue((root/'a').samefile(root/'b'),'duplicate object must share the first read-only inode')

from s2r_blind import cold_restore as restore

class TestPull(TestCase):
    def test_directory_escape(self):
        with self.assertRaisesRegex(ValueError,'relative path'):
            restore.path_key('a/../b')
    def test_bad_path_variants(self):
        for s in ['', '/', '.', 'a//b', 'foo\\bar', 'a:stream', '/etc', 'ab\n', 'a/.', 'a/b ', 'a/../b']:
            with self.subTest(value=s), self.assertRaises(ValueError):
                restore.path_key(s)

    def test_good_path(self):
        self.assertEqual(restore.path_key('桥/1_轴/名.bin'),'桥/1_轴/名.bin')

    def test_wrong_snapshot(self):
        with TemporaryDirectory() as tmp:
            f=Path(tmp)/'anchors.json'
            f.write_text('{}\n')
            with self.assertRaisesRegex(ValueError,'anchor'):
                restore.anchors(f)

    def test_hash_mismatch_same_size(self):
        with TemporaryDirectory() as tmp:
            f=Path(tmp)/'raw'
            f.write_bytes(b'x')
            with self.assertRaisesRegex(ValueError,'mismatch'):
                restore.check_blob(f,sha256(b'y').hexdigest(),1)

    def test_hash_mismatch_size(self):
        with TemporaryDirectory() as tmp:
            f=Path(tmp)/'raw'
            f.write_bytes(b'x')
            with self.assertRaisesRegex(ValueError,'mismatch'):
                restore.check_blob(f,sha256(b'x').hexdigest(),2)

    def test_reject_writable(self):
        with TemporaryDirectory() as d:
            f=Path(d)/'raw'
            f.write_bytes(b'x')
            with self.assertRaisesRegex(ValueError,'mutable'):
                restore.regular_files(Path(d))

    def test_reject_folder_symlink(self):
        with TemporaryDirectory() as d:
            f=Path(d)/'sub'
            f.symlink_to(d)
            with self.assertRaisesRegex(ValueError,'symlink'):
                restore.regular_files(Path(d))

    def test_mirror_copy_no_overwrite(self):
        with TemporaryDirectory() as d:
            f=Path(d)/'raw'
            f.write_bytes(b'x')
            with self.assertRaises(FileExistsError):
                stage.put(Path(d),'raw',b'y',sha256(b'y').hexdigest(),1,{})
            self.assertEqual(f.read_bytes(),b'x')

    def test_mirror_bad_copy(self):
        with TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'mismatch'):
                stage.put(Path(d),'raw',b'x',sha256(b'y').hexdigest(),1,{})

    def test_mirror_refuse_directory_link(self):
        with TemporaryDirectory() as d:
            f=Path(d)/'sub'
            f.symlink_to(d)
            with self.assertRaisesRegex(ValueError,'symlink'):
                stage.put(Path(d),'sub/raw',b'x',sha256(b'x').hexdigest(),1,{})

    def test_reject_unsafe_columns(self):
        from s2r_blind.cold_postgres import definition
        self.assertEqual(definition([('q','double precision[]')]),'"q" double precision[]')
        for key,typ in [('z;','integer'),('c','point'),('a','text;')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                definition([(key,typ)])

import json
class TestManifest(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root=Path(tmp.name)
        self.payload='2026/图像/T/原始/image.png'
        self.h=sha256(b'x').hexdigest()
        self.meta=dict(版本=1,日期='2026',类别='图像',批次='T',
                       文件=[dict(路径='原始/image.png',字节数=1,SHA256=self.h)])
        self.file=root/'manifest'
        self.file.write_text(json.dumps(self.meta))
        h=restore.hashed(self.file)
        self.manifest='2026/图像/T/归档清单-'+h+'.json'
        self.keys={self.manifest:self.file,self.payload:root/'image.png'}
        self.trusted={'归档_T':[1,1,restore.digest({self.manifest:h})]}

    def test_good_manifest(self):
        batches,listed=restore.manifest(self.keys,self.trusted)
        self.assertEqual(batches['归档_T'],{self.payload:(self.h,1)})
        self.assertEqual(listed,batches['归档_T'])

    def test_missing_payload(self):
        del self.keys[self.payload]
        with self.assertRaisesRegex(ValueError,'missing'):
            restore.manifest(self.keys,self.trusted)

    def test_missing_batch(self):
        with self.assertRaisesRegex(ValueError,'incomplete'):
            restore.manifest({},self.trusted)

    def test_unreferenced_file(self):
        self.keys['a/b/c/d/e']=self.file
        with self.assertRaisesRegex(ValueError,'unexpected mirror'):
            restore.manifest(self.keys,self.trusted)

    def test_corrupt_manifest(self):
        self.file.write_text('{}')
        with self.assertRaisesRegex(ValueError,'altered manifest'):
            restore.manifest(self.keys,self.trusted)

    def test_false_reference_count(self):
        self.trusted['归档_T'][0]+=1
        with self.assertRaisesRegex(ValueError,'untrusted contents'):
            restore.manifest(self.keys,self.trusted)

    def test_wrong_manifest_reference(self):
        self.trusted['归档_T'][-1]='0'*64
        with self.assertRaisesRegex(ValueError,'untrusted contents'):
            restore.manifest(self.keys,self.trusted)

    def test_no_merge_between_batches(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)/'restored'
            folder.mkdir()
            with self.assertRaises(FileExistsError):
                restore.expand(Path(tmp),folder,{})
