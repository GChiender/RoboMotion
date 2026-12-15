import json
import shutil

from samples import Sample, digest
from s2r_impact import archive_local as arc


class Materialization(Sample):
    def setUp(self):
        super().setUp()
        self.anchor = json.loads(json.dumps(arc.freeze(self.backup, self.expected)))

    def test_a02_offline_copy_without_originals(self):
        saved = {p.relative_to(self.base): p.read_bytes() for p in (self.a, self.b, self.sums)}
        self.root.rename(self.base / '隔离源')
        store = self.base / '复制'
        shutil.copytree(self.backup, store)
        result = arc.materialize(store, self.out, self.anchor)
        self.assertEqual(result.get('restored_paths'), 3)
        self.assertEqual(result['restored_trees'], 1)
        self.assertEqual({p.relative_to(self.out): p.read_bytes()
                          for p in self.out.rglob('*') if p.is_file()}, saved)

    def test_a02_refuse_nonempty(self):
        blocker = self.out / '原有文件'
        blocker.write_text('untouched')
        with self.assertRaises(ValueError):
            arc.materialize(self.backup, self.out, self.anchor)
        self.assertEqual(blocker.read_text(), 'untouched')
        self.assertEqual(list(self.out.iterdir()), [blocker])

    def test_a02_link(self):
        link = self.base / '链接'
        link.symlink_to(self.out)
        with self.assertRaises(ValueError):
            arc.materialize(self.backup, link, self.anchor)
        self.assertEqual(list(self.out.iterdir()), [])

    def test_a02_store_not_output(self):
        out = self.backup / 'x'
        out.mkdir()
        with self.assertRaises(ValueError):
            arc.materialize(self.backup, out, self.anchor)
        self.assertEqual(list(out.iterdir()), [])

    def test_a04_wrong_anchor(self):
        for name in ['index_sha256', 'plan_sha256', 'receipt_sha256', 'manifest_sha256', 'new_paths']:
            with self.subTest(name=name), self.assertRaises(ValueError):
                arc.materialize(self.backup, self.out, {**self.anchor, name: 'x'})
        self.assertEqual(list(self.out.iterdir()), [])

    def test_a04_version_escape(self):
        with self.assertRaises(ValueError):
            arc.materialize(self.backup, self.out, {**self.anchor, 'version': '../../'})
        self.assertEqual(list(self.out.iterdir()), [])

    def test_a04_hash_mismatch_in_receipt_plan_or_index(self):
        for source in (self.backup / '仿真增量' / self.anchor['version']).iterdir():
            original = source.read_bytes()
            source.write_bytes(original + b'\n')
            with self.subTest(name=source.name), self.assertRaises(ValueError):
                arc.materialize(self.backup, self.out, self.anchor)
            self.assertEqual(list(self.out.iterdir()), [])
            source.write_bytes(original)

    def test_a04_object_damage(self):
        obj = self.backup / '.仿真对象' / (digest(self.a) + '.txt')
        obj.write_bytes(b'damaged')
        with self.assertRaises(ValueError):
            arc.materialize(self.backup, self.out, self.anchor)
        with self.assertRaises(ValueError):
            arc.freeze(self.backup, self.expected)
        self.assertEqual(obj.read_bytes(), b'damaged')
        self.assertEqual(list(self.out.iterdir()), [])

    def test_a05_absent_legacy(self):
        with self.assertRaises(ValueError):
            arc.recover(self.backup, self.out, self.anchor)
        self.assertEqual(list(self.out.iterdir()), [])
