from concurrent.futures import ThreadPoolExecutor
import json
from unittest.mock import patch
from samples import Sample, digest
from s2r_impact import archive_local as arc


class Access(Sample):
    def denied(self):
        with self.assertRaises(ValueError):
            arc.freeze(self.backup, self.expected)
        self.assertEqual(list(self.backup.iterdir()), [])

    def test_a03_lost_file(self):
        self.a.rename(self.base / '漏列')
        self.denied()

    def test_a03_unlisted_resource(self):
        (self.root / 'extra.csv').touch()
        self.denied()

    def test_a03_nested_link(self):
        (self.root / 'alias').symlink_to(self.out, target_is_directory=True)
        self.denied()

    def test_a03_changed_source(self):
        self.a.write_text('later')
        self.denied()

    def test_a03_changed_manifest(self):
        self.sums.write_text(self.sums.read_text()[::-1])
        self.denied()

    def test_a03_duplicate_or_escaping(self):
        initial = self.sums.read_text()
        for name in ('axle/后轮.md', '../源.md', '/tmp/extra.md', 'a//b', 'SHA256SUMS'):
            with self.subTest(name=name):
                self.sums.write_text(initial + f'{digest(self.a)}  {name}\n')
                self.expected = digest(self.sums)
                self.denied()

    def test_a03_unsafe_data(self):
        self.b.write_text('to' + 'ken' + '=' + 'blocked')
        self.seal()
        self.denied()

    def test_a03_unapproved_types(self):
        self.b.rename(self.b.with_suffix('.txt'))
        self.seal()
        self.denied()

    def test_a03_unapproved_images(self):
        p = self.root / 'photo.png'
        p.write_bytes(b'not a station image')
        self.seal()
        self.denied()

    def test_a06_old_protocol(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: arc.freeze(self.backup, self.expected), range(2)))
        self.assertEqual(results[0], results[1])
        with patch.object(arc.b, 'ROOT', self.backup):
            batches = list(arc.b.sim_batches())
        self.assertEqual(len(batches), 1)
        folder, rows, note = batches[0]
        self.assertEqual(folder.name, results[0]['version'])
        self.assertEqual(note['file_count'], len(rows))
        self.assertEqual(len(rows), 3)

    def test_a06_conflict(self):
        anchor = arc.freeze(self.backup, self.expected)
        folder = self.backup / '仿真增量' / anchor['version']
        folder.rename(self.base / '原目录')
        folder.mkdir()
        with self.assertRaises((ValueError, FileNotFoundError)):
            arc.freeze(self.backup, self.expected)
        self.assertEqual(list(folder.iterdir()), [])

    def test_a06_offline_manifest_replacement(self):
        note = arc.freeze(self.backup, self.expected)
        receipt = self.backup / '仿真增量' / note['version'] / '本地只增回读.json'
        data = json.loads(receipt.read_text())
        data['manifests'] = {'unrelated': '0' * 64}
        data['manifest_sha256'] = arc.b.data_version(data['manifests'])
        receipt.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            arc.freeze(self.backup, self.expected)
