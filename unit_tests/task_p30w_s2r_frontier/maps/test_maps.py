import unittest
from pathlib import Path
from s2r_frontier.map_build import generate

ROOT=(Path.home() / 'Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z')


class TestMaps(unittest.TestCase):
    def test_site_ids(self):
        self.assertEqual(list(generate(ROOT)),[f'F{j:02}' for j in range(1,33)])

    def test_three_sites(self):
        for item in generate(ROOT).values():
            self.assertEqual(len(item.get('points',[])),3)

    def test_archived_source_tamper(self):
        from s2r_frontier.map_build import SOURCE
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(dir=Path(__file__).parent) as temp:
            root=Path(temp)
            (root/SOURCE).parent.mkdir(parents=True)
            (root/SOURCE).write_text('{}')
            with self.assertRaisesRegex(ValueError,'layout source changed'):
                generate(root)

    def test_geometry_holdout(self):
        from s2r_frontier.map_verify import run
        from tempfile import TemporaryDirectory
        import csv
        base=Path(__file__).parent
        with TemporaryDirectory(dir=base) as temp:
            run(ROOT,Path(temp))
            for name,n in [('静态复核.csv',32),('逐段.csv',634)]:
                p=Path(temp)/name
                with p.open(encoding='utf-8-sig') as f:
                    rows=list(csv.DictReader(f))
                self.assertEqual(len(rows),n)
                self.assertEqual(p.read_bytes(),(base/name).read_bytes())
                self.assertTrue(all(float(r['clear_m'])>=.8-1.e-9 for r in rows))
