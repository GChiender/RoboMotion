import unittest
from s2r_sweep import atlas


class TestCatalogue(unittest.TestCase):
    def test_coverage(self):
        data = atlas.collect()
        self.assertEqual(len(data), 288)
        self.assertEqual(len({r['grid_cm'] for r in data}), 288)
        self.assertEqual(sum(bool(r['routes']) for r in data), 32)
        self.assertEqual(sum(len(leg)-1 for r in data for plan in r['routes'].values()
                             for leg in plan['legs']), 1602)

    def test_lookup(self):
        rows = atlas.collect()
        self.assertEqual([{k:r[k] for k in atlas.FIELDS} for r in rows[:256]],
                         atlas.read(atlas.OLD_LIST))
        self.assertEqual({r['site'] for r in rows[256:]},atlas.EXPECTED)
        self.assertEqual({r['source'] for r in rows[256:]},{atlas.SOURCE})
        for r in rows[256:]:
            self.assertEqual(set(r['routes']),set(atlas.MODES))
            for mode in atlas.MODES:
                plan = r['routes'][mode]
                self.assertEqual(plan['band'],atlas.BANDS[mode])
                self.assertEqual(plan['legs'][0][0],r['start'])
                self.assertEqual(plan['legs'][-1][-2:],[[.8,5.6],r['start']])
                for expected,leg in zip(r['points'],plan['legs'][:3]):
                    self.assertAlmostEqual(expected[0],leg[-1][0])
                    self.assertAlmostEqual(expected[1],leg[-1][1])

    def test_no_script_injection(self):
        output = atlas.render([dict(label='</script><p>')])
        self.assertNotIn('</script><p>',output)
        for forbidden in ['https:', 'http:', 'fetch(', '__SCENES__']:
            self.assertNotIn(forbidden,output)

    def test_empty_route(self):
        rows = atlas.read(atlas.NEW/'分段.csv')
        with self.assertRaises(ValueError):
            atlas.group([r for r in rows if not (r['site']=='S602' and r['route']=='standard')])

    def test_malformed(self):
        import json
        rows = atlas.group(atlas.read(atlas.NEW/'分段.csv'))['S601','standard']
        scene = json.loads((atlas.NEW/'地图.json').read_text())['S601']
        header = next(r for r in atlas.read(atlas.NEW/'布局.csv') if r['site']=='S601')
        for field,value in [('site','S602'), ('leg',2), ('x0',1.7), ('y0',4),
                            ('step',-1), ('clearance_m',.7), ('length_m',1)]:
            bad = [dict(rows[0],**{field:value})]+rows[1:]
            with self.assertRaises(ValueError,msg=field):
                atlas.assemble(bad,scene,header,'standard')
        for bad in [rows[:-1],rows+[rows[-1]],rows[::-1]]:
            with self.assertRaises(ValueError):
                atlas.assemble(bad,scene,header,'standard')
        with self.assertRaises(ValueError):
            atlas.assemble(rows,dict(scene,points=scene['points'][::-1]),header,'standard')
