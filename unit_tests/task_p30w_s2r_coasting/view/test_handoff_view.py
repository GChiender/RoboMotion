from pathlib import Path
import numpy as np
import unittest
from s2r_coasting import handoff_view as h


class Handoff(unittest.TestCase):
    def test_cross_step(self):
        self.assertEqual(h.bounds([0,1,1,0,0,0,1],[2,2,2,2,3,3,3],2),(3,6))
        self.assertEqual(h.bounds([1,0,0],[2,2,3],2),(1,3))
        with self.assertRaises(ValueError):h.bounds([0,1,1],[2,2,3],2)
        with self.assertRaises(ValueError):h.bounds([0,0],[2,2],2)

    def test_inventory(self):
        data=h.collect(h.HERE)
        self.assertEqual([r['site'] for r in data],['T702','T714','S604'])
        self.assertEqual([r['step'] for r in data],[27,27,24])
        self.assertEqual(sum(len(r['runs']) for r in data),21)
        self.assertEqual([sum(v['passed'] for v in r['runs']) for r in data],[1,1,0])
        self.assertTrue(data[2]['runs'][0]['source'].startswith('回放/standard/'))
        self.assertEqual(len({v['trace'] for r in data for v in r['runs']}),21)
        for r in data:
            for v in r['runs']:
                self.assertEqual(v['samples'][10][0],0)
                self.assertEqual(v['samples'][10][1],0)
                self.assertEqual(len(v['samples'][0]),12)
        self.assertAlmostEqual(data[0]['runs'][0]['samples'][16][3],-.21584,places=5)
        self.assertEqual(data[0]['runs'][0]['review'],1520)
        self.assertEqual(data[0]['runs'][0]['ack'],1440)
        self.assertEqual(data[0]['runs'][-1]['until'],1600)
        self.assertIsNone(data[0]['runs'][-1]['review'])

    def test_escape(self):
        data=h.embed([{'site':'</script><aside>'}])
        self.assertNotIn('</script><aside>',data)
        self.assertNotIn('https:',data)

    def test_incomplete(self):
        with self.assertRaises((ValueError,FileNotFoundError)):
            h.render(Path(__file__).parent)

    def test_angular_peak(self):
        for item in h.collect(h.HERE):
            selected=item['runs'][-1]
            self.assertEqual(selected['spin_ms'],240)
            self.assertGreater(selected['spin'],abs(selected['samples'][16][2]))
            self.assertLess(selected['spin'],item['runs'][0]['spin'])
