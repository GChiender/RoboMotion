from unittest import TestCase
from s2r_lighting import atlas
import numpy as np
class MissionIndex(TestCase):
    def test_display(self):
        plant=np.zeros((504,45));plant[:,0]=np.arange(504)
        part=atlas.positions(plant)
        self.assertEqual(part[0],[0.,0.])
        self.assertEqual(part[-1],[503.,0.])
        self.assertLessEqual(len(part),501)
        plant[2,1]=np.inf
        with self.assertRaises(ValueError):atlas.positions(plant)
    def test_distinct(self):
        for ids in (['W101']*3,['W101','W101','W102']):
            with self.assertRaises(ValueError):atlas.proposals('W101',[(k,'空场','complete',1,1) for k in ids])
    def test_not_qualified(self):
        r=atlas.proposals('W101',[('W101',k,'complete',1,q) for k,q in [('单穿',1),('空场',1),('后向',0)]])
        self.assertTrue(r[-1]['complete'])
        self.assertFalse(r[-1]['qualified'])
        self.assertTrue(r[-1]['command'].endswith('run 改线后向 W101'))
        self.assertEqual(atlas.proposals('F01',[]),[])
        with self.assertRaises(ValueError):atlas.proposals('W101',[])
    def test_out_of_catalog(self):
        for k in ('W999','W101;','W101\n'):
            with self.assertRaises(ValueError):atlas.proposals(k,[(k,g,'complete',1,1) for g in ('空场','后向','单穿')])
    def test_markup(self):
        self.assertNotIn('<',atlas.encode([{'label':'</script>'}]))
