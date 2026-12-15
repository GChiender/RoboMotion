import unittest
import numpy as np
from s2r_pairpath import bounds, dispatch

class TestDeadline(unittest.TestCase):
    def test_cannot_reorder(self):
        a=np.array([30,39,45,52])
        b=bounds.adjust(a,np.array([0,12,0,0]))
        self.assertEqual(list(b),[30,51,52,53])
        with self.assertRaises(ValueError):bounds.adjust(a,np.array([2,-1,1,2]))
        with self.assertRaises(ValueError):bounds.adjust(a,np.array([2]))
    def test_no_invented_room(self):
        for tag in ('zeroDQ','native','rx20','rx20p14'):
            with self.assertRaises(ValueError):dispatch.execute(tag,['V702','V703'] if tag=='zeroDQ' else ['V702','V702'],lambda _:None)
    def test_veto(self):
        def job(s):
            return dict(site=s,device=False,qualified=int(s!='V721'),panels=3,completed=1,restarts=1,unknown=0,approved=3)
        r=dispatch.execute('rx20',['V702','V721','V704'],job)
        self.assertEqual((r['state'],r['pending']),('REVIEW',['V704']))
        self.assertFalse(r['authorized'])
        self.assertTrue(r['hypothetical'])
        with self.assertRaises(ValueError):dispatch.execute('native',['V702'],job)
