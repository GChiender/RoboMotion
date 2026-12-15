import unittest
from s2r_camloop import dispatch
class Queue(unittest.TestCase):
    def test_pause(self):
        def get(s):
            self.assertEqual(s,'V701')
            return dict(site=s,qualified=0,device=False)
        v=dispatch.execute('native',['V701','V702'],get)
        self.assertEqual(v['state'],'REVIEW')
        self.assertEqual(v['pending'],['V702'])
    def test_order(self):
        for p,sites in [('live',['V701']),('native',['V703','V703']),('native',[]),('edge10',['K619'])]:
            with self.assertRaises(ValueError):dispatch.execute(p,sites,lambda s:None)
    def test_require_native_or_declared_scenario(self):
        def get(s):return dict(device=False,site=s,completed=1,panels=3,approved=3,qualified=1,restarts=1,unknown=0)
        v=dispatch.execute('edge10',['V702','V703'],get)
        self.assertEqual(v['state'],'COMPLETED')
        self.assertFalse(v['authorized'] or v['device'])
        self.assertEqual(v['profile'],'edge10')
        self.assertTrue(v['hypothetical'])
