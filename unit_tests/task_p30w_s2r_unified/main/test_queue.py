from unittest import TestCase
from s2r_unified.dispatch import evaluate
def item(s='V702'):
    return dict(site=s,device=False,qualified=1,completed=1,panels=3,approved=3,restarts=1,unknown=0)
class QueueTests(TestCase):
    def test_native_scope(self):
        data=evaluate('native',['V702'],item)
        self.assertFalse(data['device'] or data['live_provider'] or data['authorized'] or data['rx20_hypothesis'])
    def test_stop(self):
        data=evaluate('pauseC',['V702','V703'],lambda s:dict(item(s),approved=2))
        self.assertEqual(data['pending'],['V703'])
    def test_bad_site(self):
        with self.assertRaises(ValueError):evaluate('native',['X'],item)
    def test_wrong_receipt(self):
        self.assertEqual(evaluate('pauseC',['V702'],lambda s:item('V703'))['state'],'REVIEW')
    def test_probation(self):
        self.assertEqual(evaluate('clean',['V702'],lambda s:dict(item(s),qualified=True))['state'],'REVIEW')
    def test_repeat(self):
        with self.assertRaises(ValueError):evaluate('clean',['V702','V702'],item)
    def test_no_unknown(self):
        with self.assertRaises(ValueError):evaluate('fast',['V702'],item)
    def test_full(self):
        self.assertEqual(evaluate('pauseC',['V702','V703'],item)['state'],'COMPLETED')
    def test_fault_order(self):
        data=evaluate('pauseR',['V702','V703'],lambda s:dict(item(s),completed=0))
        self.assertEqual([r['site'] for r in data['results']],['V702'])
