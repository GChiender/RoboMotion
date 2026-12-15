import unittest
from copy import deepcopy
from s2r_clearview import view


class Compare(unittest.TestCase):
    def test_midpoint_and_common_route(self):
        old=dict(legs=[[[3,6],[2,4]],[[1,2]]],cells=[])
        new=deepcopy(old)
        new['legs'][0].insert(0,[2,4])
        self.assertEqual(view.intermediate(old,new,[1,2]),[2,4])
        for part in ('midpoint','cells','leg'):
            wrong=deepcopy(new)
            if part=='midpoint':wrong['legs'][0][0][0]+=1
            elif part=='cells':wrong['cells'].append(1)
            else:wrong['legs'][1][0][1]+=1
            with self.assertRaises(ValueError):view.intermediate(old,wrong,[1,2])

    def test_watch_and_graph(self):
        events=[dict(ms=ms,initial_watch=stage,original=True,permit=ok)
                for ms,stage,ok in [(0,'initial',True),(40,'observe',False),(100,'released',True)]]
        self.assertEqual(view.observe(events,7),([[40,100]],[[0,40],[100,140]]))
        events[1]['permit']=True
        with self.assertRaises(ValueError):view.observe(events,7)

    def test_by_receipt(self):
        rec=dict(job=['standard','medium','U801','avoid_left','lookout'],record={},link='abc')
        self.assertEqual(view.receipts([rec], [rec['job']]),{('U801','avoid_left'):rec})
        for failed in ([rec,rec],[],[dict(rec,job=['standard','medium','U801','avoid_right','lookout'])]):
            with self.assertRaises(ValueError):view.receipts(failed, [rec['job']])

    def test_same_first_warning(self):
        from unittest.mock import patch
        a=dict(reference=100,anchor=[3,2,1],offset=1.4,side=1,kind='avoid_right',rows=[[[40,100]]])
        b=dict(a,rows=[[[60,120]]])
        with patch.object(view,'record',side_effect=[a,b]):
            with self.assertRaisesRegex(ValueError,'warning'):
                view.pair(None,None,None,None,'U801','avoid_right')

    def test_markup_and_nulls(self):
        import json
        value={'test':'</script><script>bad','missing':None}
        page=view.render(value)
        self.assertEqual(page,view.render(value))
        self.assertNotIn('</script><script>bad',page)
        self.assertIn("connect-src 'none'",page)
        self.assertEqual(json.loads(page.split('id="evidence">')[1].split('</script>')[0]),value)
        with self.assertRaises(ValueError):view.render(dict(invalid=float('nan')))

    def test_malformed_watch(self):
        ev=dict(ms=0,initial_watch='initial',permit=True,original=True)
        for invalid in ([dict(ev,ms=1)],[ev,ev],[dict(ev,initial_watch='unknown')]):
            with self.assertRaises(ValueError):view.observe(invalid,1)

    def test_complete_groups(self):
        jobs=[['standard','medium',s,k,'lookout'] for s in view.SITES for k in view.KINDS]
        self.assertEqual(len(view.prior.order(jobs)),96)
        for invalid in (jobs[1:],jobs[:-1]+[jobs[0]],jobs+jobs):
            with self.assertRaises(ValueError):view.prior.order(invalid)
