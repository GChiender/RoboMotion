from s2r_rebound.clock_retry import retries
import unittest


class Retry(unittest.TestCase):
    def last(self,case):
        return list(retries(case,50,50))[-1]

    def test_transient(self):
        r=self.last('transient')
        self.assertEqual((4,'go',2600),(r['attempt'],r['decision'],r['wait_ms']))

    def test_brief_requires_fresh_review(self):
        self.assertEqual(1000,self.last('brief')['wait_ms'])

    def test_closure_never_go(self):
        r=list(retries('closure',50,50))
        self.assertEqual(('replan',3400),(r[-1]['decision'],r[-1]['wait_ms']))
        self.assertFalse(any(x['decision']=='go' for x in r))

    def test_loss(self):
        for key in ('service','receipt','cancelled','read_failure','invalid','lost_pose','stale'):
            r=self.last(key)
            self.assertEqual(('go',1000),(r['decision'],r['wait_ms']))

    def test_outage_twice(self):
        self.assertEqual(1800,self.last('missed')['wait_ms'])

    def test_timeout(self):
        self.assertFalse(self.last('never')['ready'])
        self.assertFalse(self.last('revoke_last')['ready'])

    def test_bad_links_do_not_recover(self):
        for a,b in [(101,50),(50,201)]:
            self.assertEqual(0,sum(r['ready'] for r in retries('stable',a,b)))
