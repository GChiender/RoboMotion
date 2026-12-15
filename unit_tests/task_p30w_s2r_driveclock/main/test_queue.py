import unittest
from s2r_driveclock.agent import merge,queue

class Robust(unittest.TestCase):
    def setUp(self):
        self.good=dict(qualified=1,panels=3,approvals=3,complete=1,unknown=0,restarts=1)
    def test_conflict(self):
        planned=[]
        def run(k):
            planned.append(k)
            return merge(k,[self.good,dict(self.good,unknown=1)])
        r=queue(['K601','K602'],run)
        self.assertEqual((r['state'],planned,r['pending']),('REVIEW',['K601'],['K602']))
    def test_normal(self):
        r=queue(['K601','K602'],lambda s:merge(s,[self.good,self.good]))
        self.assertEqual(r['state'],'COMPLETED')
        self.assertFalse(r['authorized'] or r['device'])
    def test_malformed(self):
        for pair in [[self.good],[self.good,dict(self.good,qualified=True)]]:
            with self.assertRaises(ValueError):merge('K601',pair)
    def test_unknown(self):
        for group in ([],['K601','K601'],['K699']):
            with self.assertRaises(ValueError):queue(group,lambda x:x)
