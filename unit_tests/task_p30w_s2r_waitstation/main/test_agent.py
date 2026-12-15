from unittest import TestCase
from s2r_waitstation.agent import dispatch

class Agent(TestCase):
    def test_valid(self):
        result=dispatch('replay-queue','ok',['K603','K615'])
        self.assertEqual(result['state'],'COMPLETED')
        self.assertEqual([r['approved'] for r in result['results']],[3,3])
        self.assertFalse(result['device'] or result['authorized'])
    def test_prohibit(self):
        for op,k,seq in [('live','ok',['K603']),('dispatch','ok',['K603','K603']),
                 ('dispatch','trip',['K608']),('replay-queue','guard',['K610']),('dispatch','ok',[])]:
            with self.assertRaises(ValueError):dispatch(op,k,seq)
    def test_next_hold(self):
        result=dispatch('replay-queue','ok',['K610','K601'])
        self.assertEqual((result['state'],result['pending']),('REVIEW',['K601']))
