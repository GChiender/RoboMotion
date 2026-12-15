import unittest
from s2r_sameworld.proposals import proposals
from s2r_cycle import dispatch_cases as dc
class Proposal(unittest.TestCase):
    def test_first_call_after_home(self):
        self.assertEqual(proposals('gpt','normal','job',[],412400)[0]['reply']['request_id'],'job:0:0:t412400')
    def test_legacy(self):
        for mode,case in [('hybrid','local_timeout'),('gpt','normal')]:
            self.assertEqual(proposals(mode,case,'job',[],0),dc.providers(mode,case,'job',[]))
    def test_wrong_request(self):
        self.assertEqual(proposals('gpt','wrong_request','job',[],412400)[0]['reply']['request_id'],'expired:P30W:1:0:0:t0')
    def test_bad_time(self):
        for t in [-1,False,99,20.]:
            with self.assertRaises(ValueError):proposals('gpt','normal','job',[],t)
