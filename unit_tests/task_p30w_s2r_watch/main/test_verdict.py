from unittest import TestCase
from s2r_watch.verdict import classify


class JointReview(TestCase):
    data=dict(reason='complete',strict=1,truncated=0,target=1,gap_mm=.7,still500=1,overlap_ms=0,high_ms=0,passed=1)
    def test_passing(self):
        self.assertEqual(classify(self.data),[])
        self.assertEqual(classify(dict(self.data,target=0,gap_mm=None,still500=0)),[])

    def test_graph_denial_despite_execution_pass(self):
        self.assertEqual(classify(dict(self.data,high_ms=.5)),['graph'])

    def test_partial_never_pass(self):
        self.assertIn('truncated',classify(dict(self.data,truncated=1)))

    def test_contact_fails_even_with_permit_off(self):
        for gap in [0,-1,None,float('nan'),float('inf')]:
            self.assertIn('geometry',classify(dict(self.data,gap_mm=gap)))

    def test_mechanical_stop_required(self):
        self.assertIn('entry',classify(dict(self.data,still500=0)))
