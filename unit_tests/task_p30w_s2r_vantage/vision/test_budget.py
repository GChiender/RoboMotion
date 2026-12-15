from unittest import TestCase
from s2r_vantage import vision_run as run

class Windows(TestCase):
    def test_exclude_unpaired(self):
        def p(n):return [dict(target=True,keys=[1,2])]*n
        self.assertEqual(run.contiguous(p(146)+[dict(target=False,keys=[1])]+p(147)),[0,147,148])
        self.assertEqual(run.blocks(run.contiguous(p(146)+[dict(target=False,keys=[1])]+p(147))),[0,147])
    def test_shift_limit(self):
        # 1 ms overage on a predictable periodic handover, rechecked at the edge.
        ms=run.MS
        cost=[60*ms]*146
        cost[100]=109*ms
        rec=run.window('generated',0,0,cost,[20]*146)
        self.assertEqual(rec['first_late'],100)
        self.assertEqual(rec['ingress_limit_ns'],35*ms)
        self.assertEqual(rec['first_fault_ms'],9540)
        self.assertFalse(rec['ok'])
    def test_no_physical_solution(self):
        rec=run.window('generated',0,0,[102*run.MS]*146,[200]*146)
        self.assertLess(rec['ingress_limit_ns'],0)
    def test_context_frames_are_both_present(self):
        rows=[dict(target=(i%4==3),keys=[1,2])for i in range(192)]
        self.assertEqual(run.contiguous(rows),list(range(47)))
