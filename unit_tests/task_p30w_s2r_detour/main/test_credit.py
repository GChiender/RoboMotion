from unittest import TestCase
from s2r_detour.compare import align_review


class Delta(TestCase):
    def test_only_clearance_changed(self):
        row=dict(ms=8800,status='HOLD',reason='wait_clear',current_clear=True,permit=False)
        new=dict(row,reason='occluded',current_clear=False,stale_credit=[8000,8800])
        align_review({'events':[row]},{'events':[new]},8800,8000,8800)
        for changed in (dict(permit=True),dict(ms=9000),dict(stale_credit=[8000,8700]),dict(current_clear=True)):
            with self.assertRaises(ValueError):
                align_review({'events':[row]},{'events':[new|changed]},8800,8000,8800)

    def test_forbid_extra_change(self):
        with self.assertRaises(ValueError):
            align_review({'events':[]},{'events':[]},8800,8000,8800)
