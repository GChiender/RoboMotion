import unittest,json
from unittest.mock import patch
from s2r_jointpatrol.experiment import fixtures,program,HERE
from s2r_jointpatrol.station import audit_panel

class Journal(unittest.TestCase):
    def test_read_unconsumed(self):
        p=next((HERE/'新图/guard_once_late_forecast').rglob('W105_sr9_flat_clean/trace.npz'))
        d=json.loads(p.with_name('review.json').read_text())
        r=dict(site='W105',batch='guard_once_late_forecast',reason=d['reason'],trace=fixtures.sha(p))
        with patch.object(fixtures,'source',program):
            try:z=audit_panel(r,p,d)
            except ValueError as exc:self.fail('expected read but unsigned, got '+str(exc))
            self.assertEqual((z[-1]['vote'],z[-1]['accepted']),('normal',0))
