from unittest import TestCase
from s2r_vantage.verdict import release


class Evidence(TestCase):
    def test_incomplete(self):
        data=[dict(site='A',layout='both',passed=1,started=1,device=0,reason='none',kind=k) for k in
              ('avoid_matched','avoid_later6','avoid_later12','avoid_clear','around_matched','around_later6','around_later12','avoid_plus','avoid_minus')]
        self.assertTrue(release(data))
        self.assertFalse(release(data[:7]))
        self.assertFalse(release(data[:8]+data[:1]))
        for change in (dict(device=1),dict(passed=0),dict(started=0),dict(reason='floor'),dict(site='B'),dict(layout='old')):
            self.assertFalse(release([dict(data[0],**change),*data[1:]]))
