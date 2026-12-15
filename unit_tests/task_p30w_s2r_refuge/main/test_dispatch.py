from unittest import TestCase
from unittest.mock import patch
from s2r_refuge import decision as d

class Dispatch(TestCase):
    def test_all(self):
        for n in range(501,533):
            v=d.review('R'+str(n))
            self.assertEqual(v['reason'],'UNMARKED' if n<=516 else 'NO_ROUTE')
            self.assertEqual(v['result'],'REVIEW')
            self.assertFalse(v['device'] or v['started'])
    def test_unknown(self):
        for s in ('R500','../R501','R533','R501 ','offline-ok',None):
            self.assertEqual(d.review(s)['reason'],'UNKNOWN')
    def test_missing(self):
        with patch.object(d,'pinned',side_effect=FileNotFoundError()):
            self.assertEqual(d.review('R501')['reason'],'EVIDENCE')
    def test_tamper(self):
        with patch.dict(d.PINS,{'核验/任务.csv':'0'*64}):
            self.assertEqual(d.review('R501')['reason'],'EVIDENCE')
    def test_disagree(self):
        with patch.object(d,'gate',return_value='OFFLINE_ONLY'):
            self.assertEqual(d.review('R501')['reason'],'EVIDENCE')
