from unittest import TestCase
from unittest.mock import patch
from s2r_endtour import supplement as s
class Remote(TestCase):
    def test_never_headless(self):
        with patch.object(s.sys.stdin,'isatty',return_value=False),patch.object(s.b.nas,'DSM') as client:
            with self.assertRaises(ValueError):s.start()
            client.assert_not_called()
    def test_lock(self):
        rows=s.extend.inputs()
        note=s.load(s.HERE/'补充演练/演练.json')
        self.assertEqual(len(s.trusted(rows,note)),64)
        for values,claim in [(rows[1:],note),(rows,dict(note,remote_uploaded=True)),(rows,dict(note,file_count=1))]:
            with self.assertRaises(ValueError):s.trusted(values,claim)
    def test_no_alias_or_overwrite(self):
        key=s.extend.destination('B','raw/000003.jsonl.gz')
        class Source:
            def check(self,k):return 7,'b'*64
            def add(self,k,p):raise AssertionError('write on conflict')
        with self.assertRaises(ValueError):s.b.delivery._match(Source(),key,(7,'c'*64))
        self.assertTrue(s.b.delivery._match(Source(),key,(7,'b'*64)))
