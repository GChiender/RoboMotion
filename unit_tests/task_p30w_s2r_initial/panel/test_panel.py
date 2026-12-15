import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from s2r_initial.panel import Guard

class Rule(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory(dir=Path(__file__).parent)
        self.file=Path(self.tmp.name)/'events.jsonl'
        self.g=Guard.start(self.file)
    def tearDown(self):self.tmp.cleanup()
    def test_alarm_stays(self):
        self.assertFalse(self.g.observe(100,2,'a','alarm'))
        self.assertEqual(self.g.reason,'panel_alarm')
        self.assertFalse(self.g.observe(120,2,'a','normal'))
        self.assertFalse(self.g.consume(140,2,'a'))
        self.assertEqual(Guard.restore(self.file).reason,'panel_alarm')
    def test_normal_once(self):
        self.assertTrue(self.g.observe(100,2,'a','normal'))
        self.assertTrue(self.g.consume(3100,2,'a'))
        self.assertFalse(self.g.consume(3101,2,'a'))
        self.assertIsNotNone(self.g.reason)
    def test_expire(self):
        self.g.observe(100,2,'a','normal')
        self.assertFalse(self.g.consume(3101,2,'a'))
    def test_other_action(self):
        self.g.observe(100,2,'a','normal')
        self.assertFalse(self.g.consume(130,2,'b'))
    def test_fail_closed(self):
        for i,val in enumerate(['unknown','ok',None,False,{'decision':'normal'},'Normal']):
            g=Guard.start(self.file.with_name(str(i)+'.jsonl'))
            self.assertFalse(g.observe(100,2,'a',val))
            self.assertTrue(g.reason)
    def test_restart_unresolved(self):
        self.assertTrue(Guard.restore(self.file).reason)
        self.assertTrue(Guard.restore(self.file.with_name('missing')).reason)
        with self.assertRaises(FileExistsError):Guard.start(self.file)
    def test_bad_snapshot(self):
        self.file.write_text('???')
        self.assertTrue(Guard.restore(self.file).reason)
    def test_io_fault(self):
        self.file.rename(self.file.with_suffix('.bak'))
        self.assertFalse(self.g.observe(100,2,'a','normal'))
        self.assertEqual(self.g.reason,'panel_journal_fault')
    def test_no_action(self):
        self.assertFalse(self.g.observe(100,2,None,'normal'))
    def test_duplicate_measurement(self):
        self.assertTrue(self.g.observe(100,2,'a','normal'))
        self.assertFalse(self.g.observe(100,2,'a','normal'))
