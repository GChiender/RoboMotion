from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'Tools/p30w_motion'))
from s2r_cycle.dispatch_cases import invariant,run_case


class TrialTest(unittest.TestCase):
    def test_never_execute(self):
        with self.assertRaises(ValueError):
            invariant('ACCEPTED',['EXECUTE'],None,0,0)

    def test_never_count_unapproved(self):
        with self.assertRaises(ValueError):
            invariant('STEP_DONE',[],None,0,1)

    def test_unexpected_cursor(self):
        with self.assertRaises(ValueError):
            invariant('HOLD',['STOP'],1,0,1)

    def test_both_fail(self):
        s=run_case('P01',[1,1,1,1],'hybrid','disconnect')
        self.assertIsInstance(s,dict)
        self.assertEqual(s['execute'],0)
        self.assertEqual(s['attempts'],['ERROR','ERROR'])

    def test_link_fault(self):
        s=run_case('P02',[1,1,1,1],'gpt','link_down')
        self.assertIsInstance(s,dict)
        self.assertEqual(s['reason'],'lost_connected')
        self.assertEqual(s['cursor'],0)

    def test_replay(self):
        s=run_case('P03',[1,1,1,1],'gpt','duplicate')
        self.assertIsInstance(s,dict)
        self.assertEqual(s['cursor'],1)
        self.assertEqual(s['end'],'DUPLICATE')
