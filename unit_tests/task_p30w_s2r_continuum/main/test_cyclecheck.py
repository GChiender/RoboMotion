import unittest
from s2r_continuum.cyclecheck import audit

class TestCycles(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(seq=i%2,terminal0='a',terminal2='b',detail0='x',detail2='y',first0_alarm='0',
            first2_alarm='0',full0_alarm='1',full2_alarm='1',crops='3') for i in range(7)]
    def test_repeat_block(self):
        self.rows[-1]['detail2']='z'
        table,totals=audit(self.rows,self.rows[:4],2)
        self.assertEqual(len(table),5)
        self.assertEqual((table[-1]['reference'],table[-1]['seq'],table[-1]['detail2']),(7,13,1))
        self.assertEqual(totals[1]['both_terminal'],3)
        self.assertEqual(totals[1]['both_detail'],2)
        self.assertEqual(totals[1]['comparable_history'],0)
    def test_changed_alert(self):
        self.rows[4]['first2_alarm']='1'
        self.assertEqual(audit(self.rows,self.rows[:4],2)[1][-1]['flags'],1)
    def test_identity(self):
        self.rows[5]['seq']=4
        with self.assertRaises(ValueError):audit(self.rows,self.rows[:4],2)
    def test_no_new_segment(self):
        with self.assertRaises(ValueError):audit(self.rows,self.rows,2)
