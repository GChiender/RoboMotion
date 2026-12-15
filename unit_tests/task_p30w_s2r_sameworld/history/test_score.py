import unittest
from s2r_sameworld.history_score import paired

def row():
    return dict(index=0,seq=4473,order=8,warm=0,due_ns=0,rear_due_ns=0,front_due_ns=5,
        terminal0='a',terminal2='b',detail0='c',detail2='d',first0_alarm=1,first2_alarm=1,
        full0_alarm=1,full2_alarm=1,crops=4,initial0_ns=26,initial2_ns=35,finish_ns=42,due_latency_ns=42)

class Timing(unittest.TestCase):
    def test_first_warning(self):
        v=paired(row(),dict(row(),initial0_ns=28),0)
        self.assertEqual([v[k] for k in ['base_alarm','early_alarm','base_full','early_full','changed']],[26,28,42,42,0])

    def test_front_only(self):
        x=dict(row(),first0_alarm=0)
        self.assertEqual(paired(x,x,0)['base_alarm'],35)

    def test_no_warning(self):
        x=dict(row(),first0_alarm=0,first2_alarm=0)
        v=paired(x,x,0)
        self.assertIsNone(v['base_alarm'])
        self.assertIsNone(v['early_alarm'])

    def test_logical_difference(self):
        v=paired(row(),dict(row(),detail0='x',terminal2='y',first2_alarm=0,crops=6),0)
        self.assertEqual([v[k] for k in ['changed','terminal','detail','flags','crop_change']],[1,1,1,1,1])

    def test_identity(self):
        for key in ('index','seq','order','warm','due_ns','rear_due_ns','front_due_ns'):
            with self.subTest(key=key):
                with self.assertRaises(ValueError):paired(row(),dict(row(),**{key:3}),0)

    def test_wrong_ordinal(self):
        with self.assertRaises(ValueError):paired(row(),row(),5301)

    def test_invalid_boolean(self):
        x=dict(row(),first0_alarm=2)
        with self.assertRaises(ValueError):paired(x,x,0)
