import unittest
from s2r_initial import fleet as f


def at(ms,**overrides):
    v=dict(ms=ms,done=False,permit=False,status='REVIEW',complete=False,effects=['ALERT','STOP'],
           action_id='m',local_fault='panel_alarm')
    v.update(overrides)
    return v


class Fleet(unittest.TestCase):
    def test_review(self):
        self.assertTrue(f.denied([at(40),at(240),at(440),at(640)],40,'m'))
    def test_complete_or_late(self):
        for seq in [[at(60),at(640)],[at(40),at(620)],[at(40),at(640,complete=True)],
                    [at(40),at(640,permit=True)],[at(40),at(640,effects=['ALERT'])],
                    [at(40),at(640,action_id='z')],[at(40),at(640,done=True)]]:
            self.assertFalse(f.denied(seq,40,'m'))
    def test_disposition(self):
        self.assertEqual(f.end(['normal','alarm']),('panel_alarm',2))
        self.assertEqual(f.end(['normal']*3),('complete',0))
        self.assertEqual(f.end(['unknown']),('panel_unreadable',1))
        for q in (['normal'],['alarm','normal'],[],['normal']*4,['other']):
            with self.assertRaises(ValueError):f.end(q)
