import unittest
from s2r_endtour.motion_grade import paired,acceptable
from s2r_endtour.motion_run import read,HERE,LEADS
class Scoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=read(HERE/'正式/回放.csv')

    def test_matched(self):
        self.assertEqual(len(paired(self.rows)),364)

    def test_incomplete(self):
        for rows in (self.rows[1:],self.rows+self.rows[:1],self.rows[:-1]+self.rows[:1]):
            with self.assertRaises(ValueError):paired(rows)

    def test_conflict(self):
        for key in ('seed','feedback','hold','source','target','status','history','err','abs_deg','leg','wheel'):
            with self.assertRaises(ValueError,msg=key):
                paired(self.rows[:1]+[dict(self.rows[1],**{key:'nan'})]+self.rows[2:])

    def test_future(self):
        for k in ('feedback','previous_mit','history_start'):
            first=[dict(r,**{k:str(int(r['seed'])+1)}) for r in self.rows]
            with self.assertRaises(ValueError):paired(first)

    def test_gates(self):
        trials=[dict(group=g,lead=l,arm='dynamic',screen=1) for g in ('C','C_nonaborted','D') for l in LEADS]
        self.assertTrue(acceptable(trials,'dynamic'))
        self.assertFalse(acceptable(trials[1:],'dynamic'))
        self.assertFalse(acceptable(trials[:-1]+trials[:1],'dynamic'))
        trials[3]['screen']=0
        self.assertFalse(acceptable(trials,'dynamic'))
