import unittest
from s2r_sweep import verdict as v

class Dispatch(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(site='S601',kind='avoid_'+s,plan='buffer',chosen='1') for s in
                   ['clear','plusfast','minusfast','plusslow','minusslow','right','left']]
    def test_scope(self):
        self.assertEqual(v.gate(self.rows),'OFFLINE_ONLY')
        for wrong in [self.rows[:-1],self.rows+self.rows[:1],self.rows[:-1]+self.rows[:1]]:
            self.assertEqual(v.gate(wrong),'INCOMPLETE')
        for k,new in [('plan','standard'),('site','S602')]:
            self.assertEqual(v.gate(self.rows[:-1]+[dict(self.rows[-1],**{k:new})]),'INCOMPLETE')
    def test_denials(self):
        for i,why in [(5,'UNMARKED'),(4,'LANE'),(0,'EMPTY')]:
            self.rows[i]['chosen']='0'
            self.assertEqual(v.gate(self.rows),why)
