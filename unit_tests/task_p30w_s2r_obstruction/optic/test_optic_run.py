import unittest
from s2r_obstruction.optic_run import episodes, tally, panel


class PanelTest(unittest.TestCase):
    def test_counts(self):
        rows = [dict(expected=a,reading=b) for a,b in [('closed','open'),('open','unknown'),
                ('unknown','open'),('closed','unknown'),('closed','closed'),('open','closed')]]
        report = tally(rows)
        self.assertEqual(2,report.get('wrong_open'))
        self.assertEqual(1,report['right'])
        self.assertEqual(2,report['abstain_clear'])
        self.assertEqual(3,report['closed_count'])

    def test_sites(self):
        sites = list(panel())
        self.assertEqual(30,len(sites))
        for key in ['site','shape','family','grid_cm']:
            self.assertEqual(30,len({m[key] for m,_,_ in sites}))

    def test_closed_loop(self):
        rows = list(episodes({'site':'A','family':'B'},{'size':[10,9],'boxes':[]},[[1,3],[4,3]]))
        self.assertTrue(rows)
        self.assertEqual({'review_closed','review_open','hold'},{r['decision'] for r in rows})
        self.assertTrue(all(r['decision']==r['required'] for r in rows))
