import unittest
from s2r_earlystop import split

class Roster(unittest.TestCase):
    def test_partition(self):
        all_jobs=[['standard','medium',f'U{i}',k,'lookout'] for i in range(801,833)
                  for k in ('avoid_right','avoid_clear','avoid_left')]
        pilot=[j for j in all_jobs if j[2] in ('U808','U812','U814','U822')]
        self.assertEqual(split.remaining(all_jobs,pilot),[j for j in all_jobs if j not in pilot])
        with self.assertRaises(ValueError):split.remaining(all_jobs[:-1]+all_jobs[:1],pilot)
        with self.assertRaises(ValueError):split.remaining(all_jobs,pilot[:-1])

class Review(unittest.TestCase):
    def case(self,k,passed):
        return dict(site='U803',kind=k,steps=4,base_passed=1,long_passed=1,split_passed=passed,
            base_signed=4,long_signed=4,split_signed=4 if passed else 3,
            base_peak_deg=2.,long_peak_deg=2.,split_peak_deg=1.8 if passed else 2.7,
            base_end_ms=1000,long_end_ms=1200,split_end_ms=1100,phase='extension')

    def test_all_three_required(self):
        from s2r_earlystop import split_score as score
        rows=[self.case(k,int(k!='avoid_clear')) for k in split.brake.KINDS]
        g=score.triads(rows)[0]
        self.assertEqual((g['split_passed'],g['split_all'],g['long_all'],g['split_signed']),(2,0,1,11))
        with self.assertRaises(ValueError):score.triads(rows[:2]+rows[:1])
        with self.assertRaises(ValueError):score.triads(rows[:2])

    def test_gain_loss_and_selection(self):
        from s2r_earlystop import split_score as score
        rows=[self.case('avoid_left',0),self.case('avoid_clear',1)]
        rows[1]['long_passed']=0
        r=score.aggregate(rows)
        self.assertEqual((r['lost_long'],r['saved_long'],r['long_worse_peak']),(1,1,1))
        self.assertEqual(r['long_common'],0)
        self.assertIsNone(r['long_median_saved_ms'])
        rows[0]['split_signed']=5
        with self.assertRaises(ValueError):score.aggregate(rows)

    def test_binary_changes_separate_from_peak_increases(self):
        from s2r_earlystop import split_report
        a=self.case('avoid_left',1)
        b=self.case('avoid_right',1)
        c=self.case('avoid_clear',0)
        b['long_passed']=0
        c['base_passed']=0
        a['split_peak_deg']=4.
        restored,lost=split_report.changed([a,b,c],'long')
        self.assertEqual((restored,lost),([b],[c]))
        self.assertEqual(split_report.changed([a,b,c],'base'),([],[]))
        with self.assertRaises(ValueError):split_report.changed([a],'split')

    def test_binary_changes_require_unique_pairs(self):
        from s2r_earlystop import split_report
        a=self.case('avoid_left',1)
        with self.assertRaises(ValueError):split_report.changed([a,a],'base')
