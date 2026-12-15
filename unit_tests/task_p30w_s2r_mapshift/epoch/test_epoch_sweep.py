from unittest import TestCase
from s2r_mapshift.epoch_sweep import assess

class Counterexamples(TestCase):
    def test_blip_must_invalidate_agreement(self):
        row=assess(False,(400,500),0)
        self.assertEqual(row['fresh'],'go')
        self.assertEqual(row['review'],'hold')
    def test_unobserved_end_window(self):
        # At age 1 ms, an event at t=600 is hidden.
        self.assertEqual(assess(False,(600,),1)['review'],'go')
        self.assertEqual(assess(False,(600,),1)['atomic'],'hold')
        self.assertEqual(assess(False,(600,),0)['review'],'hold')

    def test_reopen_is_not_immediate_clearance(self):
        result=assess(True,(320,),0)
        self.assertEqual(result['review'],'hold')
        self.assertEqual(result['fresh'],'stop')

    def test_unseen_schedule_cannot_leak(self):
        for lag in [0,25,100,101]:
            early=assess(False,(),lag)
            self.assertEqual(early,assess(False,(601,),lag))
            self.assertEqual(early,assess(False,(601-lag,),lag))

    def test_equality_defined(self):
        self.assertEqual(assess(False,(500,),100)['review'],'hold')
        self.assertEqual(assess(False,(501,),100)['review'],'go')
        self.assertEqual(assess(False,(500,),101)['review'],'hold')

    def test_no_transition_cost(self):
        self.assertEqual(assess(False,(),1)['atomic'],'hold')
        self.assertEqual(assess(False,(),0)['atomic'],'go')
        self.assertEqual(assess(True,(),0)['atomic'],'replan')

    def test_bad_trials(self):
        for case in ((1,(500,),0),(False,(550,500),1),(False,(500,),-1),(False,(100,),1)):
            with self.assertRaises(ValueError):assess(*case)

    def test_independent_hidden_count_single_event(self):
        from s2r_mapshift.epoch_sweep import scan
        rows={r['method']:r for r in scan((False,'flip',50))}
        self.assertEqual(rows['frozen']['blocked_go'],301)
        self.assertEqual(rows['fresh']['blocked_go'],50)
        self.assertEqual(rows['review']['blocked_go'],50)
        self.assertEqual(rows['atomic']['blocked_go'],0)
