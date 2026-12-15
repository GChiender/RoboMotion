import unittest
from s2r_mapshift.epoch_replay import exercise

class Retries(unittest.TestCase):
    def test_blip_does_not_revive_the_old_review(self):
        events=exercise((400,500),(0,800))
        self.assertEqual([x['decision'] for x in events],['hold','go'])

    def test_delayed_map_does_not_allow_one_shot_replay(self):
        events=exercise((400,500),(0,800,1600),'delayed_map')
        self.assertEqual([x['decision'] for x in events],['hold','hold','go'])
        self.assertEqual(events[1]['reason'],'map_not_current')

    def test_transient_reopening_keeps_closure(self):
        events=exercise((400,800,1010),(0,800,1600))
        self.assertEqual([x['decision'] for x in events],['hold','hold','replan'])

    def test_monitor_never_reuses_before_restart_evidence(self):
        events=exercise((400,500),(0,800,1600),'restart')
        self.assertEqual([x['decision'] for x in events],['hold','hold','go'])
        self.assertEqual(events[1]['confirmed'],0)
