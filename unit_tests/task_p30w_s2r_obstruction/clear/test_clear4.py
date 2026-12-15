"""C4, independent decoding of route ledger and fault timing."""
import unittest
from s2r_obstruction.clear_replay import reconstruct
from s2r_obstruction.clear import audit


class Rebuild(unittest.TestCase):
    scene={'size':[8,7],'start':[1,2],'boxes':[]}
    first=[dict(x=1,y=2,u=2,v=2,leg=0,phase=0),
           dict(x=2,y=2,u=2,v=4,leg=0,phase=0)]
    straight=first+[dict(x=2,y=4,u=6,v=4,leg=1,phase=0)]

    def test_stopped_at_first_station(self):
        path,at=reconstruct(self.scene['start'],self.first,'isolated')
        self.assertEqual(at,4)
        self.assertTrue(audit(self.scene,[[1,4,3,4.1,1]],path,at)['contact'])

    def test_intentionally_continue_stale_route(self):
        path,at=reconstruct(self.scene['start'],self.straight,'blocked')
        self.assertEqual(at,4)
        self.assertTrue(audit(self.scene,[[4,4,4.1,4.1,1]],path,at)['contact'])

    def test_respond_to_fault_after_first_leg_before_rotating(self):
        changed=self.first+[dict(x=2,y=4,u=1,v=4,leg=0,phase=1)]
        path,at=reconstruct(self.scene['start'],changed,'detour')
        self.assertEqual(at,4)
        self.assertEqual(path[at][:2],(2,4))

    def test_normal_has_no_change(self):
        path,at=reconstruct(self.scene['start'],self.straight,'normal')
        self.assertIsNone(at)
        self.assertEqual(len(path),7)

    def test_reject_is_stationary_and_marked_from_start(self):
        path,at=reconstruct(self.scene['start'],[],'reject')
        self.assertEqual(at,0)
        self.assertEqual(len(path),1)

    def test_gap_between_segments_not_silently_interpolated(self):
        with self.assertRaises(ValueError):
            reconstruct(self.scene['start'],self.straight[1:],'normal')
