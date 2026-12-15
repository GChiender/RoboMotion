import unittest
from s2r_recheck.recover import Mission


class Revision(unittest.TestCase):
    def test_cancel_no_false_signature(self):
        steps=[{'skill':'navigate','target':'checkpoint'}]
        m=Mission('offlinetest',steps,1,0)
        try:
            self.assertEqual(m.tick(0,True)['status'],'QUEUED')
            a=m.tick(200,True)
            self.assertEqual(a['status'],'ACCEPTED')
            self.assertEqual(m.tick(400,True,pose_ok=False)['status'],'REVIEW')
            self.assertEqual(m.tick(600,True,pose_ok=True)['status'],'REVIEW')
            self.assertEqual(m.tick(800,True,op='cancel')['status'],'REVIEW')
            abort=dict(robot='P30W', action_id=a['action_id'], success=False, stopped=True,
                       error_m=.2,error_deg=1.)
            event=m.tick(1000,True,op='reconcile',abort=abort)
            self.assertEqual(event['status'],'CANCELLED')
            self.assertFalse(event['complete'])
        finally:
            m.close()
        m=Mission('offlinetest',steps,2,3)
        try:
            self.assertEqual(m.tick(1200,True)['status'],'QUEUED')
            new=m.tick(1400,True)
            self.assertEqual(new['status'],'ACCEPTED')
            self.assertEqual(new['index'],3)
            self.assertNotEqual(new['action_id'],a['action_id'])
        finally:
            m.close()
