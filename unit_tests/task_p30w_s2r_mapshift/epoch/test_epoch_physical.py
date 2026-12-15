from unittest import TestCase
from s2r_mapshift.epoch_physical import release

def event(t,status,job='replacement',ok=False):
    return dict(ms=t,status=status,stopped=True,ok=ok,job=job)

def sequence():
    return [event(600,'HOLD','old'),event(800,'CANCELLED','old'),event(1600,'HOLD')]+[
        event(1800+i*200,'HOLD' if i<10 else 'QUEUED',ok=True) for i in range(11)]+[
        event(4000,'ACCEPTED')]

class Reissue(TestCase):
    def test_old_mission_cannot_resume(self):
        rows=sequence()
        rows[-1]['job']='old'
        with self.assertRaises(ValueError):release(rows,600,1600,True)
    def test_one_bad_confirmation(self):
        rows=sequence()
        rows[7]['ok']=False
        with self.assertRaises(ValueError):release(rows,600,1600,True)

    def test_early_grant(self):
        rows=sequence()
        del rows[-3]
        with self.assertRaises(ValueError):release(rows,600,1600,True)

    def test_gap(self):
        rows=sequence()
        rows[-2]['ms']+=1
        with self.assertRaises(ValueError):release(rows,600,1600,True)

    def test_correct_release(self):
        self.assertEqual(release(sequence(),600,1600,True),4000)

    def test_cannot_issue_after_unresolved_hold(self):
        with self.assertRaises(ValueError):release(sequence(),600,1600,False)
        self.assertEqual(release(sequence()[:2],600,1600,False),-1)
