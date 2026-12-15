import unittest
from s2r_recovery import alarm_content as a

class AlarmTest(unittest.TestCase):
    def test_a1_global(self):
        self.assertEqual(a.evidence(.98,126,None,True),'global_only')
    def test_a2_mixed(self):
        self.assertEqual(a.evidence(.8,125,None,True),'partial_floor')
        self.assertEqual(a.evidence(.8,126,[10,20,70,190],True),'box')
        self.assertEqual(a.evidence(.8,126,None,False),'other')
    def test_a3_event(self):
        self.assertEqual(a.intervals([1,1,2,1]),[(0,1,1),(2,2,2),(3,3,1)])
    def test_a3_missing(self):
        self.assertEqual(a.intervals([]),[])
    def test_a4_sequence(self):
        p=dict(sha256='a',sequence=123,camera='video0')
        with self.assertRaises(ValueError):a.verify(124,'video0',p,p)
    def test_a4_swapped(self):
        p=dict(sha256='a',sequence=123,camera='video2')
        with self.assertRaises(ValueError):a.verify(123,'video0',p,p)
    def test_a4_hash(self):
        p=dict(sha256='a',sequence=123,camera='video0')
        with self.assertRaises(ValueError):a.verify(123,'video0',p,dict(p,sha256='b'))
    def test_a5_preserve(self):
        self.assertEqual(a.flags(dict(alarm=True,alarm_reasons=['obstacle','uncertain_person','near_person'])),7)
    def test_a5_unexpected(self):
        with self.assertRaises(ValueError):a.flags(dict(alarm=True,alarm_reasons=['not_known']))
    def test_a6_open_lane_not_pass(self):
        self.assertEqual(a.group(1,True),'static_uniform_review')
        self.assertEqual(a.group(3,True),'human_review')
        self.assertEqual(a.group(5,False),'human_review')
    def test_a7_train_segment(self):
        self.assertEqual(a.split(19,{'train':[[1,55]],'test':[[56,66]]}),'train')
        self.assertEqual(a.split(67,{'train':[[1,55]],'test':[[56,66]]}),'quarantine')
    def test_a8_first_alert(self):
        self.assertEqual(a.review(3,1,1,1),(3,1,'first_only'))
    def test_a8_final_alert(self):
        self.assertEqual(a.review(1,1,1,5),(1,5,'full_only'))
    def test_a8_two_stages(self):
        self.assertEqual(a.review(1,3,3,1),(3,3,'both'))
    def test_a8_static(self):
        self.assertEqual(a.review(1,1,1,1),(1,1,'static'))
