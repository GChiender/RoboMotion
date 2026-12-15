import unittest
from s2r_contact.rgb_history import compare_prediction
class History(unittest.TestCase):
    def test_missed_alarm_and_geometry(self):
        e=dict(valid=False); d=dict(alarm=True,x=10)
        ref=dict(ego=e,V10=d,fallback=False)
        self.assertTrue(compare_prediction(ref,(e,d),False))
        self.assertFalse(compare_prediction(ref,(e,dict(d,x=11)),False))
        self.assertFalse(compare_prediction(ref,(e,dict(d,alarm=False)),False))
        self.assertFalse(compare_prediction(ref,(e,d),True))
