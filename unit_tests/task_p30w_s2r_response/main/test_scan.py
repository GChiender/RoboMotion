from unittest import TestCase
from s2r_response.scan import forecast
class Prediction(TestCase):
    def test_freeze_phase(self):
        end,pred=forecast([5,10,266,522,778,1034,1291,1547],1800)
        self.assertEqual(end,1034)
        self.assertEqual(list(pred),[1290,1546])
    def test_no_prefix(self):
        self.assertEqual(forecast([10,266,522,778],2000),(None,[]))
