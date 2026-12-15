import unittest
from copy import deepcopy
from s2r_endtour.clock_predict import shifted
from s2r_endtour.clock_core import digest

def item(i=1):
    return [dict(valid=False),dict(
        people=[dict(track_id=i,trail=[1,42],score=.8)],
        occupancy=[dict(evidence=dict(lane10=dict(track_id=i,count=1)))],
        detections=[dict(track_id=i,trail=[1,42]),dict(count=1)],
        untouched=dict(track_id=1))]

class Prediction(unittest.TestCase):
    def test_three_refs_no_other_change(self):
        record=item()
        self.assertEqual(shifted(record,1179),item(1180))
        self.assertEqual(record,item())
        self.assertEqual(digest(shifted(record,1179)),digest(item(1180)))
    def test_reject_incoherent(self):
        for k in ['detections','occupancy']:
            record=item()
            ptr=record[1][k][0]
            if k=='occupancy':ptr=ptr['evidence']['lane10']
            ptr['track_id']=2
            with self.assertRaises(ValueError):shifted(record,1179)
    def test_box_rewrite(self):
        x=item()
        x[1]['detections'][0]['trail'][1]+=1
        with self.assertRaises(ValueError):shifted(x,1179)
    def test_exact_int(self):
        for n in [True,0,1.,-1]:
            with self.assertRaises(ValueError):shifted(item(n),1179)
            with self.assertRaises(ValueError):shifted(item(),n)
    def test_empty(self):
        x=[{},dict(people=[],occupancy=[],detections=[])]
        self.assertEqual(shifted(deepcopy(x),1179),x)
