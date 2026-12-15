import unittest

from s2r_recheck.recover_audit import check_order


class Audit(unittest.TestCase):
    def setUp(self):
        self.events = [dict(ms=0, status='ACCEPTED',action_id='p:P30W:1:0:0',index=0),
                       dict(ms=200, status='ACCEPTED',action_id='p:P30W:2:0:0',index=0)]
        self.receipts = [dict(ms=300,index=0,id='p:P30W:2:0:0',accepted=True)]

    def test_retired_id(self):
        self.receipts[0]['id']='p:P30W:1:0:0'
        with self.assertRaises(ValueError):
            check_order(self.events,self.receipts,1)

    def test_no_skip(self):
        self.receipts[0]['index']=1
        with self.assertRaises(ValueError):
            check_order(self.events,self.receipts,2)

    def test_no_duplicate(self):
        self.receipts.append(self.receipts[0].copy())
        with self.assertRaises(ValueError):
            check_order(self.events,self.receipts,2)

    def test_same_index_new_id(self):
        self.assertEqual(check_order(self.events,self.receipts,1),1)
