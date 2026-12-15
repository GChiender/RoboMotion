import unittest
from s2r_split.timing import gate,chain

class Evidence(unittest.TestCase):
    def test_begin(self):
        previous=dict(age_ns=150000000,feature_ns=101)
        row=dict(decoded_ns=100,resume_ns=101,primary_ns=105,gated=1)
        self.assertEqual(gate(previous,row,True),1)
        for edit in ({'resume_ns':100},{'resume_ns':106},{'gated':0}):
            with self.assertRaises(ValueError):gate(previous,dict(row,**edit),True)
    def test_no_previous(self):
        r=dict(decoded_ns=8,resume_ns=9,primary_ns=15,gated=0)
        self.assertEqual(gate(None,r,True),1)
        with self.assertRaises(ValueError):gate(None,dict(r,gated=1),True)
    def test_propagation(self):
        rows=[dict(age_ns=x) for x in [151000000,121000000,146000000,130000000,125000000]]
        self.assertEqual(chain(rows),[0,1,2,-1,-1])
    def test_restarts(self):
        self.assertEqual(chain([dict(age_ns=150000000)]*2),[0,0])
