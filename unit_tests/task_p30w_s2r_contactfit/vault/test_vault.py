from s2r_contactfit.vault import verified
import unittest

class Evidence(unittest.TestCase):
    def setUp(self):
        self.values=dict(site='P129',model='sr9',strict=0,trace='a'*64,steps=0,tasks=24,signed=0,reason='drift_displacement')
        self.receipt=dict(offline=True,matching=True,site='P129',mode='gpt',arm='base',summary=self.values,status='待复核',acks=[],photos=[])
    def test_positive(self):self.assertTrue(verified(self.receipt,self.values,False))
    def test_original_hidden(self):
        self.assertTrue(verified(dict(self.receipt,matching=False),self.values,True))
    def test_false_positive(self):self.assertFalse(verified(self.receipt,self.values,True))
    def test_exact_event(self):self.assertFalse(verified(self.receipt,dict(self.values,trace='b'*64),False))
    def test_status(self):self.assertFalse(verified(dict(self.receipt,status='完成'),self.values,False))
    def test_acks(self):self.assertFalse(verified(dict(self.receipt,acks=[{}]),self.values,False))
    def test_wrong_model(self):self.assertFalse(verified(self.receipt,dict(self.values,model='fit1'),False))
    def test_wrong_site(self):self.assertFalse(verified(dict(self.receipt,site='P121'),self.values,False))
    def test_not_simulated(self):self.assertFalse(verified(dict(self.receipt,offline=False),self.values,False))
