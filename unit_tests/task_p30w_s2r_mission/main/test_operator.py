import unittest
from s2r_mission import operator as op

class OfflineJob(unittest.TestCase):
    def test_default(self):
        self.assertEqual(op.request('P101'),('P101','hybrid','base'))
    def test_second(self):
        self.assertEqual(op.request('P102','GPTAgent','候选'),('P102','gpt','policy'))
    def test_unknown_provider(self):
        with self.assertRaises(ValueError):op.request('P01','cloud')
    def test_unknown_policy(self):
        with self.assertRaises(ValueError):op.request('P01','混合架构','direct')
    def test_sites(self):
        self.assertEqual(len(op.sites()),100)
        for wrong in ['P49','P80','P00','../P01','P121','P1','p01','P101/','P01\n']:
            with self.assertRaises(ValueError):op.request(wrong)
    def test_receipts(self):
        row=dict(strict=1,signed=3,reason='complete',tasks=9,steps=9)
        self.assertEqual(op.verdict(row),'完成')
        for key,value in dict(strict=0,signed=2,reason='trace_end',steps=8).items():
            self.assertEqual(op.verdict(dict(row,**{key:value})),'待复核')
