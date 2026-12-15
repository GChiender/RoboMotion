import unittest
from s2r_margin import patrol
class Runner(unittest.TestCase):
    def test_sandbox(self):
        for site in ['../P04','P00','P0001','P150','p04','P 19']:
            with self.assertRaises(ValueError):patrol.request(site)
        for args in [['P19','live'],['P19','GPTAgent','raw']]:
            with self.assertRaises(ValueError):patrol.request(*args)
    def test_default(self):
        self.assertEqual(patrol.request('P19'),('P19','hybrid','base'))
        self.assertEqual(patrol.request('P19','GPTAgent','直线防滑'),('P19','gpt','common'))
    def test_refusal(self):
        a=dict(trace='hash',reason='complete',strict=1,signed=3,tasks=12,steps=12,end_ms=100)
        b={k:str(v) for k,v in a.items()}
        self.assertEqual(patrol.check(a,b),'完成')
        for k in b:
            self.assertEqual(patrol.check(a,{**b,k:'bad'}),'待复核')
        for k,v in [('strict',0),('reason','trace_end'),('signed',2),('steps',11)]:
            self.assertEqual(patrol.check({**a,k:v},{**b,k:str(v)}),'待复核')
