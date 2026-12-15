import unittest
from review import *
class Old(unittest.TestCase):
    def test_first_closed_shard(self):
        path=pf.ROOT/'raw/000001.jsonl.gz'
        counters=Counter()
        bounds={}
        for row in p.packets([path],None,None,bounds,counters):pass
        cap={'start_mono_ns':bounds['first_closed_mono_ns'],'stop_mono_ns':bounds['last_closed_mono_ns'],
             'frames':dict(counters),'reason':'regression','queue_loss_by_topic':{}}
        ss={'capture_id':pf.IDENTITY}
        streams,counts,cmds=scan(pf.ROOT,0,cap,ss,[path])
        self.assertEqual(spans(cmds),[])
        self.assertEqual(counts['stream']['state']['status'],[4096])
        self.assertEqual(counts['stream']['state']['errors'],[0])
        self.assertTrue(19.9<counts['windows']['three']['longest_s']<=20.1)
        self.assertTrue(all(not st.events for st in streams.values()))
