import unittest
from s2r_sameworld.history_records import parse,offset
from s2r_sameworld.history_delta import digest
from s2r_sameworld.history import canonical

def sample(*ids):
    return [{'valid':False},{'people':[{'track_id':i,'trail':[[4,5]]} for i in ids]}]

class Proof(unittest.TestCase):
    def test_readback(self):
        v=sample(1);k=digest(v)
        self.assertEqual(parse([canonical(v)+'\n'],{k}),{k:v})

    def test_corrupt(self):
        v=sample(1);k=digest(v);s=canonical(v)+'\n'
        for lines in ([],[s,s],[s.replace('1','2')],[s.replace(':',': ')],[s,'{}\n']):
            with self.subTest(lines=lines):
                with self.assertRaises(ValueError):parse(lines,{k})

    def test_shared_offset(self):
        result=offset(sample(32,33),sample(1,2),34,3)
        self.assertEqual([result[k] for k in ['exact','after','shift','n']],[False,True,31,2])

    def test_no_relabelling_to_fit(self):
        for wrong in [sample(31,33),sample(32,34),sample(32),sample(33,32)]:
            with self.subTest(wrong=wrong):
                self.assertFalse(offset(wrong,sample(1,2),34,3)['after'])

    def test_shape_still_matters(self):
        changed=sample(7)
        changed[1]['people'][0]['trail']=[[4,7]]
        self.assertFalse(offset(changed,sample(1),7,1)['after'])

    def test_duplicate(self):
        with self.assertRaises(ValueError):offset(sample(7,7),sample(1,1),7,1)

    def test_invalid_counter(self):
        for a,b,n,m in [(sample(5),sample(3),4,3),(sample(2),sample(6),2,6)]:
            with self.assertRaises(ValueError):offset(a,b,n,m)
