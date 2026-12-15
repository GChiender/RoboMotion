from s2r_sameworld.history_delta import compare
import unittest

def output(i,motion=2.1):
    return [{'valid':True},{'people':[{'track_id':i,'motion':{'speed':motion}}],
            'occupancy':[{'evidence':{'lane10':{'track_id':i}}}]}]

class LabelChange(unittest.TestCase):
    def test_reference_can_be_restored(self):
        v=compare(output(23),output(5),{23:5})
        self.assertFalse(v['identical'])
        self.assertTrue(v['remapped'])
        self.assertEqual(v['fields'],{'decision.people[].track_id':1,'decision.occupancy[].evidence.lane10.track_id':1})

    def test_wrong_rename(self):
        self.assertFalse(compare(output(23),output(5),{23:6})['remapped'])

    def test_motion_not_hidden(self):
        v=compare(output(23,1.1),output(5),{23:5})
        self.assertFalse(v['remapped'])
        self.assertIn('decision.people[].motion.speed',v['fields'])

    def test_untrusted_location(self):
        a=output(23);b=output(5)
        a[0]['track_id']=23;b[0]['track_id']=5
        self.assertFalse(compare(a,b,{23:5})['remapped'])

    def test_type_sensitive(self):
        a,b=output(4,2),output(4,2.)
        v=compare(a,b,{4:4})
        self.assertIn('decision.people[].motion.speed',v['fields'])
        self.assertFalse(v['remapped'])

    def test_missing_node(self):
        a=output(3);b=output(4)
        b[1]['people']=[]
        v=compare(a,b,{3:4})
        self.assertFalse(v['remapped'])
        self.assertIn('decision.people.length',v['fields'])

    def test_bad_rename(self):
        for mapping in ({1:2,3:2},{1:-13},{True:15}):
            with self.subTest(mapping=mapping):
                with self.assertRaises(ValueError):compare(output(1),output(2),mapping)
