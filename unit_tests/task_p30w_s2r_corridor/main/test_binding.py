import unittest
from s2r_corridor.records import binding

class Binding(unittest.TestCase):
    def setUp(self):
        self.c=dict(station=1,action_id='a',ms=400)
        self.log=dict(tasks=[[0,[1.,0.],0.,True]],replies=[],
                      events=[dict(status='ACCEPTED',action_id='a',index=0,ms=200),
                              dict(status='REVIEW',action_id='a',index=0,ms=800)])

    def test_unconsumed(self):
        self.assertTrue(binding(self.c,self.log))

    def test_wrong_station(self):
        self.c['station']=2
        self.assertFalse(binding(self.c,self.log))

    def test_rejected_before_photo(self):
        self.c['ms']=801
        self.assertFalse(binding(self.c,self.log))

    def test_wrong_task(self):
        self.log['tasks'][0][-1]=False
        self.assertFalse(binding(self.c,self.log))

    def test_silent_missing(self):
        self.log['events'].pop()
        self.assertFalse(binding(self.c,self.log))

    def test_signed_after_photo(self):
        self.log['events'].pop()
        self.log['replies']=[dict(id='a',index=0,ms=800,accepted=True)]
        self.assertTrue(binding(self.c,self.log))

    def test_signed_before_photo(self):
        self.log['replies']=[dict(id='a',index=0,ms=300,accepted=True)]
        self.assertFalse(binding(self.c,self.log))
