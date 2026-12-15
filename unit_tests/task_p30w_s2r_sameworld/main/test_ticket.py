import unittest
from s2r_sameworld.ticket import accepted
def data():
    e=dict(complete=True,status='COMPLETED',stop=True,local_fault=None,current_clear=True,proof='fresh',
           permit=False,ms=10000,em=.04,ed=2.,done=True,action={'skill':'return_home'})
    a=[dict(action_id='id'+str(i),ms=2000*i,predicted='normal',station=i) for i in range(1,4)]
    r=[dict(accepted=True,id='id'+str(i),index=i-1,ms=1400+i*2000) for i in range(1,4)]
    r.append(dict(accepted=True,id='home',index=3,ms=10000))
    return e,a,r
class Ticket(unittest.TestCase):
    def test_handoff(self):
        e,a,r=data()
        self.assertTrue(accepted(e,a,r,4,True))
        self.assertFalse(accepted(e,a,r,4,False))
    def test_contact(self):
        e,a,r=data()
        for v in [a[:-1],a[::-1],[a[0],a[1],dict(a[2],action_id=a[0]['action_id'])]]:
            self.assertFalse(accepted(e,v,r,4,True))
        for k,v in dict(ms=5000,accepted=1,id='stale').items():
            self.assertFalse(accepted(e,a,[r[0],dict(r[1],**{k:v}),*r[2:]],4,True))
    def test_home(self):
        e,a,r=data()
        for k,v in dict(em=.081,ed=5.01,proof='stale',stop=1,permit=True,current_clear=False,
                        done=0,local_fault='blocked',action={'skill':'inspect'}).items():
            self.assertFalse(accepted(dict(e,**{k:v}),a,r,4,True))
