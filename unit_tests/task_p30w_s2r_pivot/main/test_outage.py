import unittest
from s2r_pivot.outage import verify_tail
class Timeout(unittest.TestCase):
    def test_reconnect(self):
        def row(i):
            return dict(ms=200*i,observations=dict(connected=i>=1),permit=False,status='REVIEW',index=5,
                  reason='lost_connected',complete=False,done=False,effects=['STOP','ALERT'])
        rows=[row(i) for i in range(36)]
        verify_tail(rows,0,5,200)
        for field,value in [('permit',True),('index',6),('done',True),('observations',{'connected':False})]:
            with self.assertRaises(ValueError):verify_tail(rows[:-1]+[dict(rows[-1],**{field:value})],0,5,200)
        with self.assertRaises(ValueError):verify_tail(rows[1:],0,5,200)
