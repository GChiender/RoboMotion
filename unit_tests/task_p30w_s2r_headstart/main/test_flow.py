import unittest
from s2r_headstart.flow import schedule
class Flow(unittest.TestCase):
    def schedule(self,dues):
        history=[]
        def wait(t):
            self.at=t
        def recv(i,k):
            history.append((self.at,k))
            return 2*i+k
        def send(i,x):
            history.append((self.at,i+10))
            return x
        return schedule(dues,wait,recv,send),history
    def test_tape(self):
        orders,received=self.schedule([(10,2),(21,25),(30,30)])
        self.assertEqual(orders,[[0,1],[2,3],[4,5]])
        self.assertEqual(received,[(2,1),(10,0),(10,10),(21,0),(25,1),(25,11),(30,0),(30,1),(30,12)])
    def test_no_partial(self):
        with self.assertRaises(ValueError):self.schedule([(1,2),(3,)])
    def test_reorder(self):
        with self.assertRaises(ValueError):self.schedule([(1,5),(4,7)])
    def test_abort(self):
        with self.assertRaises(TimeoutError):schedule([(1,4)],lambda t:None,lambda *_:(_ for _ in ()).throw(TimeoutError()),lambda *_:self.fail())
