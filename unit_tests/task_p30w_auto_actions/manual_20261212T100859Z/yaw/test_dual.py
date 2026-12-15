import unittest
import numpy as np
import dual

class Tests(unittest.TestCase):
    def test_pair(self):
        t=np.array([100,200,300])
        t2=np.array([200,300,400])
        r=dual.pair(t,t+30000000,np.array([b'A',b'B',b'C']),
                    t2,t2+2000000,np.array([b'B',b'X',b'Z']))
        self.assertEqual(r.get('same_board_ns'),2)
        self.assertEqual(r['different_payload'],1)
        self.assertEqual(r['parent_minus_direct_median_ms'],28)
    def test_edges(self):
        data=np.array([(0,i,10**18+i*5000000,1,1,1,10**12+i*5000000)
                       for i in (1,2,4)],dtype=dual.DTYPE)
        r=dual.edge_issues(data,0)
        self.assertEqual(len(r),1)
        self.assertEqual(r[0]['sequence_step'],2)
        data[2]['sequence']=3
        self.assertEqual(dual.edge_issues(data,0),[])
