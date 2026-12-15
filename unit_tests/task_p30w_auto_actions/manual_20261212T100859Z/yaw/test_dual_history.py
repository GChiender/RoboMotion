import dual, unittest
from test_history import src,ref

class Historical(unittest.TestCase):
    def check(self,name):
        clip=ref['labeled'][name]['clip']
        result=dual.check(src,clip['host_bounds'])
        self.assertEqual(len(result['comparison']),1)
        q=result['comparison'][0]
        self.assertGreater(q['paired']['same_board_ns'],900)
        self.assertEqual(q['paired']['different_payload'],0)
        self.assertEqual(q['command_board_ns'],clip['command_board_ns'])
        r=result['direct']['turns'][0]
        self.assertIsNotNone(r['measured_deg'])
        self.assertAlmostEqual(r['measured_deg'],clip['local_degrees'],delta=.2)
        print(name,'parent and direct',result['parent']['turns'][0]['measured_deg'],r['measured_deg'],q)
    def test_old_left(self): self.check('原地左旋_001')
    def test_old_right(self): self.check('原地右旋_001')
