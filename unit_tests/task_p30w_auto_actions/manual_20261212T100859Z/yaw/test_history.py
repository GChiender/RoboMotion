import unittest
import yaw

ref=yaw.read(yaw.HERE.parents[1]/'angle_inventory/result.json')
src=yaw.Path(ref['source'])
class History(unittest.TestCase):
    def check(self,name):
        clip=ref['labeled'][name]['clip']
        report=yaw.collect(src,src/'定向遥测实录',*clip['host_bounds'])
        self.assertEqual(len(report['turns']),1)
        r=report['turns'][0]
        print(name,r)
        self.assertEqual(r['command_host_ns'],clip['command_host_ns'])
        self.assertEqual(r['command_board_ns'],clip['command_board_ns'])
        self.assertIsNotNone(r['measured_deg'])
        self.assertAlmostEqual(r['measured_deg'],clip['local_degrees'],delta=.2)
    def test_left(self): self.check('原地左旋_001')
    def test_right(self): self.check('原地右旋_001')
