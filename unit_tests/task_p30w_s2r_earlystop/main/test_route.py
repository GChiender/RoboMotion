import unittest
from s2r_earlystop import agent,grade

class OfflineTest(unittest.TestCase):
    def test_target(self):
        row=['return_early_direct','V909','avoid_left']
        self.assertEqual(agent.select([row],'V909',row[0]),0)
        for rows in ([],[row,row],[['other','V909','avoid_left']]):
            with self.assertRaises(ValueError):agent.select(rows,'V909',row[0])

    def test_no_arbitrary_inputs(self):
        with self.assertRaises(ValueError):agent.read('../原段')

    def test_timeout_is_exclusive(self):
        self.assertEqual(list(map(grade.check_time,[None,-1,0,7999,8000])),[0,0,1,1,0])

    def test_invalid_receipt(self):
        with self.assertRaises(ValueError):
            agent.validate('面板',{'group':'面板','device':True,'files':{},'missions':40})
        with self.assertRaises(ValueError):
            agent.validate('面板',{'group':'面板','device':False,'files':{},'missions':40})
