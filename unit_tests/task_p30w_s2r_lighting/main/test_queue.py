import unittest
from s2r_lighting import agent,run,path

class Input(unittest.TestCase):
    def test_routes(self):
        for g in ['空场','后向','单穿']:
            self.assertEqual(agent.spec('原路'+g),(agent.HERE,run,g))
            self.assertEqual(agent.spec('改线'+g),(agent.HERE/'改线',path,g))
    def test_reject_any_unbound(self):
        for label in ['原路../空场','../改线后向','空场','改线单穿/','真机空场','测试','']:
            with self.assertRaises(ValueError):agent.spec(label)
