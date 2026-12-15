from unittest import TestCase
from s2r_scenecam import agent

class Dispatch(TestCase):
    def test_require_unique(self):
        j=[['a','W100']]
        self.assertEqual(agent.select(j,'W100','a'),0)
        for jobs in ([],j+j):
            with self.assertRaises(ValueError):agent.select(jobs,'W100','a')
    def test_no_external_dispatch(self):
        for g in ('真机','../空场','deploy',''):
            with self.assertRaises(ValueError):agent.read(g)
    def test_guard_results(self):
        r={'qualified':'1','device':'0','mission_ok':'1','unknown':'0'}
        self.assertTrue(agent.accepted(r))
        for key in r:
            self.assertFalse(agent.accepted(dict(r,**{key:str(1-int(r[key]))})))
