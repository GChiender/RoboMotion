import unittest
from s2r_jointpatrol import agent

class Dispatch(unittest.TestCase):
    def test_reject_ambiguous_task(self):
        with self.assertRaises(ValueError):agent.select([['b','s']]*2,'s','b')
    def test_not_a_directory(self):
        with self.assertRaises(ValueError):agent.read('../')
    def test_reject_missing_world(self):
        with self.assertRaises(ValueError):agent.select([['b','s']],'w','b')
    def test_false_approval(self):
        r={'complete':'1','alarm_signed':'1','panels':'2','passed':'1'}
        self.assertFalse(agent.accepted(r))
    def test_unreturned(self):
        r={'complete':'0','alarm_signed':'0','panels':'3','passed':'1'}
        self.assertFalse(agent.accepted(r))
    def test_local_success_alone_does_not_grant(self):
        record=dict(complete='1',alarm_signed='0',panels='3',passed='1',graph8='0',alert8='0',entered='1',strict500='1')
        self.assertFalse(agent.accepted(record))
        self.assertTrue(agent.accepted(dict(record,graph8='1',alert8='1')))
        self.assertFalse(agent.accepted(dict(record,graph8='1',alert8='1',strict500='0')))
