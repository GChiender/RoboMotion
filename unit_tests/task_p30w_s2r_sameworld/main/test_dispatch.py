from contextlib import closing
import unittest
from s2r_sameworld.proposals import dc,proposals
class RealEngine(unittest.TestCase):
    def step(self,ts):
        t=412400
        obs=dict(robot='P30W',event_id=f't{t}',kind='corridor',t_ms=t,fresh=True,pose_ok=True,depth_ok=True,visible=True,person=False,occupied=False,healthy=True,connected=True,estop=False,stopped=True)
        with dc.dispatch.tracing_context(enabled=False),closing(dc.dispatch.Dispatch('continuation',':memory:',[4,4,4,4])) as d:
            return d._graph.step(dict(obs=obs,models=proposals('gpt','normal',d._graph.key,d.steps,ts)))
    def test_refuse_prior(self):
        for stamp in (0,412200,412600):
            z=self.step(stamp)
            self.assertNotEqual(z['status'],'QUEUED')
            self.assertEqual(z['model']['attempts'][0]['status'],dc.INVALID['wrong_request'])
    def test_current(self):
        self.assertEqual(self.step(412400)['status'],'QUEUED')
