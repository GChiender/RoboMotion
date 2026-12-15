import unittest
from unittest.mock import patch
from s2r_station import agent as a
class Queue(unittest.TestCase):
 def test_bad_job(self):
    with patch.object(a,'launch') as launch:
        for plan in ([],['K601']*2,['K601','K602'],['../../']):
            with self.assertRaises(ValueError):a.schedule('hybrid',plan)
        for mode,event in [('live','ok'),('gpt',''),('gpt','production')]:
            with self.assertRaises(ValueError):a.schedule(mode,['K601'],event)
        launch.assert_not_called()
 def good(self,s='K601'):
    return dict(site=s,provider='gpt',event='ok',passed=1,completed=1,stopped=0,alarm_signed=0,observed=3,withheld=0,reproduced=True,device=False)
 def test_unknown(self):
    with patch.object(a,'launch',side_effect=TimeoutError) as f:
        state=a.schedule('hybrid',['K601','K614'])
        self.assertEqual(state['state'],'REVIEW')
        f.assert_called_once_with('hybrid','absent','K601')
 def test_negative(self):
    for x in (dict(alarm_signed=1),dict(site='K614'),dict(reproduced=False),dict(device=True),dict(withheld=1),dict(observed=2),dict(stopped=1),dict(event='common')):
        with patch.object(a,'launch',return_value=self.good()|x) as f:
            self.assertEqual(a.schedule('gpt',['K601','K614'],'ok')['state'],'REVIEW')
            self.assertEqual(f.call_count,1)
 def test_complete(self):
    with patch.object(a,'launch',side_effect=[self.good(),self.good('K614')]):
        self.assertEqual(a.schedule('gpt',['K601','K614'],'ok')['state'],'COMPLETED')
 def test_mandatory_negative(self):
    for event in a.EVENTS.keys()-{'ok'}:
        with patch.object(a,'launch',return_value=self.good()|dict(event=event)):
            self.assertEqual(a.schedule('gpt',['K601'],event)['state'],'REVIEW')
 def test_inspect(self):
    self.assertEqual(len(a.inspect('K632')['approaches']),2)
    with self.assertRaises(ValueError):a.inspect('../')
 def test_fleet_json(self):
    import json
    self.assertEqual(a.fleet(),json.loads((a.HERE/'调度.json').read_text()))
