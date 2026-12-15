import unittest
from s2r_sweep import decision as d
from unittest.mock import patch

class Queue(unittest.TestCase):
    def test_inputs(self):
        for site,pose,key in [('R501',[1.8,5.6,0.],'UNKNOWN'),('S601',[1.9,5.6,0.],'HOME_POSITION'),
           ('S601',[1.8,5.6,5.1],'HOME_HEADING'),('S601',[1.8,5.6,float('nan')],'INVALID_POSE'),
           ('S601',[1.8,5.6],'INVALID_POSE')]:
            r=d.request(site,pose)
            self.assertEqual(r['reason'],key)
            self.assertFalse(r['device'] or r['started'])
    def test_offline(self):
        with patch.object(d,'evidence',return_value=('OFFLINE_ONLY','gpt')):
            r=d.request('S601',[1.8,5.6,359.9])
            self.assertEqual(r['result'],'OFFLINE_ONLY')
            self.assertFalse(r['device'] or r['started'])
    def test_changed(self):
        with patch.object(d,'evidence',side_effect=ValueError):
            self.assertEqual(d.request('S601',[1.8,5.6,0.])['reason'],'EVIDENCE')
