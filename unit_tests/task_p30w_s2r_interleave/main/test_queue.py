import unittest
from unittest.mock import patch
from s2r_interleave import queue as q
class Queue(unittest.TestCase):
    def test_parse(self):
        sites=['V702','V703']
        self.assertEqual(q.parse(['V702=overlap15'],sites),{'V702':'overlap15'})
        for args in [[],['V701=overlap15'],['V702=live'],['V702=overlap15']*2,['V702=serial15']]:
            with self.assertRaises(ValueError):q.parse(args,sites)
    def test_receipts(self):
        sites=['V702','V703']
        def accepted(tag,s):
            return (dict(site=s,profile='pauseC',visits='0',complete='0',qualified='0',
                restarts='0',first_unknown_ms='',mode='hybrid',trace='00',reason='image_deadline',
                pending_capture='0',fault_ms='9460',alert_ms=''),[])
        with patch.object(q,'profile',side_effect=accepted) as spy:
            out=q.execute(dict.fromkeys(sites,'overlap10'),sites)
            self.assertEqual(spy.call_count,1)
            self.assertEqual((out['state'],out['pending']),('REVIEW',['V703']))
            self.assertFalse(out['device'] or out['authorized'] or out['hardware_verified'])
    def test_tamper(self):
        with patch.object(q,'profile',side_effect=ValueError('mismatch')):
            out=q.execute({'V702':'overlap15'},['V702'])
            self.assertEqual(out['error']['kind'],'ValueError')
            self.assertEqual(out['state'],'REVIEW')
