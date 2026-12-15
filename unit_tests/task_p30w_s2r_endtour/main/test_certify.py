import numpy as np
from unittest import TestCase
from s2r_endtour import certify,score,merge
class Guard(TestCase):
    def test_late_pulse(self):
        obs=np.zeros((16,20));req=np.zeros((16,3));cmd=req.copy()
        certify.controls(obs,req,cmd)
        cmd[6,0]=.01
        with self.assertRaises(ValueError):certify.controls(obs,req,cmd)
    def test_no_permission(self):
        obs=np.zeros((16,20));req=np.zeros((16,3));cmd=req.copy()
        obs[6,17]=1
        with self.assertRaises(ValueError):certify.controls(obs,req,cmd)
    def test_held(self):
        packet=score.load(score.HERE/'逐场/legacy_V708.json')
        certify.packet(packet,'legacy','V708')
        packet[0][0].update(complete=2,outcome='image_deadline')
        with self.assertRaises(ValueError):certify.packet(packet,'legacy','V708')
        with self.assertRaises(ValueError):merge.recovery([dict(packet[0][0],arm='full')])
    def test_accepted(self):
        packet=score.load(score.HERE/'逐场/legacy_V702.json')
        certify.packet(packet,'legacy','V702')
        packet[2][-1]['accepted']=0
        with self.assertRaises(ValueError):certify.packet(packet,'legacy','V702')
    def test_deadline(self):
        self.assertEqual(certify.expires(900051242000,2334),900300)
        self.assertEqual(certify.expires(900050000000,0),900300)
        self.assertEqual(certify.expires(900040000000,1),900280)
