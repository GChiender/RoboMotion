from unittest.mock import patch
from pathlib import Path
import unittest
from s2r_gapstudy.dispatch import order, execute, dispatch,validate
class Queue(unittest.TestCase):
    def test_scope(self):
        for commands in [[],['V701=drive'],['V702=bad'],['V702=pauseC','V702=drive'],['F01=native']]:
            with self.assertRaises(ValueError):order(commands)
    def test_python_entry(self):
        with patch.object(dispatch,'submit') as request:
            with self.assertRaises(ValueError):execute({'V701':'pauseC'})
            request.assert_not_called()
    def test_mixed(self):
        out=execute(order(['V702=pauseC','V703=drive','V704=pauseC']))
        self.assertEqual((out['state'],out['pending']),('REVIEW',['V704']))
        self.assertEqual([r['terminal'] for r in out['results']],['complete','board_imu'])
        self.assertEqual(out['results'][0]['approved'],3)
        self.assertFalse(out['live_provider'] or out['device'] or out['authorized'])
    def test_missing(self):
        with patch.object(dispatch,'submit',side_effect=FileNotFoundError):
            out=execute({'V702':'pauseC','V703':'drive'})
        self.assertEqual(out['error'],dict(site='V702',kind='FileNotFoundError'))
        self.assertEqual(out['pending'],['V703'])
        self.assertFalse(out['authorized'])
    def test_bad_trace(self):
        with self.assertRaises(ValueError):validate({'v':1,'x':None},{'v':'2','x':''})
        validate({'v':1,'x':None},{'v':'1','x':''})
