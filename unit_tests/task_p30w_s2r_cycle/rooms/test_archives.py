"""Mutate a copy in memory only, using the real traces for the remaining evidence."""
from pathlib import Path
import gzip
import io
import json
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'Tools/p30w_motion'))
from s2r_cycle import inspect_rooms as audit

BASE=Path.home()/'Workspace/RoboDog/实验/P30W_Agent巡检'
CASE=BASE/'采样时差_巡检36_01'
MAP=BASE/'巡检30_20261212_01/调度验证_v1/P01/map.json'


@unittest.skipUnless((CASE/'P01.json.gz').is_file() and MAP.is_file(), 'local offline evidence unavailable')
class ArchiveTest(unittest.TestCase):
    def setUp(self):
        self.m=audit.read(MAP)
        self.r=audit.read(CASE/'P01.json')
        with gzip.open(CASE/'P01.json.gz') as f:
            self.trace=json.load(f)

    def rejects(self,reason):
        with patch.object(audit.gzip,'open',return_value=io.StringIO(json.dumps(self.trace))):
            with self.assertRaisesRegex(ValueError,reason):
                audit.verify(CASE,self.m,self.r)

    def test_early_release(self):
        self.trace['events'][6]['permit']=True
        self.rejects('permit')

    def test_false_stop(self):
        self.trace['events'][3]['stop']=True
        self.rejects('event time/stop')

    def test_reused_receipt(self):
        self.trace['feedback'][1]['id']=self.trace['feedback'][0]['id']
        self.rejects('receipt identity')

    def test_missing_occlusion(self):
        self.trace['events'][6]['signal']['visible']=True
        self.rejects('crossing signal')

    def test_wrong_image(self):
        with patch.object(audit.Image,'open',return_value=audit.Image.new('RGB',(192,116),'red')):
            with self.assertRaisesRegex(ValueError,'image result'):
                audit.verify(CASE,self.m,self.r)
