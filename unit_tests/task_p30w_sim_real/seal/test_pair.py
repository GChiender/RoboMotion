from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import seal_session as seal
from pair import check_pair
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/'Tools/p30w_motion'))
import capture


class Pair(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.home=Path(tmp.name)
        self.root=self.home/'recordings'
        self.root.mkdir(mode=0o700)

    def record(self,number,start,mono=None,copy=None,**kw):
        if mono is None:
            mono=start
        name=f'步控_20261212T01020{number}_000000000Z'
        s=self.root/name
        s.mkdir(mode=0o700)
        meta=dict(event='session_start',host_unix_ns=start-1,host_mono_ns=mono-1,
             boot_id='192ec0b4-42ef-4c39-a676-fd3c87752cd2',capture_id=str(number)*32,
             source_kind='real',device='P30W-C0-HW0D3',transport='pinned_ssh',
             urdf='/local/p30w.urdf',urdf_sha256='a'*64,capture_only=True)
        meta.update(kw)
        (s/'session.json').write_text(json.dumps(meta))
        (s/'record.lock').touch()
        (s/'tunnel.jsonl').write_bytes(b'{}\n')
        with redirect_stdout(io.StringIO()),capture.writer_lock(s):
            rec=capture.Recording(s,60,1,clock=lambda:(start,mono))
            try:
                rec.transport(True,'fixture',start+1,mono+1)
                for i,topic in enumerate(capture.REQUIRED,2):
                    rec.sample(start+i,mono+i,topic,b'opaque fixture')
                self.assertEqual(rec.finish('SIGINT',start+100,mono+100),0)
            finally:
                rec.abandon()
        if copy:
            (s/'raw/000001.jsonl.gz').write_bytes((self.root/copy[0]/'raw/000001.jsonl.gz').read_bytes())
        p=self.home/(name+'.json')
        return name,p,seal.process(self.root,name,p,None)

    def test_good_no_decode(self):
        a,b=self.record(1,100),self.record(2,300)
        with patch('gzip.GzipFile',side_effect=AssertionError('must stay opaque')):
            self.assertEqual(check_pair(self.root,a,b),'integrity_only')

    def test_reject_role_reversal_and_reuse(self):
        a,b=self.record(1,100),self.record(2,300)
        for pair in [(b,a),(a,a)]:
            with self.assertRaises(ValueError):
                check_pair(self.root,*pair)

    def test_refuse_contaminated_or_incompatible_pair(self):
        a=self.record(1,100)
        for i,kw in enumerate([dict(capture_only=False),dict(urdf_sha256='c'*64),dict(capture_id='1'*32),
                               dict(copy=a),dict(mono=150)],2):
            b=self.record(i,300,**kw)
            with self.subTest(i=i), self.assertRaises(ValueError):
                check_pair(self.root,a,b)

    def test_verify_both_digests_and_bytes(self):
        a,b=self.record(1,100),self.record(2,300)
        for pair in [((*a[:2],'0'*64),b),(a,(*b[:2],'f'*64))]:
            with self.assertRaises(ValueError):
                check_pair(self.root,*pair)
        (self.root/b[0]/'raw/000001.jsonl.gz').write_bytes(b'modified')
        with self.assertRaises(ValueError):
            check_pair(self.root,a,b)
