from contextlib import redirect_stdout, redirect_stderr
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest

import seal_session as seal


class RawSeal(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(tmp.cleanup)
        self.home=Path(tmp.name)
        self.root=self.home/'captures'
        self.root.mkdir(mode=0o700)
        self.name='步控_20261211T092739_087264209Z'
        self.session=self.root/self.name
        self.session.mkdir(mode=0o700)
        self.raw=self.session/'raw'
        self.raw.mkdir(mode=0o700)
        self.out=self.home/'manifest.json'
        self.one=self.raw/'000001.jsonl.gz'
        self.one.write_bytes(b'opaque-sensor-frame')
        (self.raw/'000002.jsonl.gz').write_bytes(b'another-private-frame')
        self.topics=['latentos/imu','latentos/joint_state','latentos/joint_command_mit']
        self.metadata=dict(event='session_start',host_unix_ns=10,host_mono_ns=20,
            boot_id='192ec0b4-42ef-4c39-a676-fd3c87752cd2',capture_id='9'*32,source_kind='real',
            device='P30W-C0-HW0D3',transport='pinned_ssh',urdf='/private/p30w_c0_hw0d3.urdf',urdf_sha256='a'*64)
        self.capture=dict(state='completed',schema_version=1,ready=False,closed_segments=2,
            start_mono_ns=21,start_unix_ns=11,stop_mono_ns=31,stop_unix_ns=21,updated_mono_ns=31,
            frames=dict.fromkeys(self.topics,10),queue_loss_by_topic={},reason='SIGINT',
            last_seen_mono_ns=dict.fromkeys(self.topics,30),transport_up=True,silent_topics=[],missing_topics=[])
        self.start=dict(event='capture_start',host_mono_ns=21,host_unix_ns=11,required_topics=self.topics)
        self.end=dict(event='capture_stop',host_mono_ns=31,host_unix_ns=21,state='completed',reason='SIGINT')
        for lock in ['record.lock','capture-writer.lock']:
            (self.session/lock).touch()
        (self.session/'tunnel.jsonl').write_bytes(b'{}\n')
        self.write_meta()

    def write_meta(self):
        for name,data in [('session.json',self.metadata),('capture.json',self.capture)]:
            (self.session/name).write_text(json.dumps(data))
        (self.session/'events.jsonl').write_text(json.dumps(self.start)+'\n'+json.dumps(self.end)+'\n')

    def invoke(self,sha=None,name=None,out=None,expected=2):
        cmd=['seal' if sha is None else 'verify',name or self.name,str(out or self.out)]
        if sha is not None:
            cmd+=['--sha256',sha]
        stdout,stderr=io.StringIO(),io.StringIO()
        with redirect_stdout(stdout),redirect_stderr(stderr):
            code=seal.main(cmd,root=self.root)
        self.assertEqual(code,expected,stderr.getvalue())
        text=stdout.getvalue()+stderr.getvalue()
        for forbidden in ['opaque-sensor-frame','another-private-frame',self.name,'/private','9'*32]:
            self.assertNotIn(forbidden,text)
        if expected:
            self.assertEqual(stdout.getvalue(),'')
        return stdout.getvalue().strip()

    def create(self):
        digest=self.invoke(expected=0)
        self.assertEqual(digest,hashlib.sha256(self.out.read_bytes()).hexdigest())
        return digest

    def test_uninterpreted_bytes_external_digest(self):
        (self.session/'同步影像').symlink_to(self.home)
        os.mkfifo(self.session/'ignored')
        digest=self.create()
        info=json.loads(self.out.read_bytes())
        self.assertEqual(info['capture_id'],self.metadata['capture_id'])
        self.assertEqual(info['scope'],'integrity_only')
        self.assertEqual(info['files']['raw/000001.jsonl.gz']['sha256'],hashlib.sha256(self.one.read_bytes()).hexdigest())
        self.assertNotIn('/private',self.out.read_text())
        self.assertNotIn('opaque-sensor-frame',self.out.read_text())
        self.assertEqual(self.out.stat().st_mode & 0o777,0o600)
        self.assertEqual(self.invoke(digest,expected=0),'OK')

    def test_refuse_without_trusted_digest_or_on_manifest_replacement(self):
        digest=self.create()
        self.invoke('a'*64)
        self.out.write_bytes(b'{"files":{"../../video":true}}')
        self.invoke(digest)
        self.invoke(hashlib.sha256(self.out.read_bytes()).hexdigest())

    def test_raw_bytes_or_membership_change(self):
        digest=self.create()
        original=self.one.read_bytes()
        self.one.write_bytes(b'x'*len(original))
        self.invoke(digest)
        self.one.unlink()
        self.invoke(digest)
        self.one.write_bytes(original)
        (self.raw/'000003.jsonl.gz').write_bytes(b'extra')
        self.invoke(digest)

    def test_log_change_and_new_optional_marker(self):
        digest=self.create()
        (self.session/'markers.jsonl').write_text('added')
        self.invoke(digest)
        (self.session/'markers.jsonl').unlink()
        (self.session/'tunnel.jsonl').write_text('changed')
        self.invoke(digest)

    def test_recording_or_missing_lock(self):
        for lock in ('record.lock','capture-writer.lock'):
            with (self.session/lock).open('rb') as f:
                fcntl.flock(f,fcntl.LOCK_EX)
                self.invoke()
        (self.session/'record.lock').unlink()
        self.invoke()
        self.assertFalse(self.out.exists())

    def test_untrusted_terminal_state(self):
        original=self.capture.copy()
        for change in [dict(state='recording'),dict(state='failed'),dict(state='incomplete'),
                       dict(closed_segments=1),dict(ready=True),dict(queue_loss_by_topic={'imu':1}),
                       dict(frames={}),dict(stop_mono_ns=21),dict(reason='parent_lost')]:
            self.capture=dict(original,**change)
            self.write_meta()
            self.invoke()
        self.capture=original
        self.end['host_unix_ns']=99
        self.write_meta()
        self.invoke()
        (self.session/'events.jsonl').unlink()
        self.invoke()

    def test_reject_children_and_identity_errors(self):
        original=self.metadata.copy()
        for change in [dict(parent_capture_id='a'*32),dict(parent_session='/other'),dict(device='P30'),
                       dict(source_kind='external'),dict(transport='test'),dict(capture_id='../capture'),
                       dict(urdf_sha256='invalid'),dict(urdf='/a/../b.urdf')]:
            self.metadata=dict(original,**change)
            self.write_meta()
            self.invoke()

    def test_missing_skipped_partial_or_empty_shard(self):
        self.one.rename(self.raw/'000003.jsonl.gz')
        self.invoke()
        (self.raw/'000003.jsonl.gz').rename(self.one)
        extra=self.raw/'000003.jsonl.gz.partial'
        extra.touch()
        self.invoke()
        extra.unlink()
        self.one.write_bytes(b'')
        self.invoke()

    def test_symlink_hardlink_or_pipe(self):
        outsider=self.home/'other'
        self.one.rename(outsider)
        self.one.symlink_to(outsider)
        self.invoke()
        self.one.unlink()
        os.link(outsider,self.one)
        self.invoke()
        self.one.unlink()
        os.mkfifo(self.one)
        self.invoke()

    def test_directory_and_meta_redirect(self):
        p=self.session/'events.jsonl'
        p.rename(self.home/p.name)
        p.symlink_to(self.home/p.name)
        self.invoke()
        p.unlink()
        (self.home/p.name).rename(p)
        self.raw.rename(self.home/'raw')
        self.raw.symlink_to(self.home/'raw')
        self.invoke()
        self.session.rename(self.home/self.name)
        self.session.symlink_to(self.home/self.name)
        self.invoke()

    def test_paths_and_overwrite(self):
        self.invoke(name='../captures/'+self.name)
        self.invoke(name=str(self.session))
        self.invoke(out=self.session/'attempt')
        self.invoke(out=self.home/'folder'/'..'/'attempt')
        alias=self.home/'alias'
        alias.symlink_to(self.home)
        self.invoke(out=alias/'out')
        self.out.write_bytes(b'already present')
        self.invoke()
        self.assertEqual(self.out.read_bytes(),b'already present')
        self.assertFalse((self.session/'attempt').exists())

    def test_refuse_shared_session_permissions(self):
        self.session.chmod(0o777)
        self.invoke()
