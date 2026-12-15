import fcntl
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest

PROGRAM=Path(__file__).resolve().parents[2]/'Tools/p30w_motion/分动作采集.py'
def call(*args):
    return subprocess.run(['/usr/bin/python3',str(PROGRAM),*map(str,args)],capture_output=True,text=True)

class ActionCLI(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.s=Path(tmp.name)
        self.mono=time.monotonic_ns()
        self.meta=dict(boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),capture_id='run-1',device='P30W-C0-HW0D3',source_kind='real')
        self.put('session.json',self.meta)
        self.put('capture.json',dict(state='recording',ready=True,transport_up=True,updated_mono_ns=self.mono,last_seen_mono_ns={t:self.mono for t in ['latentos/imu','latentos/joint_state','latentos/joint_command_mit']}))
        lock=(self.s/'record.lock').open('a');self.addCleanup(lock.close);fcntl.flock(lock,fcntl.LOCK_EX)
        for camera in ('video0','video2'):
            self.put('同步影像/'+camera+'/0000001.jsonl',dict(host_rx_mono_ns=self.mono,jpeg_markers=True,board_unix_ns=1))
    def put(self,key,val):
        path=self.s/key;path.parent.mkdir(exist_ok=True,parents=True)
        path.write_text(json.dumps(val)+'\n')
    def prove(self):
        self.put('三路严格稳定监测/当前状态.json',dict(telemetry_fresh=True,ready_60s=True,window_s=60.2,session_id='run-1',checked_unix_ns=time.time_ns()))
        self.put('三路严格稳定监测/通过_1.json' ,dict(ok=True,window_s=60.2,session_id='run-1',host_boot_id=self.meta['boot_id'],checked_unix_ns=time.time_ns(),stats={k:dict(last_host_ns=self.mono) for k in ('imu','state','target')}))
    def test_list(self):
        r=call('--list');self.assertEqual(r.returncode,0,r.stderr)
        for a in ('左横移','右横移','前进','后退','原地左旋','原地右旋','行进左转','行进右转'):
            self.assertIn(a,r.stdout)
    def test_gate(self):
        r=call('--session',self.s,'--start','前进');self.assertNotEqual(r.returncode,0)
        self.assertIn('60 秒',r.stderr);self.assertFalse((self.s/'markers.jsonl').exists())
    def test_repetition_and_concurrent_open(self):
        self.prove()
        for i in (1,2):
            r=call('--session',self.s,'--start','前进');self.assertEqual(r.returncode,0,r.stderr)
            self.assertNotEqual(call('--session',self.s,'--start','右横移').returncode,0)
            r=call('--session',self.s,'--end');self.assertEqual(r.returncode,0,r.stderr)
        rows=[json.loads(l) for l in (self.s/'markers.jsonl').read_text().splitlines()]
        self.assertEqual([r['name'] for r in rows],['前进_001']*2+['前进_002']*2)
    def test_first_action_waits_if_window_ended(self):
        self.prove();self.put('三路严格稳定监测/当前状态.json',{})
        self.assertNotEqual(call('--session',self.s,'--start','前进').returncode,0)
        self.assertFalse((self.s/'markers.jsonl').exists())
    def test_old_proof_after_disconnect(self):
        self.prove();self.put('三路严格稳定监测/当前状态.json',{});self.put('events.jsonl',dict(event='transport_down',host_mono_ns=self.mono+1))
        self.assertNotEqual(call('--session',self.s,'--start','前进').returncode,0)
        self.assertFalse((self.s/'markers.jsonl').exists())

if __name__=='__main__':unittest.main()
