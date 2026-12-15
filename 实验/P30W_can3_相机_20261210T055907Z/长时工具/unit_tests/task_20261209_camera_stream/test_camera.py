from pathlib import Path
import json,os,socket,subprocess,tempfile,time,unittest,sys
HERE=Path(__file__).parent.resolve()
SCRIPT=HERE.parents[1]/'camera_stream.py'

FAKE="""#!/usr/bin/env python3
import sys,os,time
from pathlib import Path
device='video0' if '/dev/video0' in sys.argv[-1] else 'video2'
assert 'ProxyCommand=false' in sys.argv and 'BatchMode=yes' in sys.argv
assert '-framerate 5 ' in sys.argv[-1]
frame=Path(os.environ['FIX'],device+'.jpg').read_bytes()
for i in range(2):
 sys.stdout.buffer.write(frame[:1]);sys.stdout.buffer.flush();time.sleep(.02)
 sys.stdout.buffer.write(frame[1:]);sys.stdout.buffer.flush()
sys.stdout.buffer.write(frame[:300]);sys.stdout.buffer.flush()
"""

class TestCamera(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(self.tmp.cleanup)
        self.d=Path(self.tmp.name)
        self.sock=self.d/'s'
        f=self.d/'ssh'
        f.write_text(FAKE)
        f.chmod(0o700)
        self.out=self.d/'out'
        self.env=dict(os.environ,PATH=str(self.d)+':'+os.environ['PATH'],FIX=str(SCRIPT.parent.parent/'相机'))

    def bind(self):
        s=socket.socket(socket.AF_UNIX)
        self.addCleanup(s.close)
        s.bind(str(self.sock.relative_to(Path.cwd())))
        return s

    def run_tool(self,seconds):
        return subprocess.Popen([sys.executable,'-B',str(SCRIPT),str(self.sock),str(self.out),str(seconds)],env=self.env)

    def check(self,minimum):
        self.assertTrue(self.out.is_dir(),'no dual camera recording produced')
        for camera in ('video0','video2'):
            src=Path(self.env['FIX'],camera+'.jpg').read_bytes()
            pieces=sorted((self.out/camera).glob('*.mjpg'))
            self.assertGreaterEqual(len(pieces),minimum)
            for f in pieces:
                self.assertEqual(f.read_bytes(),src*2)
                rows=[json.loads(l) for l in f.with_suffix('.jsonl').read_text().splitlines()]
                self.assertEqual(len(rows),2)
                for i,row in enumerate(rows):
                    self.assertEqual(row[2:],[i*len(src),len(src)])
                    self.assertGreater(row[0],10**18)
                    self.assertGreater(row[1],0)
                self.assertLessEqual(rows[0][1],rows[1][1])

    def test_C1_finite(self):
        self.bind()
        self.assertTrue(SCRIPT.is_file(),'no dual camera recorder installed')
        p=self.run_tool(2.6)
        self.assertEqual(p.wait(timeout=7),0)
        self.check(2)

    def test_C2_wait_for_return_then_SIGTERM(self):
        p=self.run_tool(0)
        self.addCleanup(lambda: p.kill() if p.poll() is None else None)
        time.sleep(.45)
        self.assertTrue(p.poll() is None)
        self.assertFalse(list(self.out.glob('*/*.mjpg')))
        self.bind()
        for _ in range(60):
            indices=list(self.out.glob('*/*.jsonl'))
            if len(indices)==2 and all(len(j.read_text().splitlines())==2 for j in indices):
                break
            time.sleep(.05)
        p.terminate()
        self.assertEqual(p.wait(timeout=3),0)
        self.check(1)

    def test_C2_signal_reaps_running_children(self):
        import signal
        f=self.d/'ssh'
        f.write_text(FAKE+"""
(Path(__file__).parent/(device+'.pid')).write_text(str(os.getpid()))
time.sleep(20)
""")
        self.bind()
        p=self.run_tool(0)
        self.addCleanup(lambda: p.kill() if p.poll() is None else None)
        for _ in range(60):
            ids=list(self.d.glob('*.pid'))
            if len(ids)==2:break
            time.sleep(.05)
        self.assertEqual(len(ids),2)
        time.sleep(.1)
        p.send_signal(signal.SIGINT)
        self.assertEqual(p.wait(timeout=3),0)
        for pid in ids:
            self.assertFalse(Path('/proc',pid.read_text()).exists())
        self.check(1)

    def test_C3_rotate(self):
        import camera_stream as camera
        from unittest.mock import patch
        with patch.object(camera,'MAX_BYTES',8),patch.object(camera,'SEGMENT_NS',10):
            w=camera.Segments(self.out)
            for mono in (1,7,8,18):
                w.append(b'1234',mono+500,mono)
            w.close()
        self.assertEqual([f.stat().st_size for f in sorted(self.out.glob('*.mjpg'))],[8,4,4])
        for f in self.out.glob('*.jsonl'):
            self.assertEqual(json.loads(f.read_text().splitlines()[0])[2],0)

    def test_C3_existing_output_protected(self):
        self.out.mkdir()
        a=self.out/'data'
        a.write_bytes(b'keep')
        p=subprocess.run([sys.executable,'-B',str(SCRIPT),str(self.sock),str(self.out),'0.2'],env=self.env,capture_output=True)
        self.assertNotEqual(p.returncode,0)
        self.assertEqual(a.read_bytes(),b'keep')
        self.assertEqual(list(self.out.iterdir()),[a])
