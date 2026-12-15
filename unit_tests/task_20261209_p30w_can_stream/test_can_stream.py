import gzip
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest

BASE = Path(__file__).resolve().parents[2] / '实验/P30W_can3_相机_20261210T055907Z'
SCRIPT = BASE / '长时工具/can_stream.py'
FAKE = r'''#!/usr/bin/python3
from pathlib import Path
import os, sys, time
p = Path(os.environ['TEST_ROOT'])
s = sys.argv
assert s[s.index('-S')+1] == str(p/'master')
assert 'ProxyCommand=false' in s and 'BatchMode=yes' in s
assert s[-2] == 'robot.invalid'
assert s[-1] == "exec candump -d -L -T 3000 'can2,0:0,#1FFFFFFF' 'can3,0:0,#1FFFFFFF'"
n = len((p/'calls').read_text()) if (p/'calls').exists() else 0
with (p/'calls').open('a') as f:
    f.write('1')
def emit(b):
    sys.stdout.buffer.write(b)
    sys.stdout.buffer.flush()
mode = os.environ['MODE']
a,b = b'(1000.000001) can2 001##10102\n', b'(1000.000002) can3 20000004#0020000000008300\n'
if mode == 'replay':
    emit((p/'input').read_bytes())
elif mode == 'drop' and n == 0:
    emit(a + b'(truncated')
    (p/'master').unlink()
    sys.exit(255)
elif mode == 'held_pipe':
    import subprocess
    # 模拟 SSH 主进程仍持有标准输出文件描述符。主会话不能随复用客户端被杀死。
    subprocess.Popen([sys.executable,'-c','import time; time.sleep(1.4)'])
    emit(a)
elif mode == 'rtr':
    emit(b'(1000.123456) can3 123#R8\n')
elif mode == 'rotate':
    print('DROPCOUNT: dropped 8', flush=True)
    print('ssh-test-warning', file=sys.stderr, flush=True)
    for i in range(9):
        emit(a[:10]);emit(a[10:]+b)
        time.sleep(0.045)
else:
    emit(b)
(p/'ready').touch()
time.sleep(12)
'''


class Canary(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.p = Path(td.name)
        self.master = self.p/'master'
        self.out = self.p/'out'
        (self.p/'ssh').write_text(FAKE)
        (self.p/'ssh').chmod(0o700)
        self.bind()

    def bind(self):
        s = socket.socket(socket.AF_UNIX)
        self.addCleanup(s.close)
        s.bind(str(self.master))

    def launch(self, mode, duration=0, segment=2):
        env = dict(os.environ, PATH=str(self.p), TEST_ROOT=str(self.p), MODE=mode)
        p = subprocess.Popen([sys.executable, '-B', str(SCRIPT), str(self.master), str(self.out),
                              str(duration), '--segment-seconds', str(segment)], env=env)
        self.addCleanup(self.close_child, p)
        return p

    def close_child(self, p):
        if p.poll() is None:
            p.kill()
            p.wait()

    def wait_for(self, p, condition):
        deadline = time.monotonic() + 4
        while p.poll() is None and not condition() and time.monotonic() < deadline:
            time.sleep(.02)
        self.assertTrue(condition(), '采集子进程未达到预期状态')

    def contents(self):
        self.assertTrue((self.out/'summary.json').exists(), '没有生成收尾统计')
        self.assertFalse(list(self.out.glob('*.part')))
        return b''.join(gzip.decompress(f.read_bytes()) for f in sorted(self.out.glob('*.log.gz')))

    def test_c1_rotate(self):
        p = self.launch('rotate', 0.78, .1)
        self.assertEqual(0, p.wait(timeout=4))
        raw = self.contents()
        self.assertEqual(18, len(raw.splitlines()))
        self.assertGreaterEqual(len(list(self.out.glob('*.log.gz'))), 3)
        self.assertNotIn(b'DROPCOUNT', raw)
        warnings = (self.out/'warnings.log').read_text()
        self.assertIn('dropped 8', warnings)
        self.assertIn('ssh-test-warning', warnings)
        self.assertEqual((self.p/'calls').read_text(), '1')
        summary = json.loads((self.out/'summary.json').read_text())
        self.assertEqual({'can2':9,'can3':9}, summary['frames'])
        self.assertEqual(9,summary['error_frames']['can3'])

    def test_c2_reconnect(self):
        p = self.launch('drop')
        self.wait_for(p,lambda: not self.master.exists())
        self.bind()
        self.wait_for(p,lambda:(self.p/'ready').exists())
        p.terminate()
        self.assertEqual(0,p.wait(timeout=3))
        self.assertEqual('11',(self.p/'calls').read_text())
        self.assertEqual(2,len(self.contents().splitlines()))
        self.assertEqual(2,len(list(self.out.glob('*.log.gz'))))
        self.assertIn('truncated',(self.out/'warnings.log').read_text())
        self.assertIn('disconnect',(self.out/'events.jsonl').read_text())

    def signaled(self, sig):
        p = self.launch('silent')
        self.wait_for(p,lambda:(self.p/'ready').exists())
        time.sleep(.07)
        p.send_signal(sig)
        self.assertEqual(0,p.wait(timeout=2))
        self.assertIn(b'20000004#',self.contents())

    def test_c3_int(self):
        self.signaled(signal.SIGINT)

    def test_c3_term(self):
        self.signaled(signal.SIGTERM)

    def test_c4_reject(self):
        for d,s in [(-1,1),(2,0),('nan',1)]:
            self.assertNotEqual(0,self.launch('silent',d,s).wait(timeout=2))
            self.assertFalse(self.out.exists())
        self.out.mkdir()
        (self.out/'keep').write_text('before')
        self.assertNotEqual(0,self.launch('silent',1).wait(timeout=2))
        self.assertEqual('before',(self.out/'keep').read_text())
        self.assertFalse((self.p/'calls').exists())

    def test_c4_no_master(self):
        self.master.unlink()
        self.assertNotEqual(0,self.launch('silent',.15).wait(timeout=2))
        self.assertFalse((self.p/'calls').exists())
        self.assertEqual(b'',self.contents())

    def test_c6_held_pipe(self):
        p = self.launch('held_pipe')
        self.wait_for(p,lambda:(self.p/'ready').exists())
        p.terminate()
        start = time.monotonic()
        self.assertEqual(0, p.wait(timeout=3))
        self.assertLess(time.monotonic()-start,1.0)
        self.assertIn(b'001##10102',self.contents())

    def test_c7_rtr(self):
        p = self.launch('rtr',.25)
        self.assertEqual(0,p.wait(timeout=3))
        self.assertEqual(b'(1000.123456) can3 123#R8\n',self.contents())

    def test_c5_replay(self):
        with gzip.open(BASE/'can3-recheck.log.gz','rb') as f:
            sample = b''.join(f.readline() for _ in range(3000))
        (self.p/'input').write_bytes(sample)
        p = self.launch('replay',.6,.2)
        self.assertEqual(0,p.wait(timeout=3))
        self.assertEqual(sample,self.contents())
