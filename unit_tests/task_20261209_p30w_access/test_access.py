import json, os, subprocess, tempfile, unittest, pathlib, shutil
root=pathlib.Path(os.environ['P30ROOT'])
def cli(directory):
 return subprocess.run(['/usr/bin/python3','-B',root/'decode.py',directory],capture_output=True,text=True)
class TestReadback(unittest.TestCase):
 def setUp(self):
  tmp=tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
  self.d=pathlib.Path(tmp.name)
  for f in ('telemetry.jsonl.gz','channels.json'):shutil.copy(root/'新采集'/f,self.d)
 def test_independent(self):
  p=cli(self.d)
  self.assertEqual(p.returncode,0,p.stderr)
  self.assertEqual(json.loads((self.d/'summary.json').read_text())['streams']['latentos/joint_state']['count'],4001)
 def test_preserve(self):
  path=self.d/'imu.csv'; path.write_text('already captured')
  p=cli(self.d)
  self.assertEqual(path.read_text(),'already captured')
  self.assertNotEqual(p.returncode,0)
 def test_refuse_archive(self):
  p=subprocess.run(['/bin/bash',root/'读取P30W.sh',self.d],capture_output=True,text=True)
  self.assertEqual(p.returncode,73,p.stderr)
if __name__=='__main__':unittest.main()
