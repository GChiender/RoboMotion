import unittest,tempfile,pathlib,json,gzip,sys,os,time,importlib.util
def load_module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
class Check(unittest.TestCase):
 def setUp(self):
  d=tempfile.TemporaryDirectory();self.addCleanup(d.cleanup);self.root=pathlib.Path(d.name)
  self.m=load_module("rec",os.environ["P30ROOT"]+"/长时工具/telemetry.py")
 def test_split(self):
  w=self.m.Writer(self.root,"test",2)
  for sec in (0,1,2,3,4):w.write(100+sec,10**9*sec,"latentos/imu",b"hello")
  w.close()
  files=sorted(self.root.glob("*/channels.json"))
  self.assertEqual([json.loads(p.read_text())["frames"]["latentos/imu"] for p in files],[2,2,1])
  self.assertEqual([json.loads(l)[0] for f in files for l in gzip.open(f.parent/"telemetry.jsonl.gz")],list(range(100,105)))
 def test_auth_and_large_payload(self):
  w=self.m.Writer(self.root,"test",5)
  w.write(1,2,"latentos/auth/login",b"exclude")
  w.write(2,3,"latentos/large",bytes(550000))
  w.close()
  self.assertTrue(list(self.root.glob("*/channels.json")));p=next(self.root.glob("*/channels.json"))
  a=json.loads(p.read_text());self.assertEqual(a['frames'],{'latentos/large':1})
  self.assertEqual(a["bytes"]['latentos/large'],550000)
  with gzip.open(p.parent/"telemetry.jsonl.gz") as f:self.assertNotIn(b"exclude".hex().encode(),f.read())
 def test_gap(self):
  w=self.m.Writer(self.root,"test",60)
  w.write(1,10,"latentos/imu",b"x")
  w.write(3,2_000_000_010,"latentos/imu",b"y")
  w.close()
  self.assertEqual(len(list(self.root.glob("*/channels.json"))),2)
if __name__=='__main__': unittest.main()
