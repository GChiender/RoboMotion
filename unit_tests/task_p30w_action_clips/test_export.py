import gzip, json, sqlite3, tempfile, unittest
from pathlib import Path
import runpy
export_action=runpy.run_path(str(Path(__file__).resolve().parents[2]/"Tools/p30w_motion/分动作采集.py"))["export_action"]
class Export(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
  self.s=Path(self.tmp.name)/'experiment'; self.raw=self.s/'raw';self.raw.mkdir(parents=True)
  self.out=self.s/'actions'/'squat';self.dbdir=self.s/'同步影像'/'时间对齐';self.dbdir.mkdir(parents=True)
  self.a=10**9;self.e=self.a+200000000
  self.topics=('latentos/imu','latentos/joint_state','latentos/joint_command_mit')
  self.rows=[]
  for dt in range(-10_000_000,211_000_000,1_000_000):
   for k,t in enumerate(self.topics):
    if dt%(5_000_000 if k==0 else 2_000_000): continue
    raw=bytearray((132,842,1098)[k]);raw[:4]=b'LOCD';raw[16]=1;raw[25]=16 if k else 1;raw[17:25]=(10_000_000_000+dt).to_bytes(8,'little')
    self.rows.append([2*self.a+dt,self.a+dt,t,raw.hex()])
  with gzip.open(self.raw/'000001.jsonl.gz','wt') as f:f.writelines(json.dumps(row)+'\n' for row in self.rows)
  self.status={'state':'recording','updated_mono_ns':self.e+10**9};(self.s/'capture.json').write_text(json.dumps(self.status));(self.s/'events.jsonl').write_text('')
  self.db=self.dbdir/'逐帧IMU.sqlite3'
  self.cols='camera text,mjpg_file text,offset_bytes integer,length_bytes integer,sequence integer,camera_epoch integer,boot_id text,host_rx_mono_ns integer,board_match_status text,match_status text,v4l2_flags integer,metadata_json text'
  with sqlite3.connect(self.db) as c:
   c.execute('create table frame_imu_board('+self.cols+')')
   for cam in ('video0','video2'):
    di=self.s/'同步影像'/cam;di.mkdir();(di/'events.jsonl').write_text('');(di/'0001.mjpg').write_bytes(b'\xff\xd8\xff\xd9'*4)
    for seq, dt in enumerate((-90000000,10000000,110000000,210000000)):
     c.execute('insert into frame_imu_board values(?,?,?,?,?,?,?,?,?,?,?,?)',(cam,cam+'/0001.mjpg',seq*4,4,seq,1,'b',self.a+dt,'matched','matched',0,'{"jpeg_markers":true}'))
 def runexp(self):return export_action(self.s,'squat',self.a,self.e,self.s,self.out)
 def test_export(self):
  res=self.runexp();self.assertEqual(res['status'],'exported')
  with gzip.open(self.out/'raw.jsonl.gz','rt') as f:self.assertEqual([json.loads(l) for l in f],[r for r in self.rows if self.a<=r[1]<self.e])
  with gzip.open(self.out/'逐帧IMU.jsonl.gz','rt') as f:self.assertEqual(len(list(f)),4)
  for camera in ('video0','video2'):
   self.assertEqual((self.out/(camera+'.mjpg')).read_bytes(),b'\xff\xd8\xff\xd9'*2)
  with gzip.open(self.out/'录像帧位置.jsonl.gz','rt') as idx:
   self.assertEqual([json.loads(row)['offset_bytes'] for row in idx],[0,4,0,4])
  self.assertEqual(self.runexp()['status'],'exported')
 def test_missing(self):
  with sqlite3.connect(self.db) as c:c.execute("update frame_imu_board set board_match_status='imu_gap' where sequence=1")
  res=self.runexp();self.assertEqual(res['status'],'incomplete')
  self.assertTrue((self.out/'缺口.jsonl').read_text().strip())
 def test_pending(self):
  next(self.raw.glob('*.gz')).rename(self.raw/'000001.jsonl.gz.partial');self.assertEqual(self.runexp()['status'],'pending');self.assertFalse(self.out.exists())
 def test_pending_index(self):
  with sqlite3.connect(self.db) as c:c.execute("update frame_imu_board set board_match_status='pending' where sequence=2")
  self.assertEqual(self.runexp()['status'],'pending');self.assertFalse(self.out.exists())
if __name__=='__main__': unittest.main()
