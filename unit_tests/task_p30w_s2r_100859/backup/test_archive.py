import sys
from pathlib import Path
from unittest import TestCase
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'Tools/p30w_archive'))
import session as s

class Limits(TestCase):
    def test_A(self):
        h=np.array([[100,0,1,3],[200,0,2,5],[400,0,3,7]])
        t=np.array([[90,0,1,2],[180,0,3,6]])
        self.assertEqual(list(s.align_latest(h,t,25)),[0,-1,-1])
    def test_B(self):
        x=dict(offset_bytes=3,length_bytes=101,board_unix_ns=567,sequence=3,jpeg_markers=True)
        y={k:str(v) for k,v in x.items()}
        self.assertTrue(s.checked_frame(x,y,3))
        self.assertFalse(s.checked_frame(dict(x,sequence=2),y,3))
        self.assertFalse(s.checked_frame(x,y,1))
    def test_C(self):
        self.assertTrue(s.data_file("raw/000009.jsonl.gz"))
        self.assertTrue(s.data_file("同步影像/video0/0000001.mjpg"))
        for x in ("定向遥测/tag.hex","../other","程序.py","raw/.key","sync.log","auth.json","speed/password.json"):
            self.assertFalse(s.data_file(x))
import backup

class Backup(TestCase):
    def test_D(self):
        self.assertTrue(backup.check_snapshot(dict(runs=1,joints=268062,imu=107231,events=10602)))
        self.assertFalse(backup.check_snapshot(dict(runs=2,joints=268062,imu=107231,events=10602)))
        self.assertFalse(backup.check_snapshot(dict(runs=1,joints=268062,imu=107231,events=10601)))

    def test_E(self):
        good=backup.route("同步影像/video2/0000001.mjpg","原始")
        self.assertTrue(good.startswith("2026-12-12/图像/p30w-turn-20261212t100859z/"))
        self.assertTrue(backup.route("raw/000001.jsonl.gz","原始").startswith("2026-12-12/运控/"))
        for bad in ("../tmp","/homes/home","ABC/../../raw","users/credentials.txt"):
            with self.assertRaises(ValueError): backup.route(bad,"原始")

class Increment(TestCase):
    def test_F(self):
        key=backup.sim_key('物理回放/序列.npz','a'*64)
        self.assertEqual(key,backup.sim_key('转向模型/序列.npz','a'*64))
        self.assertNotEqual(key,backup.sim_key('物理回放/序列.npz','b'*64))
        for bad in ['/homes/user.json','../backup/x.json','备份/索引.json','视觉/参数.py','视觉/.hidden.csv','视觉/secret.json','授权记录.json']:
            with self.assertRaises(ValueError):backup.sim_key(bad,'a'*64)
        with self.assertRaises(ValueError):backup.sim_key('视觉/数据.json','ab')

    def test_G(self):
        import tempfile
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/'备份'
            root.mkdir()
            folder=root.parent/'转向模型'
            folder.mkdir()
            source=folder/'结果.json'
            source.write_text('{"a":1}')
            with patch.object(backup,'ROOT',root):
                v=backup.stage_sim()
                self.assertEqual(v,backup.stage_sim())
                source.write_text('{"a":2}')
                self.assertNotEqual(v,backup.stage_sim())
                saved=list(backup.sim_batches())
                self.assertEqual(len(saved),2)
                self.assertEqual({rows[0][0].read_text() for d,rows,test in saved},{'{"a":1}','{"a":2}'})
                source.write_text('{"secret":"blocked"}')
                with self.assertRaises(ValueError):backup.stage_sim()

    def test_H(self):
        for rel in ['双摄惯导闭环/results.npz','验收/转向.png','验收/结果.md','验收/测试.csv','验收/结论.json']:
            self.assertIn('/仿真/对象/',backup.sim_key(rel,'c'*64))
        for rel in ['双摄惯导闭环/说明.md','验收/脚本.sh','验收/凭据.json','验收/回复.py']:
            with self.assertRaises(ValueError):backup.sim_key(rel,'c'*64)
