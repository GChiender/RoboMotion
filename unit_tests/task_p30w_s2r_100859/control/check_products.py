from pathlib import Path
import json,hashlib,csv,unittest,re

task=Path(__file__).resolve().parents[1]
root=(Path.home() / 'Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z')
copy=Path((task/'control/reproduce.log').read_text().splitlines()[0])
files=['物理回放/v1/frozen.json','物理回放/v1/reports/delays.csv','物理回放/v1/right_only/reports/delays.csv',
       '物理回放/v1/reports/first_second.csv','物理回放/v1/right_only/reports/first_second.csv',
       '原厂策略闭环/experiment.json','原厂策略闭环/接触参数/second.json','视觉/banks.npz','运动策略/policy.json',
       '转向模型/model_v2.json','转向模型/transfer.json','视觉运动闭环/统一复核/metrics.json',
       '双摄惯导闭环/同步复核/metrics.json','双摄惯导闭环/metrics.json','运动策略/metrics.json','验收/16轴实机对照.csv',
       '验收/双摄转向逐次结果.csv','验收/复算结果.json','验收/实机仿真对照.png','验收/轮速周期对照.csv']
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class Products(unittest.TestCase):
    def test_rerun(self):
        self.assertNotEqual(root.resolve(),copy.resolve())
        self.assertIn("已完成本地复算",(task/'control/reproduce.log').read_text())
        for f in files:
            with self.subTest(path=f):self.assertEqual(digest(root/f),digest(copy/f))
    def test_16(self):
        with (root/'验收/16轴实机对照.csv').open(encoding='utf-8-sig') as f:
            axes=list(csv.DictReader(f))
        self.assertEqual(len({x['轴名'] for x in axes}),16)
        self.assertEqual(sum(r['平滑结果']=='通过' for r in axes),0)
        self.assertEqual(sum(r['MIT实测ms']!='' for r in axes),3)
    def test_gate(self):
        self.assertIs(json.loads((root/'物理回放/v1/frozen.json').read_text())['candidate_admitted'],False)
        self.assertEqual(json.loads((root/'运动策略/policy.json').read_text())['valid_for'],'simulation only')
    def test_snapshot(self):
        self.assertEqual(json.loads((root/'备份/PostgreSQL/restore.json').read_text())['rows'],
                         dict(events=10602,joints=268062,imu=107231,runs=1))
        self.assertEqual(json.loads((root/'备份/本地只增回读.json').read_text())['state'],'offline_rehearsal_verified')
    def test_visual(self):
        data=json.loads((root/'验收/复算结果.json').read_text())
        self.assertEqual([data['vision'][x] for x in ['pairs','passed','count','within_one_deg','masked_zero']],[199,24,24,9,7])
        self.assertEqual([data['holdout20'][x]['passed'] for x in ('baseline','params')],[476,480])
if __name__=='__main__':unittest.main(verbosity=2)
