"""Small offline catalogue for hash-addressed lookups. The official tables are read-only."""
from pathlib import Path
from hashlib import sha256
import csv,json,sys,platform
import numpy as np
import mujoco as mj

FILES={
'C组.csv':(252,'key,lead,arm','轮缘预设组 C 快照，已含于回放'),
'回放.csv':(364,'key,lead,arm','轮缘主试验和对照'),
'垂向C组.csv':(108,'key,lead,arm','五帧 C 快照，已含于垂向'),
'垂向.csv':(156,'key,lead,arm','五帧垂向速度及正反对照'),
'惯性C组.csv':(144,'key,lead,arm','长窗 C 快照，已含于惯性'),
'惯性.csv':(208,'key,lead,arm','长窗高度与垂向加计'),
'高度.csv':(260,'key,lead,imu','五帧估计原始高度'),
'惯性高度.csv':(884,'key,lead,imu','17 帧贴地高度和加计投影'),
'逐轴.csv':(5824,'key,lead,arm,axis','轮缘 16 轴误差'),
'垂向逐轴.csv':(2496,'key,lead,arm,axis','五帧 16 轴误差'),
'惯性逐轴.csv':(3328,'key,lead,arm,axis','长窗 16 轴误差'),
'分解.csv':(728,'key,lead,arm,window','轮缘 180 与 400 ms 角度分解'),
'窗口.csv':(2184,'key,lead,arm,window','轮缘各时刻及此前分窗角冲量与载荷'),
'垂向接触.csv':(364,'key,lead,arm','垂向及惯性干预的首帧支撑与初始间隙'),
'首帧冲量差.csv':(728,'key,lead,arm','相对相同提前量的基准首帧差'),
'逐轴汇总.csv':(2688,'group,lead,arm,axis','组别轴均值和相对基准比值'),
'汇总.csv':(168,'group,lead,arm','筛查分组与绝对误差'),
'报告.md':(None,'','正式报告'),
'判定.json':(None,'','分组判定与限制'),
'冻结.json':(None,'','轮缘输入及源锁定'),
'垂向冻结.json':(None,'','垂向输入及源码锁定')}

def build(root):
    here=root/'正式'
    assert set(f.name for f in here.iterdir())==set(FILES)
    for name,(count,fields,description) in FILES.items():
        path=here/name
        if count:
            with path.open(encoding='utf-8-sig') as f:
                keys=[tuple(r[k] for k in fields.split(',')) for r in csv.DictReader(f)]
            if len(set(keys))!=count or len(keys)!=count:raise ValueError(name)
        yield dict(device='P30W-C0-HW0D3',model='SR9',layer='sameworld.dynamics',
            sessions='C,D' if 'C组' not in name else 'C',kind='historical_development',
            path=str(path.relative_to(Path.cwd())),rows=count,pk=fields,meaning=description,
            bytes=path.stat().st_size,sha256=sha256(path.read_bytes()).hexdigest())

if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    index=list(build(root))
    with (root/'索引.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(index[0]))
        w.writeheader()
        w.writerows(index)
    with (root/'环境.json').open('x') as f:
        json.dump(dict(python=platform.python_version(),numpy=np.__version__,mujoco=mj.__version__,
            architecture=platform.machine(),cpu=[24,25,26,27],gpu=False),f,indent=2)
