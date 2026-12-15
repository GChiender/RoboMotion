"""Recompute this robot's contact and load diagnostics, offline only."""
import json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from . import contact_stream as stream,contact_math as maths,contact_score as score
from .contact_stream import ref,sha,require,real,HERE,static,sim,MS,PIN,SIGNS,LABELS

def pins():
    source=ref.HERE/'SHA256SUMS'
    require(sha(source)==PIN,'prior')
    for line in source.read_text().splitlines():
        h,path=line.split('  ',1)
        require(sha(real.ROOT/path)==h,'prior evidence')
    real.pins()
    files=[Path(__file__),HERE/'plan.md',*[Path(m.__file__) for m in (stream,maths,score,ref,sim,static,ref.turn_score)]]
    return dict(device=False,independent=False,prior=PIN,urdf=real.SHA,
                code={p.name:sha(p) for p in files},order=LABELS,signs=SIGNS)

def worker(job):
    key,arm,offset=job
    data=stream.load(key,arm,offset)
    result=score.summary(key,arm,*data)
    v=result[0]
    print(key,arm,'RR',v['rr_rmse'],'gyro',v['gyro_rmse'],'yaw',v['yaw_rmse_deg'],flush=True)
    return result

def main(dest):
    p=pins()
    r,a,_=ref.source('C184')
    rows,delta=stream.static_offset('C184',r,a['t'][0])
    real.save(dest/'冻结.json',dict(**p,prefix=rows,delta_m=delta.tolist()))
    lock=json.loads((dest/'冻结.json').read_text())
    r,a,_=ref.source('D12')
    require(rows[-1]['end_ns']<a['t'][0],'timing')
    report,other=stream.static_offset('D12',r,a['t'][0])
    real.table(dest/'静态.csv',rows+report)
    jobs=[(key,arm,np.array(lock['delta_m'])) for key in ('D12','C184') for arm in SIGNS]
    with ProcessPoolExecutor(3) as pool:
        runs=list(pool.map(worker,jobs))
    require(pins()==p,'drift')
    tables={}
    for j,title in enumerate(('全程','逐轴','触地','承重分层','相对高度','步态')):
        data=[v for run in runs for v in ([run[0]] if j==0 else run[j])]
        real.table(dest/(title+'.csv'),data)
        tables[title]=len(data)
    real.save(dest/'摘要.json',dict(**p,offset_m=delta.tolist(),D12_offset_m=other.tolist(),
              lock=sha(dest/'冻结.json'),rows=tables,rollouts=len(jobs),
              frames=sum(v[0]['observations'] for v in runs),steps=sum(v[0]['substeps'] for v in runs)))
if __name__=='__main__':main(Path(sys.argv[1]))
