"""Read-only reprojection checks for all new D runs using time-matched optical pairs."""
from pathlib import Path
import numpy as np
import hashlib,csv,sys,json
from s2r_pivot.sight_math import orientations
from .optics_math import metrics
from .guard import combined

HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_stride/main'
FLOW=HERE.parent/'optics/正式/光流.csv'
PIN='c7b3a9467b1826407a46eaef336d3a4c01f345b4864b7d8bd19dc59a39bab654'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(p,rows):
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        d=csv.DictWriter(f,fieldnames=list(rows[0]))
        d.writeheader();d.writerows(rows)

def run(path,out):
    if sha(FLOW)!=PIN:raise ValueError('pair source')
    pairs=[row for row in read(FLOW) if row['state']=='ok']
    groups=sorted(set((r['event'],r['camera']) for r in pairs))
    a,b=(np.array([int(r[k]) for r in pairs],np.int64) for k in ('a_ns','b_ns'))
    vel=np.array([[float(r['clock_'+k]) for k in 'xyz'] for r in pairs])
    if len(groups)!=8 or len(a)!=556 or (a>=b).any():raise ValueError('coverage')
    rows=[];merged=[]
    for folder in ('连续','阻抗','时序'):
        source=path/folder
        for name,h in json.loads((source/'回执.json').read_text())['files'].items():
            if not name.startswith(('D12','G')):continue
            f=source/name
            if sha(f)!=h:raise ValueError('trajectory')
            with np.load(f) as v:
                t=v['t'];xyzw=v['x'][:,[4,5,6,3]]
            r=orientations(t,xyzw,np.r_[a,b],20_000_000)
            omega=(r[:len(a)].inv()*r[len(a):]).as_rotvec()*(1e9/(b-a))[:,None]
            for label,col in [('xy',slice(0,2)),('z',slice(2,3))]:
                key=dict(source=folder+'/'+name,digest=h,channel=label)
                by_group=[]
                for event,camera in groups:
                    use=np.array([p['camera']==camera and p['event']==event for p in pairs])
                    item=metrics(vel[use,col],omega[use,col])
                    by_group.append(dict(**key,event=event,camera=camera,n=sum(use),**item))
                rows.extend(by_group)
                n=[r['n'] for r in by_group]
                merged.append(dict(**key,samples=sum(n),**{field:combined(n,[r[field] for r in by_group])
                                                for field in ['centered_rmse','rmse']}))
    if len(merged)!=222:raise ValueError('grid')
    check=read(HERE.parent/'optics/正式/评分.csv')
    for label in ('xy','z'):
        for index,version in [('00','full'),('07','period')]:
            src=[r for r in check if r['lens']=='clock' and int(r['shift_ms'])==0 and r['channel']==label and r['reference']==version]
            target=combined([int(r['n']) for r in src],[float(r['centered_rmse']) for r in src])
            record,=[r for r in merged if r['channel']==label and r['source']=='连续/D12_0_'+index+'.npz']
            np.testing.assert_allclose(record['centered_rmse'],target,rtol=0,atol=1.e-11)
    out.mkdir()
    save(out/'逐镜.csv',rows);save(out/'汇总.csv',merged)
    print('visual',len(rows),len(merged))

if __name__=='__main__':run(*map(Path,sys.argv[1:]))
