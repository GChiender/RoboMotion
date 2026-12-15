"""58 past physical runs. The guard never receives the scoring trajectory."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import sys
import numpy as np
from s2r_dispatch.collate import write,read,load,require,sha,csv_out
from s2r_handoff.routes import g
from . import watch

HERE=Path(__file__).resolve()
TEST=g.ROOT/'unit_tests/task_p30w_s2r_drift/main'
ORIGINAL='0db49f89aad67013d93af32960213d42183a04c35bef05c88fe2386c8f9ea650'
BRANCHES=('nominal','stuck','common')


def scan(job):
    path,row,out=job
    key={k:row[k] for k in ('surface','model','mode')}
    filename='{surface}_{model}_{mode}.npz'.format(**key)
    src=path/filename
    require(sha(src)==row['sha'],'source')
    with np.load(src) as z:
        q=np.vstack([z['initial'],z['plant']])
        extrema=z['motion']
    n=len(q)-1
    scene=g.rooms()['P81']
    gate=watch.GeometryGate(scene)
    local=np.array([[round(p[0],6),round(p[1],6),round(g.sim.gc.heading(p),5)] for p in q])
    arms={k:watch.Watch() for k in BRANCHES}
    caught={};samples=[];depth=[]
    for i in range(n+1):
        if len(caught)==len(arms):break
        t=20*i
        frames={}
        for name,state in arms.items():
            if name in caught:continue
            pair=None
            if i>0 and i%5==0:
                k=0 if name=='common' else i-5
                prior=local[i-5 if name=='nominal' else 0]
                if k not in frames:frames[k]=watch.render(scene,t-100,q[k,:7],seed=871)
                pair=watch.observe(t,gate,frames[k],prior)
                if name!='common' or k==i-5:
                    if not depth or depth[-1][0]!=i:
                        depth.append((i,frames[k]['depth_mm']))
            fault=state.update(t,True,pair)
            if pair:
                fit=pair[-1]
                samples.append([t,BRANCHES.index(name),*prior,*(fit['xy_m'] or [np.nan,np.nan]),
                   fit['yaw_rad'],fit['position_pad_m'],fit['yaw_pad_deg'],fit['prior_delta_m'],fit['conflict'],
                   state.distance,state.upper,state.yaw,bool(fault)])
            if fault:caught[name]=(t,fault)
    target=out/filename
    with target.open('xb') as f:
        np.savez_compressed(f,columns=['delivery_ms','branch','prior_x','prior_y','prior_yaw','x','y','yaw','pad','yaw_pad_deg',
             'delta','conflict','shift','upper','yaw_limit_deg','veto'],samples=np.asarray(samples,dtype=float),
             stamps=[i*20-100 for i,_ in depth],depth_mm=np.stack([v for _,v in depth]))
    digest=sha(target)
    rows=[]
    first80=float(row['first80_ms']) if row['first80_ms'] else None
    for name in BRANCHES:
        t,reason=caught.get(name,(None,None))
        until=(t or n*20)//20
        at=float(np.linalg.norm(q[until,:2]-q[0,:2])*1000)
        rows.append(dict(**key,branch=name,elapsed_ms=n*20,alarm_ms=t,alarm=reason,
              stop_or_end_mm=at,peak_at_decision_mm=extrema[:until,0].max(),
              reference_first80_ms=first80,peak_mm=row['peak_mm'],max_yaw=row['yaw_deg'],
              leave=int(not int(row['location'])),advance_ms=first80-t if first80 and t else None,
              before80=int(first80 is not None and t is not None and t<first80),trace_sha=row['sha'],scan_sha=digest))
    return rows


def main(source,out):
    g.d.offline()
    require(sha(source/'SHA256SUMS')==ORIGINAL,'source version')
    out.mkdir()
    jobs=[(folder,r,out) for folder in (source,source/'临界补测') for r in read(folder/'试次.csv')]
    require(len(jobs)==58 and len(set(x[1]['sha'] for x in jobs))==58,'jobs')
    write(out/'冻结.json',dict(branches=BRANCHES,old=ORIGINAL,seed=871,design=sha(TEST/'plan.md'),
        code={f.name:sha(f) for f in (HERE,Path(watch.__file__))},inputs=[x[1]['sha'] for x in jobs]))
    with ProcessPoolExecutor(7) as pool:
        rows=[r for group in pool.map(scan,jobs) for r in group]
    csv_out(out/'复核.csv',rows)
    for b in BRANCHES:print(b,Counter((r['leave'],r['alarm'],r['before80']) for r in rows if r['branch']==b))


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
