"""Simultaneous common freeze and fixed 1s floor change. Direct substep metrology."""
import numpy as np
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import sys
from s2r_dispatch.collate import csv_out
from s2r_drift import run as model
from . import matrix as m,verify
from .matrix import load,write,sha,require,sim,g,routes,records
FRICTIONS=(20,40,60,120,240)

def scan(job):
    dest,cam,site,machine,mu=job
    directory=dest/str(mu)
    original=g.mj.mj_step
    series=[]
    def metrology(mj,d):
        if d.time<33.19:return original(mj,d)
        a=d.qpos[:2].copy()
        original(mj,d)
        contacts=d.contact
        ids=np.any(contacts.geom==0,axis=1)
        f=contacts.friction[ids,0]
        series.append([(d.time-.0005)*1000-3200,*a,*d.qpos[:2],*d.qvel[:2],mj.geom_friction[0,0],
            len(f),min(f,default=-1),max(f,default=-1)])
    with patch.object(g.mj,'mj_step',metrology),patch.dict(model.MATERIAL,{'common':(mu/1000,1000)}),m.scenario('late'):
        entry=routes.old.run((directory/'45',cam,site,'DW',machine,'common'))
    target=directory/'45/common'/entry['row']['folder']/'contact.npz'
    with target.open('xb') as handle:np.savez_compressed(handle,curve=series)
    return dict(site=site,model=machine,mu=mu,contact=sha(target),record=entry)

def audit(job):
    root,maps,cam,item,base=job
    rec=item['record']
    site,machine,mu=(item[k] for k in ['site','model','mu'])
    path=root/str(mu)/'45'
    p=path/'common'/rec['row']['folder']
    with verify.calibration('late'),m.mount.mount(45):
        row,steps,releases=records.check((path,maps,cam,'持续检查',rec))
    t=row['onset']
    require(t>=30000 and row['material_ms']==1000 and sha(p/'contact.npz')==item['contact'],'time')
    h=load(p/'result.json')
    ref=base/'45/common'/rec['row']['folder']
    y=ref/load(ref/'result.json')['name']
    with np.load(p/h['name']/'trace.npz') as z,np.load(y/'trace.npz') as old,np.load(p/'contact.npz') as a:
        for k in ('plant','command','mit','observations'):
            n=t//20
            require(np.array_equal(z[k][:n],old[k][:n]),'history')
            if mu==20:require(np.array_equal(z[k],old[k]),'exact match')
        i=int(np.argmin(abs(a['curve'][:,0]-t)))
        data=a['curve'][i:]
        require(np.max(abs(data[:,0]-t-np.arange(len(data))/2))<1e-4 and np.allclose(data[0,1:3],z['plant'][n-1,:2]),'alignment')
        require(np.allclose(data[:2000,7],mu/1000,rtol=0,atol=1.e-10),'material')
        require(np.array_equal(data[39::40,3:5],z['plant'][n:,:2]),'substeps')
    ds=np.linalg.norm(data[:,3:5]-data[0,1:3],axis=1)*1000
    active=data[:2000]
    ok=active[:,8]>0
    require(ok.any(),'contacts')
    def hit(target):
        idx=np.flatnonzero(ds>target)
        return float((idx[0]+1)*.5) if len(idx) else None
    return dict(site=site,model=machine,mu=mu/1000,contact_min=active[ok,9].min(),contact_max=active[ok,10].max(),
        air_ms=(1-ok.mean())*1000,onset=t,lag=row['lag_ms'],reason=row['reason'],restart=row['restart'],
        at100=ds[199],at500=ds[999],at1000=ds[1999],peak=ds.max(),past50=hit(50),past80=hit(80),
        peak_speed_mm_s=1000*np.linalg.norm(active[:,5:7],axis=1).max(),steps=len(steps))

def main(data,src,cam,prior,base,out,n):
    maps,meta=routes.prepare(data,src,cam,prior)
    jobs=[(s,d,mu) for s in ['P04','P42'] for d in ('sr9','fit1') for mu in FRICTIONS]
    out.mkdir()
    write(out/'冻结.json',dict(**meta,jobs=jobs,script=sha(Path(__file__)),design=sha(m.TEST/'condition.md'),
          reference=sha(base/'运行.json'),ms=1000,source_files=m.files('late')))
    for mu in FRICTIONS:
        folder=out/str(mu)/'45/common/common/bounded'
        (folder/'DW/ramp').mkdir(parents=True)
        write(folder/'地图.json',maps)
    with ProcessPoolExecutor(n) as pool:
        r=list(pool.map(scan,[(out,cam,*x) for x in jobs]))
        write(out/'运行.json',r)
        rows=list(pool.map(audit,[(out,maps,cam,x,base) for x in r]))
    csv_out(out/'单变量.csv',rows)
    for v in rows:print(v['site'],v['model'],v['mu'],v['contact_min'],v['contact_max'],v['lag'],v['restart'],round(v['peak'],1))
if __name__=='__main__':main(*map(Path,sys.argv[1:7]),int(sys.argv[7]))
