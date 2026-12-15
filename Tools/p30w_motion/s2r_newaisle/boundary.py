"""Post-hoc sensitivity only. Compare continuous and rounded zone membership."""
import sys,csv
from pathlib import Path
import numpy as np
from .design import ARMS,IDS,HERE,load,sha,require
from .closed_metrics import geometry
from .assess import group,output
from .offset import earlier,SITE

def read_case(base,s,arm,offset):
    folder=base/arm/'ok'/s
    d=load(folder/'单穿/设计.json')
    b,site,k=d['jobs'][0][:3]
    cfg=d['cases'][b]['cfg']['conditions'][k][s]
    with (folder/'核验/单穿.csv').open(encoding='utf-8-sig') as f:r,=csv.DictReader(f)
    body,=folder.rglob(s+'-body.npz')
    require(s==site==r['site'] and sha(body)==r['pose'],'pose source')
    with np.load(body,allow_pickle=False) as z:q=z['q']
    inside,gap=geometry(q,cfg)
    idx=np.flatnonzero(inside)
    require((len(idx)>0)==bool(r['entry_ms']) and (not len(idx) or idx[0]*.5==float(r['entry_ms']))
        and abs(gap-float(r['gap_mm']))<1e-6,'hazard audit')
    t=.5*np.arange(len(q))-cfg['reference']
    travel=cfg['side']*np.interp(t,[-3648,-1648,0,1440],[-3.,-1.75,-.72,.72])
    live=(t>=-3648)&(t<1440)
    x,y,h=cfg['anchor']
    z=(x+1j*y)+(cfg['distance']+1j*travel)*np.exp(1j*h)
    w,a,b,c=q[:,3:7].T
    yaw=np.arctan2(2*(w*c+a*b),1-2*(b*b+c*c))
    relative=(z-(q[:,0]+1j*q[:,1]))*np.exp(-1j*yaw)
    f=relative.real;l=relative.imag
    delta=np.maximum.reduce([f-1.90,-.40-f,abs(l)-.84])
    delta[~live]=np.inf
    i=int(delta.argmin())
    require((delta[i]<=.00500001)==bool(len(idx)),'rounding mismatch')
    return dict(site=s,arm=arm,offset_ms=offset,reference=cfg['reference'],trace=r['trace'],pose=r['pose'],
        entry_ms=r['entry_ms'],duration_ms=.5*len(idx),closest_ms=i/2,f_m=f[i],lateral_m=l[i],
        edge_mm=1000*(delta[i]-.005),raw_ms=.5*int((delta<=0).sum()),
        minus_cm_ms=.5*int((delta<=-.01).sum()),plus_cm_ms=.5*int((delta<=.01).sum()),
        gap_mm=gap,body_lead_ms=r['body_lead_ms'],body_overlap_ms=r['body_overlap_ms'],
        qualified=int(r['qualified']),approvals=int(r['panels']),complete=int(r['complete']),
        unknown=int(r['unknown']),docked=int(r['docked']),frames=int(r['exact_frames']),
        physics_steps=(160+int(r['end_ms'])//20)*40)
def main(path,out):
    rows=[read_case(path/'试验',s,a,0) for s in IDS for a in ARMS]
    with earlier():
        decision,arms,visits=group(path/'边界',SITE,True)
    require(len(visits)==sum(r['panels'] for r in arms),'missing inspection')
    extra=[read_case(path/'边界',SITE,a,-400) for a in ARMS]
    for r,v in zip(extra,arms,strict=True):
        require(r['trace']==v['trace'] and r['reference']==11447 and r['approvals']==v['approvals'],'intervention')
    output(out,'入区',rows+extra)
    print('rounded, raw, minus 1cm, plus 1cm',*[sum(r[k]>0 for r in rows)
        for k in ('duration_ms','raw_ms','minus_cm_ms','plus_cm_ms')])
    for r in rows+extra:
        if r['site']==SITE:print(r['arm'],r['offset_ms'],r['duration_ms'],r['edge_mm'],r['body_lead_ms'])
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
