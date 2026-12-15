"""Reconstruct the monitor separately from arrival and link all physical receipts."""
from contextlib import contextmanager,ExitStack
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import numpy as np
from s2r_dispatch.collate import read,csv_out
from .matrix import score,routes,records,watch,mount,g,load,write,sha,require
from . import matrix,drag_run,optics,measure

@contextmanager
def calibration(mode):
    if mode=='drag':
        yield
        return
    # In the archived monitor the calibration comes from the manifest. The navigation
    # frames are still decoded inside prior.check_geometry with their own intrinsics.
    ref=records.prior
    alias=SimpleNamespace(CALIBRATION=optics.CAL,tracecheck=ref.tracecheck,Image=ref.Image,
                            check_geometry=ref.check_geometry)
    diagonal=mount.mount
    @contextmanager
    def lens(angle):
        require(angle==45,'sensor angle')
        with diagonal(45),optics.camera():yield
    with patch.object(records,'prior',alias),patch.object(mount,'mount',lens):
        yield

def plantcheck(p,site,model,case,mode,ref,*,paired=None):
    root=p/load(p/'result.json')['name']
    with np.load(root/'trace.npz') as z,np.load(p/'monitor.npz') as m:
        ticks=m['ticks']
        q=np.vstack([z['warm'],z['plant'][:,:13]])
        parts=measure.holds(ticks[:,0],ticks[:,1],q)
        stats=dict(on_ticks=0,first_change_ms=None,peak_nm=0.,saturated=0,tracking=None,
            episodes=len(parts),over_episodes=sum(s['first_over'] is not None for s in parts),
            worst_mm=max(s['peak_mm'] for s in parts),worst_deg=max(s['peak_deg'] for s in parts))
        for part in parts:part.update(site=site,model=model,scenario=case)
        if mode=='late':
            start=load(root/'review.json')['start']
            require(start is not None and start>=30000,'late onset')
            return stats,parts
        mit=z['mit'][:,-4:,2]
        if mode=='drag':
            with np.load(p/'hold.npz') as h:
                target=measure.efforts(h['clock'][160:,5:9],m['anchors'][80:,1].astype(bool))
            delta=abs(target).max(1)
            require(np.allclose(mit,target,atol=1.e-12,rtol=0),'actuator')
            stats.update(on_ticks=int(np.count_nonzero(delta)),peak_nm=delta.max(),saturated=int((delta==1.2).sum()))
        before=(paired if paired else ref/'双向对照/45/normal')/load(p/'monitor.json')['folder']
        with np.load(before/load(before/'result.json')['name']/'trace.npz') as y:
            keys=['mit','torques','observations','command','requested','plant']
            a,b=len(y['plant']),len(z['plant'])
            n=min(a,b)
            require(np.array_equal(z['warm'],y['warm']),'warmup')
            cause='mit' if mode=='drag' else 'observations'
            change=np.flatnonzero((z[cause][:n]!=y[cause][:n]).reshape(n,-1).any(axis=1))
            k=int(change[0]) if len(change) else n
            for key in keys:
                require(np.array_equal(z[key][:k],y[key][:k]),'different history '+key)
            if k<n:
                stats.update(first_change_ms=k*20)
                if mode=='drag':
                    diff=z['mit'][k]-y['mit'][k]
                    require(not diff[:-4].any() and not diff[-4:,[0,1,3,4,5]].any()
                        and np.array_equal(z['command'][k],y['command'][k]),'first change')
            stats.update(tracking=int(k==a==b))
        return stats,parts

def single(job):
    root,maps,cam,mode,item,period,previous,ref=job
    rec=item['entry']
    row=rec['row']
    site,model,case=row['site'],row['model'],rec['trial']
    p=root/'45'/case/row['folder']
    with calibration(mode):
        if mode=='late':
            with mount.mount(45):
                info,acks,resets=records.check((root/'45',maps,cam,'持续检查',rec))
            checks=[]
            require(info['review_ms'] is not None and info['onset'] is not None,'missing trigger')
            with np.load(p/load(p/'result.json')['name']/'trace.npz') as z:
                require(not z['command'][info['review_ms']//20:].any(),'command after fault')
        else:
            info,acks,resets,checks=score.single((root,maps,cam,45,rec,period))
            before=previous[site]
            info.update(original=before['reason'],baseline=int(before['strict']),
                delta=info['strict']-int(before['strict']))
    extra,parts=plantcheck(p,site,model,case,mode,ref)
    info.update(extra)
    return info,acks,resets,checks,parts

def verify(root,src,cam,ref,out,workers):
    g.d.offline()
    routes.old.s.m.parent.route.original(cam)
    maps=load(src/'全部地图.json')
    design=load(root/'冻结.json')
    mode=design['mode']
    cfg=drag_run.files() if mode=='drag' else matrix.files(mode)
    grid=[(s,'sr9','normal') for s in drag_run.GRID] if mode=='drag' else matrix.grid(mode,maps)
    if mode=="drag" and design.get("split")=="extended":
        from . import extend
        cfg=extend.files()
        grid=extend.jobs(maps)
    require(cfg==design['files'] and design['previous']==sha(ref/'SHA256SUMS')==matrix.OLD and
            design['geometry']==sha(src/'全部地图.json') and design['extrinsic_deg']==45,'unexpected code or source')
    previous={r['site']:r for r in read(ref/'路线审核/任务.csv') if r['deg']=='45' and r['model']=='sr9'}
    jobs=[]
    for key,expected,item in zip(grid,design['jobs'],load(root/'运行.json'),strict=True):
        rec=item['entry']
        site,model,case=key
        require((rec['row']['site'],rec['row']['model'],rec['trial'])==tuple(expected)==key
             and item==load(root/f'{site}_{model}_{case}.json') and mode==item['mode'] and
             measure.check_lens(item,design['sensor']),'record')
        jobs.append((root,maps,cam,mode,item,design['noise_ticks'],previous,ref))
    with ProcessPoolExecutor(workers) as pool:data=list(pool.map(single,jobs))
    out.mkdir()
    for i,name in enumerate(['任务','回执','恢复','点检','连续零速']):
        items=[e[0] for e in data] if i==0 else [r for e in data for r in e[i]]
        if items:csv_out(out/(name+'.csv'),items)
        print(name,len(items))
    rows=[e[0] for e in data]
    if mode!='late':
        print(mode,sum(e['baseline'] for e in rows),sum(e['strict'] for e in rows),
              sum(e['tracking'] for e in rows),sum(e['over_episodes'] for e in rows))
        for e in rows:
            if not e['baseline'] or not e['strict']:
                print(e['site'],e['original'],e['reason'],round(e['worst_mm'],2),round(e['worst_deg'],3))
    else:
        for e in rows:print(e['site'],e['model'],e['scenario'],e['reason'],e['restart'],e['lag_ms'],e['peak_mm'])
if __name__=='__main__':verify(*map(Path,sys.argv[1:6]),int(sys.argv[6]))
