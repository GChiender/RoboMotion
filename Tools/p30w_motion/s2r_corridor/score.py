"""Reconcile physical trajectories, rendered observations, simulated tickets and decisions."""
import sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from hashlib import sha256
from unittest.mock import patch
import numpy as np
from s2r_dispatch.collate import csv_out
from . import records as audit
from s2r_drift.run import watch,g,load,sha,require
from s2r_async.ground_score import yaw
from s2r_initial.sites_check import lower
from . import routes,mount


def folder(root,row):
    p=root/str(row['deg'])/'normal'/row['source']
    return p,p/load(p/'result.json')['name']


def support(row,physical,scans,poses):
    """Geometry is evaluated against its own archived depth. Truth remains on the scoring side."""
    weak=min(min(fit['x_support'],fit['y_support']) for t,fit in scans)
    triggered=row['drift_alarm']
    end,fit=scans[-1]
    if triggered is not None:require(end==triggered,'alarm at non-delivery')
    if triggered is None or fit['yaw_rad'] is None:
        return dict(weak=weak,last_reason=fit['reason'],alarm_source=None,zero_start=None,
                    true_deg=None,terminal_deg=None,true_mm=None,terminal_mm=None,alarm_bound_deg=None)
    ticks=poses[:,0]
    i=np.searchsorted(ticks,end)
    nz=np.flatnonzero(poses[:i,1]==0)
    a=nz[-1]+1 if len(nz) else 0
    begin=int(ticks[a])
    start=next(f for t,f in scans if t==begin+100)
    y=np.degrees(np.unwrap(yaw(physical)))
    guess=abs(np.degrees(np.angle(np.exp(1j*(fit['yaw_rad']-start['yaw_rad'])))))
    delta=np.linalg.norm(physical[:,:2]-physical[a,:2],axis=1)*1000
    return dict(weak=weak,last_reason=fit['reason'],alarm_source=end-100,zero_start=begin,
            true_deg=y[i-5]-y[a],terminal_deg=y[-1]-y[a],true_mm=delta[i-5],terminal_mm=delta[-1],
            alarm_bound_deg=guess+fit['yaw_pad_deg']+start['yaw_pad_deg'])


def single(job):
    base,layouts,cam,deg,rec,period=job
    scans=[]
    with mount.mount(deg):
        observe=watch.observe
        def diagnostic(t,*args):
            msg=observe(t,*args)
            scans.append((t,msg[-1]))
            return msg
        with patch.object(watch,'observe',diagnostic):
            r,steps,resets=audit.check((base/str(deg),layouts,cam,'持续检查',rec))
        r['deg']=deg
        for s in steps+resets:s['deg']=deg
        scene=layouts[r['site']]
        source,f=folder(base,r)
        h=load(source/'result.json')
        log=load(f/'review.json')
        with np.load(f/'trace.npz') as z,np.load(source/'monitor.npz') as monitor:
            q=np.vstack([z['warm'],z['plant'][:,:13]])
            depth=monitor['depth']
            stamps=monitor['stamps']
            require(len(stamps)==len(scans)==len(depth),'scans')
            # Resynthesize at start, at the least supported time, every 50th scan and at the end.
            test=set(range(0,len(depth),50))|{len(depth)-1,int(np.argmin([min(f['x_support'],f['y_support']) for t,f in scans]))}
            for k in test:
                t,at,*_=stamps[k]
                j=(int(at)+3180)//20
                require(at==t-100 and at==monitor['ticks'][j,0],'clock')
                ref=watch.render(scene,int(at),q[j,:7],seed=871)
                require(np.array_equal(ref['depth_mm'],depth[k]),'camera extrinsics')
            geom=support(r,q,scans,monitor['ticks'])
            minimum=lower(scene,q[159:,:2])
            path=np.linalg.norm(np.diff(q[159:,:2],axis=0),axis=1).sum()
            home=np.linalg.norm(q[-1,:2]-scene['start'])*1000.
            key=sha256(z['plant'].tobytes()).hexdigest()
            end_cmd=abs(z['command'][-1]).max()
            blocked=bool(np.any(z['observations'][:,7]))
            require(np.isfinite(q).all() and np.isfinite(z['torques']).all(),'physical data')
            if r['review_ms'] is not None:
                require(not z['requested'][r['review_ms']//20:].any(),'review')
        journals=[json.loads(x) for x in (source/'panel.jsonl').read_text().splitlines()]
        panels=[]
        for proof in log['checks']:
            ref=proof['action_id']
            entries=[x for x in journals if x.get('action')==ref]
            signed=next((x for x in log['replies'] if x['id']==ref and x['accepted']),None)
            expected=['normal','consumed'] if signed else ['normal']
            require([x['kind'] for x in entries]==expected and entries[0]['ms']==proof['ms']
               and (not signed or entries[1]['ms']==signed['ms']),'panel order')
            panels.append(dict(site=r['site'],model=r['model'],deg=deg,station=proof['station'],
                ms=proof['ms'],label=proof['predicted'],action=ref,signed=int(signed is not None)))
        stable=r['speed_final_mm_s']<=10 and r['spin_final']<=.05
        passed=int(r['completed'] and minimum>=.67 and blocked and end_cmd==0 and home<=80 and stable
            and len(panels)==3 and all(v['signed'] for v in panels))
        r.update(**geom,layout=scene['label'],tasks=h['n'],photos=len(panels),signed=sum(v['signed'] for v in panels),
            distance_m=path,home_mm=home,clearance_m=minimum,stable=int(stable),blocked=int(blocked),
            reused_noise=max(0,len(q)-period),redrawn=len(test),plant=key,strict=passed)
        return r,steps,resets,panels


def compare(base,rows):
    a,b=rows
    require(a['deg']==0 and b['deg']==45 and (a['site'],a['model'])==(b['site'],b['model']),'pair')
    f,g_=[folder(base,x)[1] for x in rows]
    with np.load(f/'trace.npz') as z,np.load(g_/'trace.npz') as y:
        require(np.array_equal(z['warm'],y['warm']),'preheat')
        ob=z['observations'];v=y['observations']
        n=min(len(ob),len(v))
        mismatch=(ob[:n]!=v[:n]).any(1)
        where=np.flatnonzero(mismatch)
        before=int(where[0]) if len(where) else n
        for name in ('command','requested','plant','mit','torques'):
            require(np.array_equal(z[name][:before],y[name][:before]),name+' prefix')
        if len(ob)==len(v)==before:
            require(a['plant']==b['plant'] and a['strict']==b['strict'],'decision')
    return dict(site=a['site'],model=a['model'],label=a['layout'],straight=a['reason'],diagonal=b['reason'],
        straight_ok=a['strict'],diagonal_ok=b['strict'],delta=b['strict']-a['strict'],
        first_divergence_ms=before*20 if before<n else None,common_steps=before,identical=int(a['plant']==b['plant']),
        straight_acks=a['steps'],diagonal_acks=b['steps'],distance_m=b['distance_m'],terminal_mm=b['home_mm'])


def main(root,source,cam,out):
    g.d.offline()
    layouts=load(source/'全部地图.json')
    plan=load(root/'冻结.json')
    results=load(root/'运行.json')
    require(sha(source/'全部地图.json')==plan['geometry'] and plan['script']==sha(Path(routes.__file__)) and
            sha(Path(mount.__file__))==plan['mount'] and len(results)==148,'script')
    jobs=[]
    for expected,key,entry in zip(routes.grid(layouts),plan['grid'],results,strict=True):
        site,model,deg=key
        record=entry['entry']
        require((record['row']['site'],record['row']['model'],entry['deg'])==tuple(key)==expected,'key')
        require(load(root/str(deg)/f'{site}_{model}.json')==entry,'trial')
        jobs.append((root,layouts,cam,deg,record,plan['noise_ticks']))
    with ProcessPoolExecutor(14) as pool:data=list(pool.map(single,jobs))
    rows=[r[0] for r in data]
    pairs=[compare(root,rows[i:i+2]) for i in range(0,len(rows),2)]
    out.mkdir()
    csv_out(out/'配对.csv',pairs)
    for idx,name in enumerate(['任务','回执','恢复','点检']):
        values=rows if not idx else [s for batch in data for s in batch[idx]]
        csv_out(out/(name+'.csv'),values)
        print(name,len(values))
    for deg in (0,45):
        group=[r for r in rows if r['deg']==deg]
        print(deg,Counter((r['reason'],r['strict']) for r in group))
    print(Counter(x['delta'] for x in pairs))


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
