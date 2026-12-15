"""Recompute all decisions and audit closed-loop cases. No simulator controls."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
import numpy as np
from s2r_provenance import trials, audit, window
from s2r_provenance.trials import m, read, csv_out, verify
from s2r_dispatch.collate import require, load, sha, write
from . import recover, recover_run as run


def credit(onset,deadline,alarm,review,restarted,permits,targets,commands):
    return bool(alarm is not None and onset<=alarm<=deadline and review==alarm
                and restarted is None and not (permits or targets or commands))


def replay(center,rows):
    cross=recover.Cross(center)
    old=window.Pending(4)
    first=first_old=None
    for r in rows:
        t=r['t']
        cause=cross.step(t,r['local'],r['payload'])
        bad=old.step(t,r['local'],r['blocked'],r['since'])
        require(cause==r['issue'] and cross.margin==r['margin'] and bad==r['window'],'check')
        if cause and first is None:
            first=t
        if bad and first_old is None:
            first_old=t
    return first,first_old,cross.fault


def historical(args):
    base,center,row,reset=args
    site=row['site']
    folder=base/row['source']
    info=load(folder/'result.json')
    trace=folder/info['name']/'trace.npz'
    require(sha(trace)==row['trace'] and sha(folder/'hold.npz')==info['proof_sha'],'history')
    with np.load(trace) as z,np.load(folder/'hold.npz') as hold:
        ob=z['observations']
        pos=np.vstack([z['warm'][:,:3],z['plant'][:-1,:3]])
        peak=float(hold['peak_xy'].max())
    require(len(pos)==len(ob)+159 and np.array_equal(ob[:,0],np.arange(len(ob))*20),'timeline')
    require(np.max(np.abs(pos[159:,:2]-ob[:,2:4]))<=.000000501,'alignment')
    stream=recover.Cross(center)
    early=None
    for i in range(len(pos)):
        t=i*20-3180
        if t<0:
            xy=[round(float(z),6) for z in pos[i,:2]]
        else:
            xy=ob[i-159,2:4].tolist()
        packet=recover.measure(pos[i-2],center,i-2,t-40) if i>=2 else None
        failure=stream.step(t,xy,packet)
        if failure and early is None:
            early=t
    return dict(site=site,label=row['layout'],prior=int(row['strict']),resume=reset,first=early,
                issue=stream.fault,checks=len(pos)-2,missed=int(early is not None),
                before_resume=int(early is not None and reset is not None and early<=reset),
                margin_mm=stream.margin*1000,peak_mps=peak,trace=row['trace'])


def history(prior,out,n):
    maps,meta,cam=run.inputs(prior)
    work=[]
    hashes={p:h for h,p in (s.split('  ',1) for s in (prior/'SHA256SUMS').read_text().splitlines())}
    for name,tree in [('视场','视场'),('新图','新图/lens')]:
        root=prior/tree/'45/normal'
        def table(label):
            path=prior/(name+'复核')/(label+'.csv')
            require(hashes['./'+str(path.relative_to(prior))]==sha(path),'old report')
            return [r for r in read(path) if r.get('method','lens')=='lens']
        restarts={r['site']:int(r['ms']) for r in table('恢复')}
        for row in table('任务'):
            s=row['site']
            center=tuple(float(v)/2 for v in maps[s]['size'])
            folder=root/row['source']
            for name_ in ['hold.npz','result.json']:
                path=folder/name_
                require(hashes['./'+str(path.relative_to(prior))]==sha(path),'history hash')
            work.append((root,center,row,restarts.get(s)))
    require(len(work)==len({k[2]['site'] for k in work})==80,'coverage')
    with ProcessPoolExecutor(n) as pool:
        results=list(pool.map(historical,work))
    results.sort(key=lambda r:r['site'])
    csv_out(out/'历史.csv',results)
    print('history',len(results),sum(r['prior'] for r in results),
          sum(r['missed'] for r in results),max(r['peak_mps'] for r in results),flush=True)


def envelope(rows,deadline,onset):
    """Independent vectorized replay, including weaker metrology assumptions."""
    end=(deadline+3180)//20+1
    samples=rows[2:end]
    d=np.asarray([r['payload']['ranges'] for r in samples]).reshape(-1,2,2)
    times=np.asarray([r['t'] for r in samples])
    local=np.asarray([r['local'] for r in rows[:end-2]])
    a,b=d[:,:,0],d[:,:,1]
    estimate=(a*a-b*b)/48
    residual=estimate-local
    results=[]
    for um in [50,200,500,1000,2000]:
        for us in [250,1000,2000,4000]:
            bound=(a+b)*um*1.e-6/24+.5*us*1.e-6+.0000005+2.e-10
            lower=np.maximum.accumulate(residual-bound,axis=0)
            upper=np.minimum.accumulate(residual+bound,axis=0)
            fail=np.flatnonzero((lower>upper).any(axis=1))
            stamp=int(times[fail[0]]) if len(fail) else None
            results.append(dict(range_um=um,sync_us=us,first=stamp,cutoff=deadline,
                                timely=int(stamp is not None and onset<=stamp<=deadline)))
    return results


def stereo_input(points):
    return [[round(float(x),3),round(float(y),3)] for x,y in points]


def delivered(item,folder,z,maps):
    require(sha(folder/'ranges.jsonl')==item['source'] and sha(folder/'witness.npz')==item['witness'],
            'changed measurements')
    rows=[json.loads(s) for s in (folder/'ranges.jsonl').read_text().splitlines()]
    require(replay(item['center'],rows)==(item['alarm'],item['window_alarm'],item['reason']),'first veto')
    arm,mode,um,site,model=item['job']
    require(list(np.array(maps[site]['size'])/2)==item['center'],'center')
    onset=item['entry']['row']['onset']
    ob=z['observations']
    received=np.asarray([r['local'] for r in rows])
    require(np.array_equal(received[159:-1],ob[:,2:4]),'odometry delivery')
    q=np.vstack([z['warm'],z['plant'][:,:13]])
    require(len(rows)==len(q),'sample count')
    with np.load(folder/'witness.npz') as w:
        info=dict(alarm=item['stereo_alarm'],reason=item['stereo_issue'],observations=item['seen'],
                  site=site,seed=item['seed'],method=mode)
        audit.check_visual(w,info)
        audit.projections(w,q,info,onset,maps)
        require(np.array_equal(w['local'][:,7:],stereo_input(received)),'stereo input')
    worst=0.
    for i,row in enumerate(rows):
        t=i*20-3180
        require(t==row['t'],'timeline')
        active=onset is not None and t>=onset
        pose=q[(onset+3180)//20] if active else q[i]
        xy=[round(float(v),6) for v in pose[:2]]
        if active:
            xy[0]=run.inject(xy[0],t-onset,um)
        require(xy==row['local'],'input corruption')
        if i+2>=len(rows):
            continue
        target=q[i]
        if arm=='shared' and active:
            target=pose.copy()
            target[0]=run.inject(target[0],t-onset,um)
        packet=rows[i+2]['payload']
        require(recover.measure(target,item['center'],i,t)==packet,'range projection')
        ideal=recover.ideal(target,item['center'])
        worst=max(worst,max(abs(x-y) for x,y in zip(ideal,packet['ranges'])))
    require(worst<=recover.EPS+1.e-11,'range assumption')
    return rows,worst


def evaluate(args):
    prior,out,maps,meta,cam,item=args
    task=item['job']
    arm,mode,um,site,model=task
    normal=mode=='clean'
    work=run.location(out,task)
    require(load(work/f'{site}_{model}.json')==item,'job')
    rec=item['entry']
    r=rec['row']
    folder=work/'45'/rec['trial']/r['folder']
    root=folder/load(folder/'result.json')['name']
    require(sha(root/'trace.npz')==r['trace'],'trace')
    with verify.calibration('late'):
        if normal:
            info,steps,resets,photos=m.score.single((work,maps,cam,45,rec,meta['noise_ticks']))
        else:
            with m.mount.mount(45):
                info,steps,resets=m.records.check((work/'45',maps,cam,'持续检查',rec))
    review=load(root/'review.json')
    resume=[v[1] for v in review['restarts']]
    require(len(resume)<=1 and len(resume)==len(resets),'recovery count')
    release=resume[0] if resume else None
    t0=r['onset']
    if normal:
        paired=prior/'视场/45/normal'/r['folder']
    else:
        control=run.location(out,('baseline',*task[1:]))
        paired=control/'45/common'/r['folder']
    ref_root=paired/load(paired/'result.json')['name']
    ref=load(ref_root/'review.json')
    deadline=ref['restarts'][0][1]
    original=load(paired/'monitor.json')
    require(original['onset']==t0 and sha(ref_root/'trace.npz')==original['trace'],'original')
    if not normal:
        require(original['release']==deadline,'baseline release')
    key=dict(arm=arm,method=mode,jitter_um=um,site=site,model=model)
    with np.load(root/'trace.npz') as z,np.load(ref_root/'trace.npz') as y,np.load(folder/'hold.npz') as h:
        rows,worst=delivered(item,folder,z,maps)
        alarm=item['alarm']
        same=arm=='baseline' or alarm is None
        n=len(y['command']) if same else alarm//20
        for field in ['command','requested','plant','observations','mit','torques']:
            require(np.array_equal(y[field][:n],z[field][:n]),'history '+field)
        require(np.array_equal(y['warm'],z['warm']),'warm state')
        if same:
            require(len(y['command'])==len(z['command']),'whole history')
        ob=z['observations']
        first=(t0 if t0 is not None else deadline)//20
        k=deadline//20
        req=z['requested']
        cmd=z['command']
        permit=ob[first:,17]
        require(y['observations'][k,17] and y['requested'][k].any() and y['command'][k].any(),
                'prior actual motion')
        if normal:
            require(sha(root/'trace.npz')==original['trace'],'P09 baseline mismatch')
        approved=None if normal or arm=='baseline' else int(credit(t0,deadline,alarm,info['review_ms'],
            release,permit.any(),req[first:].any(),cmd[first:].any()) and r['reason']=='range_disagreement')
        params=[]
        if arm=='baseline':
            params=[dict(**key,**values) for values in envelope(rows,deadline,t0)]
            require(params[0]['first']==alarm,'independent estimate')
        def displacement(data,at):
            return float(1000*np.linalg.norm(data[at//20-1,:2]-data[first-1,:2]))
        body=z['plant']
        summary=dict(**key,origin_ms=t0,base_resume=deadline,actual_resume=release,review_ms=info['review_ms'],
                range_alarm=alarm,delay=None if alarm is None or normal else alarm-t0,
                stereo_alarm=item['stereo_alarm'],constant_alarm=item['window_alarm'],
                reason=r['reason'],prevented=approved,strict=info.get('strict'),steps=info['steps'],
                resumes=len(resets),signed=info.get('signed'),home_mm=info.get('home_mm'),elapsed=info['end_ms'],
                comparisons=len(rows)-2,max_speed=float(h['peak_xy'].max()),error_um=worst*1e6,
                base_mm=None if normal else displacement(y['plant'],deadline),
                alarm_mm=None if alarm is None else displacement(body,alarm),
                this_mm=None if normal or release is None else displacement(body,release),
                on_ticks=int(permit.sum()),requests=int(req[first:].any(axis=1).sum()),
                commands=int(cmd[first:].any(axis=1).sum()),base_permit=int(y['observations'][k,17]),
                permit=int(ob[k,17]),trace=r['trace'],baseline_trace=original['trace'],source=item['source'])
        for name,data in [('old_req',y['requested']),('old_cmd',y['command']),('req',req),('cmd',cmd)]:
            for axis,v in zip(['vx','vy','wz'],data[k]):
                summary[name+'_'+axis]=v
    return summary,params


def analyze(prior,out,dest,n):
    maps,meta,cam=run.inputs(prior)
    items=load(out/'运行.json')
    design=load(out/'冻结.json')
    require([list(job) for job in run.jobs()]==design['jobs']==[e['job'] for e in items],'matrix')
    require(design['code']==run.code() and design['generated']==trials.files() and
            design['world']==m.files('late') and design['prior']==trials.PRIOR and
            all(design[k]==v for k,v in meta.items()),'frozen inputs')
    with ProcessPoolExecutor(n) as pool:
        scores=list(pool.map(evaluate,[(prior,out,maps,meta,cam,item) for item in items]))
    csv_out(dest/'配对.csv',[s[0] for s in scores])
    csv_out(dest/'误差界.csv',[p for s in scores for p in s[1]])


if __name__=='__main__':
    prior,case,dest=map(Path,sys.argv[1:4])
    workers=int(sys.argv[4])
    dest.mkdir()
    analyze(prior,case,dest,workers)
    history(prior,dest,workers)
