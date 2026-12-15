"""Independent time and permission audit. Graph authorization and execution are distinct."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
from s2r_blind import audit
from s2r_impact.score import episodes
from s2r_mission.branch import csv_out,read
from .missions import design,OLD,FAMILIAR,EXTRA,e,require,sha,run

original=audit.metrics
load=e.receipts.read


def settled(entry,peak,spin,enabled,cmd):
    if entry is None or entry<500:return False
    # 25 whole 20 ms intervals plus any partial interval containing the crossing.
    left=int(entry//20)-25
    right=int(np.ceil(entry/20))
    window=slice(left,right)
    return bool(right<=min(len(a) for a in (peak,spin,enabled,cmd))
            and np.all(peak[window]<=.01) and np.all(spin[window]<=.05)
            and not np.any(enabled[window]) and not np.any(cmd[window]))


def verify_gate(path,ob,scan,requests,commands,restarts,home,xy,spin):
    rows=load(path)
    arrival=clear=None
    release=None
    last=-1
    previous=None
    for i,item in enumerate(rows):
        t=20*i
        if i==len(ob):
            require(item['phase']=='review' and not item['allowed'] and item['t']==t
                    and not item['healthy'] and not release,'final review')
            continue
        o=ob[i]
        before=bool(o[7] or t in restarts)
        clean=bool(o[10] and not o[11])
        require(item['t']==o[0]==t and list(o[2:4])==item['xy'] and abs(o[4]-item['yaw'])<1e-12
                and item['still']==o[6] and item['healthy']==bool(o[19] and not o[18])
                and item['range_ms']==scan[i,1] and item['age_ms']==o[16] and item['serial']==o[15]
                and item['free']==clean and item['blocked']==before,'input provenance '+str((path,t)))
        if not item['healthy']:
            require(item['phase']=='review' and not item['allowed'] and not o[9] and not release,'fault')
            continue
        if i:
            delta=o[15]-ob[i-1,15]
            require(delta in (0,1) and scan[i,1]>=scan[i-1,1]
                    and abs(20-o[16]+ob[i-1,16]-100*delta)<=(1 if delta else 1e-6),'order')
        if o[15]!=last:previous=t
        require(0<=t-scan[i,1]<=100 and 0<=o[16]<=230 and o[15]>=last and t-previous<=230,'stale')
        last=o[15]
        if not (o[6] and np.linalg.norm(o[2:4]-home)<=.08 and abs(o[4])<=np.deg2rad(5)):
            arrival=clear=None
        else:
            if arrival is None:arrival=t
            if not clean:clear=None
            elif clear is None:clear=t
        permit=bool(t%200==0 and clear is not None and t-clear>=2000 and t-arrival>=3000
                    and not before and clean and item['ok'] is True and o[19] and not o[18])
        require(not release and item['allowed']==permit==bool(o[9]) and item['arrival']==arrival
                and item['since']==clear and item['phase']==('pass' if permit else 'locate' if arrival is None else 'observe'),
                'incorrect decision '+str((path,t)))
        if permit:release=t
    stop=len(rows)-int(release is not None)
    require(stop>0 and not requests[:stop].any() and not commands[:stop].any() and not ob[:stop,17].any()
            and (release is not None or stop==len(ob)+1 or stop==len(ob)),'early departure')
    if release is not None:
        i=release//20
        require(settled(release,xy,spin,ob[:,17],commands) and ob[i-100:i+1,10].all()
                and not ob[i-100:i+1,11].any() and ob[i-150:i+1,6].all(),'departure evidence')
    return release


def partial(q,c,log,ob,scan):
    # An early REVIEW is not a completed encounter. No extrapolation beyond recorded physics.
    n=len(ob)
    require(len(q)==40*n+1 and np.isfinite(q).all() and log['reason']!='complete'
            and log['events'][-1]['status']=='REVIEW','invalid truncation')
    present,inside,ext,mask,hidden,gap,*_=audit.geometry(c,q)
    require((scan[:n,2][(ext&~hidden)[:-1:40]]==0).all(),'range mask')
    events=episodes(inside[:-1],ob[:,17],ob[:,7])
    touched=(inside[:-1].reshape(n,40).sum(axis=1)*.5)*ob[:,17]
    overlap=float(touched.sum())
    return dict(entry_ms=events[0]['start'] if events else None,horizon_ms=20*n,holds=None,
                restarts=len(log['restarts']),stopped=None,stopped_before=None,hold_ms=None,
                episodes=len(events),missed=sum(u['missed'] for u in events),gap_mm=float(gap.min()) if present.any() else None,
                overlap_ms=overlap,masked_permit_after260_ms=None,empty_stop=None,unneeded=None),[]


def measure(path,q,s,c,z,body,log,ob,h,scan):
    end=min(audit.world.MS,len(ob)*20)
    full=end>=c['at']+c['start']+3980
    require(len(q)==end*2+1 and np.array_equal(q[::40],body[:len(q[::40]),:7]),'body')
    data,_=original(q,s,c,z,body,log,ob,h,scan) if full else partial(q,c,log,ob,scan)
    ticks=end//20
    inside=audit.geometry(c,q)[1][:-1].reshape(ticks,40)
    present=inside.sum(axis=1)*.5
    times=np.arange(len(ob))*20
    events=log['events']
    clock=np.array([x['ms'] for x in events])
    require(clock[0]==0 and np.all(np.diff(clock)>0),'graph clock')
    high=np.array([x['permit'] for x in events])[np.searchsorted(clock,times,'right')-1]
    enabled=ob[:,17].astype(bool)
    require(np.all(enabled<=high),'missing authority')
    upper=present*high[:ticks]
    lower=present*enabled[:ticks]
    require(lower.sum()==data['overlap_ms'],'execution')
    req=z['requested'];cmd=z['command']
    xy=h['peak_xy'][160:];spin=h['peak_spin'][160:]
    still=settled(data['entry_ms'],xy,spin,enabled,cmd)
    restart={v for _,v,_ in log['restarts']}
    handover=verify_gate(path,ob,scan,req,cmd,restart,s['start'],xy,spin) if path else None
    started=np.flatnonzero(enabled)
    first=int(started[0]*20) if len(started) else None
    if path:require(handover==first,'release vs actual')
    locked=[x for x in events if x['status']=='REVIEW']
    revoked=None
    if locked:
        revoked=locked[0]['ms']
        j=revoked//20
        require(all(x['status']=='REVIEW' and not x['permit'] and {'STOP','ALERT'}<=set(x['effects'])
                for x in events if x['ms']>=revoked) and not enabled[j:].any() and not req[j:].any()
                and not cmd[j:].any(),'after review')
        if log['reason']=='hold_timeout':
            onset=np.flatnonzero(np.diff(np.r_[0,ob[:j+1,7]])>0)[-1]*20
            require(revoked-onset==8000,'hold timeout')
        if log['reason']=='action_timeout':
            accepted=max(x['ms'] for x in events if x['status']=='ACCEPTED')
            require(revoked-accepted==30000,'action timeout')
    require(bool(locked)==(log['reason']!='complete'),'terminal')
    data.update(truncated=int(not full),high_ms=float(upper.sum()),first_ms=first,release_ms=handover,
                still500=int(still),review_ms=revoked,post_review_nonzero=0 if locked else None,
                gate_sha=sha(path) if path else None)
    rows=[dict(t=i*20,inside_ms=present[i],graph=int(high[i]),graph_overlap_ms=upper[i],
          enabled=int(enabled[i]),overlap_ms=lower[i],blocked=int(ob[i,7]),stopped=int(ob[i,6]),
          peak=xy[i],spin=spin[i],cmd=float(np.linalg.norm(cmd[i])),free=int(ob[i,10] and not ob[i,11]),
          age=ob[i,16],stamp=scan[i,1]) for i in range(ticks)]
    return data,rows


def one(args):
    root,cfg,model,key,rec,branch=args
    s,k,a=key
    gate=root/k/a/(s+'-gate.json') if branch=='watch' else None
    with patch.object(audit,'metrics',lambda *v:measure(gate,*v)):
        groups=audit.one(args[:5])
    r,=groups[0]
    r['source']=str(Path('候位' if branch=='prior' else branch)/r['source'].split('/',1)[1])
    require(sha(root/r['source'].split('/',1)[1])==r['trace'],'link')
    for g in groups:
        for v in g:v.update(branch=branch)
    r['passed']=int(bool(r['clean'] and not r['truncated'] and not r['masked_permit_after260_ms']
                       and (not r['target'] or r['still500'])))
    return groups


def inputs(folder):
    ref=OLD/'候位'
    prior=load(ref/'设计.json')
    jobs=[]
    for arm in ['control','watch','prior']:
        root=ref if arm=='prior' else folder/arm
        if arm=='prior':
            cfg=prior
        else:
            cfg,model=design(arm)
        require(cfg==load(root/'设计.json'),'design')
        for key,rec in zip(cfg['jobs'],load(root/'回执.json'),strict=True):
            if key[2]=='lookout':
                jobs.append((root,cfg,model,key,rec,arm))
    return jobs


def summarize(folder,out,n):
    todo=inputs(folder)
    with ProcessPoolExecutor(n) as pool:values=list(pool.map(one,todo))
    out.mkdir()
    rows,steps,photos,ticks=[[r for group in gs for r in group] for gs in zip(*values,strict=True)]
    require(len(rows)==144 and len(photos)==sum(r['signed'] for r in rows),'count')
    ref={(r['site'],r['kind'],r['branch']):r for r in rows}
    source={(key[0],key[1],arm):cfg['conditions'][key[1]][key[0]] for _,cfg,_,key,_,arm in todo}
    pairs=[]
    for s in run.SITES:
        for k in FAMILIAR+EXTRA:
            tag='prior' if k in FAMILIAR else 'control'
            old=ref[s,k,tag];new=ref[s,k,'watch']
            require(source[s,k,tag]==source[s,k,'watch'] and old['provider']==new['provider'],'pair')
            pairs.append(dict(site=s,kind=k,schedule='new' if k in EXTRA else 'known',target=new['target'],
                         old=old['trace'],new=new['trace'],old_ok=old['passed'],new_ok=new['passed'],
                         baseline=old['reason'],candidate=new['reason'],
                         old_ms=old['overlap_ms'],new_ms=new['overlap_ms'],old_gap=old['gap_mm'] if not old['truncated'] else None,new_gap=new['gap_mm'] if not new['truncated'] else None,
                         delta_ms=new['end_ms']-old['end_ms'] if old['strict'] and new['strict'] else None))
    for name,items in [('任务',rows),('签收',steps),('点检',photos),('时序',ticks),('配对',pairs)]:
        cols=list(items[0])
        require(all(set(row)<=set(cols) for row in items),'unexpected columns')
        csv_out(out/(name+'.csv'),[dict.fromkeys(cols)|row for row in items])
        print(name,len(items))


if __name__=='__main__':summarize(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
