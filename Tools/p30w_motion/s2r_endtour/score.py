"""Rescore the two orders from physical telemetry, replay camera rays separately."""
import json,sys,time
from pathlib import Path
from unittest.mock import patch
from functools import lru_cache
import numpy as np
from s2r_sameworld import audit as ref,pixels as px,pixels_pose as pp
from s2r_sameworld.audit import one,load,output,visits,graph,handoff,revoked,finish
from .source import PRIOR,HERE,PIN,require,sha
from .drive import SITES,EXTRA
from . import timing

SUITE=EXTRA+tuple(('full',s) for s in SITES)
SRC=HERE/'物理'

def classify(done,defer,reason):
    if defer and reason=='complete' and done==1:return 'deferred'
    if not defer and reason=='complete' and done==2:return reason
    if not defer and reason!='complete' and done in (0,1):return reason
    raise ValueError('outcome not supported by both orders')

def budget(t,horizon):
    slack=(horizon-t)-t-13200
    return dict(home_ms=t,horizon_ms=horizon,forecast_ms=t+t+3200,observation_ms=3200,
        reserve_ms=10000,remaining_ms=horizon-t,slack_ms=slack,dispatch=slack>=0)

@lru_cache(3)
def reference(arm):
    t,k,m=timing.load_tape(arm)
    return np.asarray(t,dtype='i8'),k,m

def provenance(folder,arm,site,design,r):
    reg=design['unified']
    auth=reg['sameworld']
    claim=reg['endtour']
    table,key,measure=reference(arm)
    here=Path(ref.__file__).parent
    require(not design['device'] and not r['hardware'] and r['offline'] and auth['parent']==sha(ref.PARENT.parent/'SHA256SUMS')
       and auth['plan']==sha(PRIOR/'plan.md') and auth['arm']==r['arm']=='normal' and
        all(sha(here/(k+'.py'))==h for k,h in (auth['code']|reg['revisit']).items()) and
        reg['anchor']==sha(here/'anchor.py') and auth['clock']==key,'unbound run')
    horizon=900000 if arm=='legacy' else 1200000
    codes=['source','drive','admission']+([] if arm=='legacy' else ['timing'])
    expected=dict(mode=arm,site=site,source=key,measurement=measure,horizon_ms=horizon,
        exposure_ms=1200000 if arm=='full' else 900000,parent=PIN,offline=True,device=False,
        plan=sha(HERE/'plan.md'),rule=sha(HERE/'dispatch.md'),
        code={n:sha(Path(__file__).with_name(n+'.py')) for n in codes})
    require(claim==expected and sha(PRIOR.parent/'SHA256SUMS')==PIN,'changed policy')
    return table,horizon

def check_gate(folder,r,horizon,case):
    t=r['cut']
    if not t:
        require(not list(folder.rglob('budget.json')),'unearned dispatch')
        return None,None
    home=load(one(folder,'home.json'))
    row=budget(t,horizon)
    require(load(one(folder,'budget.json'))==dict(**row,site=case['site'],first=home['session'],
         route=case['route_sha']) and home['route']==case['route_sha'] and home['home']==t,'invalid forecast')
    return home,row

def camera(src,folder,site,table,review,design,trace,r,case,defer):
    raw=one(folder,'camera.npz')
    end=r['counter']
    with np.load(raw) as z:pairs=z['pairs']
    tail=px.check_clock(table,pairs,end)
    if not defer:
        seam=px.audit_handoff(trace,r,pairs,end)
    else:
        serial=load(one(folder,'home.json'))['serial']
        seam=dict(cut_ms=end,release_ms=None,boundary_count=1,checked_states=45,window_ticks=0,
            home_serial=serial,release_serial=None,home_inflight=int((pairs[:,4]>end*px.MS).sum()),
            first_new_serial=None,first_new_front_ns=None,release_front_ns=None,release_rear_ns=None,
            release_age_ms=None,second_ticks=0,second_pairs=0,boundary_sha=sha(one(folder,'boundary.npz')))
    with patch.object(px.audit,'sequence',lambda _:table),patch.object(px.audit.Room,'frame',px.reference2):
        stats,_=px.audit.camera(raw.parents[1],trace,'normal',review,design)
    require(stats['pairs']==len(pairs) and stats['pixels']==2*len(pairs) and
            stats['delivered']+stats['pending']==len(pairs),'dropped frames')
    if tail:require(stats['fault_ms'] is not None and stats['fault_ms']>=pairs[-1,2]/px.MS,'lost end')
    row=dict(arm='normal',site=site,source=str(trace.relative_to(src)),trajectory_ticks=end//20,
        end_ms=end,trace_sha=case['npz'],review_sha=case['decision'],rounds_sha=sha(one(folder,'rounds.json')),
        design_sha=sha(one(folder,'设计.json')),tail_ms=tail,tape_exhausted=int(tail>0),**stats)
    with patch.object(pp,'ROOT',src),patch.object(pp,'SRC',src):pose=pp.inspect(row)
    return row,pose,dict(arm='normal',site=site,**seam)

def episode(src,arm,site):
    require((arm,site) in SUITE,'unknown world')
    folder=src/arm/'normal'/site
    meta=dict(site=site,arm='normal')
    def jsonfile(n):return load(one(folder,n+'.json'))
    r=jsonfile('rounds');review=jsonfile('review');case=jsonfile('case')
    design=jsonfile('设计')
    table,horizon=provenance(folder,arm,site,design,r)
    closure,row=check_gate(folder,r,horizon,case)
    defer=bool(row and not row['dispatch'])
    layout=jsonfile('地图')[site]
    trace=one(folder,'trace.npz')
    require(sha(trace)==case['npz'] and sha(one(folder,'review.json'))==case['decision']
        and review['layout']==site==case['site'] and not any(review[k] for k in ('unqualified','issue','hit'))
        and r['counter']==case['ms'] and review['model']=='sr9' and r['fault']==review['fault']
        and r['reason']==review['reason']==case['end'],'meta')
    with np.load(trace) as z:
        p,cmd,req,v,mit,names,warm=[z[k] for k in ('plant','command','requested','observations','mit','axis','warm')]
    with np.load(one(folder,'hold.npz')) as z:
        active=(z['peak_xy'][160:]>.01)|(z['peak_spin'][160:]>.05)
    n=len(p)
    require(n==len(active) and warm.shape==(160,13) and p.shape==(n,45) and cmd.shape==req.shape==(n,3)
        and mit.shape==(n,16,6) and len(set(names))==16 and all(x.endswith('_foot_joint')==(j>=12) for j,x in enumerate(names))
        and all(np.isfinite(a).all() for a in (p,cmd,req,mit,warm)) and n*20==r['counter']
        and np.array_equal(v[:,0],np.arange(n)*20) and not req[v[:,17]==0].any()
        and not active[-5:].any() and not cmd[-5:].any() and not mit[-5:,12:,1].any(),'command or feedback')
    from .certify import controls
    controls(v,req,cmd)
    pictures=visits(folder,meta,review,r)
    if defer:
        b=ref.continuity(r['cut'],p,np.load(one(folder,'boundary.npz'))['records'])
        require(b==1 and r['counter']==r['cut'] and not r['window'] and r['release'] is None
             and closure['session']==r['session'] and review['events'][-1]['serial']==closure['serial']
             and len(pictures)==3 and not r['receipts'] and not r['shafts'],'continued despite refusal')
        move=home=None
    else:b,move,home=handoff(meta,folder,review,r,p,cmd,req,v,mit,active,False)
    jobs=graph(meta,review,r,home,pictures,p)
    complete=sum(x['complete'] for x in jobs)
    fault=zero=quiet=travel=None
    if r['fault']:
        fault=int(v[v[:,18]>0,0][0])
        zero,quiet,travel=revoked(fault,v,req,cmd,active,p)
        require(complete<2 and r['fault']==r['reason'],'incomplete')
    elif r['reason']=='action_timeout':
        fault=next(e['ms'] for e in review['events'] if e['status']=='REVIEW')
        i=fault//20
        require(complete<2 and not v[:,18].any() and not v[i:,17].any() and not req[i:].any(),'timeout')
        zero,quiet=finish(cmd[i:].any(axis=1)),finish(active[i:])
        travel=float(np.linalg.norm(p[i:,:2]-p[i-1,:2],axis=1).max()*1000)
    else:require(complete==2-int(defer) and not v[:,18].any() and r['reason']=='complete','no terminal state')
    n1=(r['cut'] or r['counter'])//20
    outcome=classify(complete,defer,r['reason'])
    other=PRIOR/'连续/normal'/site
    baseline=load(one(other,'rounds.json'))
    require(case['route_sha']==load(one(other,'case.json'))['route_sha'] and
        review['tasks']==load(one(other,'review.json'))['tasks'] and
        layout==load(one(other,'地图.json'))[site],'changed environment or route')
    parent=0;changed=0;reason=baseline['reason']
    with np.load(one(other,'trace.npz')) as old:
        require(np.array_equal(warm,old['warm']),'changed initial state')
        k=min(len(old['plant']),n)
        for key,z in [('plant',p),('command',cmd),('observations',v),('requested',req),('mit',mit)]:
            a=old[key]
            if arm=='legacy':
                require(k==n and np.array_equal(a[:n],z),'changed legacy '+key)
                parent=k
            if key=='requested':
                delta=np.flatnonzero((a[:k]!=z[:k]).any(axis=1))
                if len(delta):changed=int(delta[0])*20
    steps=[]
    for job in jobs:
        i=0 if job['job']==1 else n1
        j=job['end_ms']//20
        for x,name in enumerate(names):
            q=p[i:j,13+x];dq=p[i:j,29+x]
            steps.append(dict(**meta,job=job['job'],axis=name,samples=j-i,min_q=q.min(),max_q=q.max(),
                peak_speed=abs(dq).max(),end_speed=dq[-1],peak_target_speed=abs(mit[i:j,x,1]).max(),
                peak_target_position=abs(mit[i:j,x,0]).max(),peak_kp=mit[i:j,x,3].max(),peak_kd=mit[i:j,x,4].max()))
    result=dict(**meta,label=layout['label'],family=layout['family'],control=int(site in ('V701','V707','V719','V721')),
        mode=jobs[0]['mode'],next_mode=r['mode'] if home else None,complete=complete,first_ms=r['cut'],release_ms=r['release'],
        move_ms=move,end_ms=r['counter'],steps1=jobs[0]['acks'],steps2=jobs[1]['acks'] if home else 0,
        stations=sum(x['stations'] for x in jobs),captures=len(pictures),reason=r['reason'],fault_ms=fault,zero_ms=zero,
        quiet_ms=quiet,travel_mm=travel,metres=float(np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1).sum()),
        old_reason=reason,changed_ms=changed or None,boundary=b,prior_ticks=parent,ticks=n,axes=len(names),
        trace=case['npz'],route=case['route_sha'],source=str(trace.relative_to(folder.parent.parent)))
    from .queue import approved
    old,=[z for z in approved(PRIOR) if z['site']==site and z['arm']=='normal']
    result.update(outcome=outcome,dispatch=int(row['dispatch']) if row else None,horizon_ms=horizon,
       forecast_ms=row['forecast_ms'] if row else None,slack_ms=row['slack_ms'] if row else None,
       forecast_error_ms=r['counter']-row['forecast_ms'] if complete==2 else None,
       old_first_ms=baseline['cut'],old_end_ms=baseline['counter'],old_complete=int(old['complete']))
    print('telemetry',arm,site,outcome,complete,n,flush=True)
    optics,pose,seam=camera(src/arm,folder,site,table,review,design,trace,r,case,defer)
    require(seam['boundary_count']==b and optics['fault_ms']==(fault if r['reason']=='image_deadline' else None),'seam')
    groups=[[result],jobs,pictures,steps,[optics],[pose],[seam]]
    for rows in groups:
        for record in rows:record['arm']=arm
    print('pixels',arm,site,optics['pixels'],flush=True)
    return groups

def save_one(dest,arm,site):
    require((SRC/arm/'日志'/f'normal_{site}.log.rc').read_text().strip()=='0','simulation failed')
    groups=episode(SRC,arm,site)
    record=json.dumps(groups,ensure_ascii=False,allow_nan=False,default=lambda a:a.item())
    dest.mkdir(exist_ok=True)
    with (dest/(arm+'_'+site+'.json')).open('x') as f:f.write(record)
if __name__=='__main__':save_one(Path(sys.argv[1]),*sys.argv[2:])
