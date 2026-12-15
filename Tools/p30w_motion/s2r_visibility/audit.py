"""Independent scoring of truth, image delivery, graph receipts, policy and physics."""
import sys,math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
from . import receipts,rooms,scoring
from .receipts import require,read,sha,run
from s2r_recovery import validate as old
from s2r_mission.branch import csv_out
from s2r_async import assess,ground_score

def pixels(file,start,frames,arm):
    with np.load(file) as data:
        rgb=data['rgb'].astype('int16')
        ticks,cam,baseline,reported=data['clock'].T
    require(np.array_equal(ticks,np.repeat(start+np.arange(47)*100,2))
      and np.array_equal(cam,np.arange(94)%2) and rgb.shape==(94,54,96,3),'exposures')
    r,g,b=rgb.transpose(3,0,1,2)
    initial=np.where((r>=45).sum(axis=(1,2))<54*32,2,((r>165)&(g<94)&(b<94)).sum(axis=(1,2))>=9)
    shadow=((rgb.max(axis=-1)<45).sum(axis=1)>=44)
    covered=shadow[:,:12].all(axis=1)|shadow[:,-12:].all(axis=1)
    expected=np.where((initial==0)&covered&(arm=='mask'),2,initial)
    indices=(ticks+600)//100
    require(np.array_equal(baseline,initial) and np.array_equal(expected,reported) and
            np.array_equal(reported,frames[indices,cam+4]),'RGB')
    hit=np.flatnonzero((reported==2)&(baseline==0))
    i=int(indices[hit[0]]) if len(hit) else None
    return dict(edge_frames=len(hit),first_unknown_ns=int(frames[i,3]) if i is not None else None,
      first_unknown_stamp_ms=int(frames[i,1]) if i is not None else None)

def physical(s,c,z,body,log,ob,h,scan):
    t=log['start']
    k=t//20
    L=len(ob)
    ox,oy,a=log['origin']
    require(np.allclose(body[k,:2],[ox,oy],rtol=0,atol=1e-10),'origin')
    seq=np.arange(k,k+231)
    stamp=20*seq
    local=stamp-t-c['start']
    b=np.where(local<2540,(local-720)/1000,(3260-local)/1000)*c['side']
    present=(((local>=0)&(local<1440))|((local>=2540)&(local<3980)))&c['target']
    x=ox+c['distance']*math.cos(a)-b*math.sin(a)
    y=oy+c['distance']*math.sin(a)+b*math.cos(a)
    dx=x-body[seq,0];dy=y-body[seq,1];yaw=ground_score.yaw(body[seq])
    fw=np.round(dx*np.cos(yaw)+dy*np.sin(yaw),2)
    lat=np.round(dy*np.cos(yaw)-dx*np.sin(yaw),2)
    zone=present&(fw>=-.40)&(fw<=1.90)&(np.abs(lat)<=.84)
    require(np.all(scan[seq[zone],2]==0),'unobserved raw zone')
    first=seq[np.argmax(zone)] if c['target'] else k+c['start']//20
    require((not c['target'] or (zone.any() and any(zone&(local>=2540)))) and
            first*20==t+c['start'],'unexpected zone start')
    clear=min((rooms.gen.clearance(s,(u,v)) for u,v in zip(x[present],y[present])),default=None)
    overlap=int(ob[seq[zone],17].sum())
    block=np.flatnonzero(ob[k:,7])
    i=k+int(block[0]) if len(block) else None
    require(not c['target'] or i is not None,'missed detection')
    j=log['restarts'][0][1]//20 if log['restarts'] else L
    require(not c['target'] or j>seq[zone][-1],'premature release')
    cmd=z['command'];req=z['requested']
    yy=h['peak_xy'][160:];ww=h['peak_spin'][160:]
    zero=stopped=None
    if i is not None:
        require(not req[i:j].any() and not ob[i:j,17].any(),'veto')
        zeros=np.flatnonzero(~cmd[i:j].any(axis=1))
        zero=i+int(zeros[0]) if len(zeros) else None
        stopped=scoring.stable_index(yy,ww,i,j)
    def d(v):
        return None if v is None else int(20*(v-first))
    n=min(k+501,L)
    measured=[dict(t=20*l,t_rel=20*(l-first),occupied=int(l<=seq[-1] and zone[l-k]),
       observed=int(scan[l,5]),frame=int(ob[l,15]),block=int(ob[l,11]),permit=int(ob[l,17]),
       requested=float(np.linalg.norm(req[l])),command=float(np.linalg.norm(cmd[l])),
       speed=float(np.linalg.norm(body[l,7:9])),mm=float(1000*np.linalg.norm(body[l,:2]-body[first,:2]))) for l in range(k,n)]
    data=dict(start_ms=t,entry_ms=20*first if c['target'] else None,deny_ms=20*i if i is not None else None,
       delay_ms=d(i) if c['target'] else None,zero_ms=d(zero) if c['target'] else None,
       stable_ms=d(stopped) if c['target'] else None,overlap_ms=20*overlap,
       peak_mm=float(1000*np.max(np.linalg.norm(body[first:j+1,:2]-body[first,:2],axis=1))) if c['target'] else None,
       fixed_mm=float(1000*np.max(np.linalg.norm(body[first:first+101,:2]-body[first,:2],axis=1))) if c['target'] else None,
       center_m=float(np.hypot(dx[present],dy[present]).min()) if c['target'] else None,
       traversable_m=clear,restarts=len(log['restarts']),stopped=int(stopped is not None),
       empty_stop=int(not c['target'] and i is not None),resume_ms=20*j if j<L else None)
    return data,measured

def audit(arg):
    root,plan,model,site,arm=arg
    folder=root/arm/'alert'
    key=dict(site=site,arm=arm)
    c=plan['scenario'][site];spec=plan['maps'][site]
    record=receipts.receipt(root,site,arm)
    require(record==read(folder/(site+'-receipt.json')),'receipt')
    item=read(folder/(site+'.json'))
    task=item['item'];rec=task['item']
    sub=folder/'sync100/late'
    require(rec==read(sub/f'{site}_sr9_normal.json') and task['policy_log']==sha(folder/(site+'.npz')),'policy')
    f=sub/'45/normal'/rec['entry']['row']['folder']
    r=read(f/'result.json');p=f/r['name'];log=read(p/'review.json')
    require(r['map_sha']==spec['hash'] and r['mode']==item['rig']['provider'] and r['surface']=='DW' and
            r['profile']=='goal' and r['model']=='sr9' and r['attempts']==(['OK'] if r['mode']=='gpt' else ['TIMEOUT','OK']),'identity')
    require([list(x) for x in run.sim.route.sim.gc.plan(spec)[1]]==log['tasks'],'plan')
    for name,k in [(p/'trace.npz','npz'),(p/'review.json','decision'),(f/'async.npz','additional'),
                   (f/'ranges.npz','ranges'),(f/'hold.npz','proof_sha'),(f/'panel.jsonl','panel')]:
        require(sha(name)==r[k],'hash '+k)
    with np.load(f/'ranges.npz') as z:raw=z['samples']
    require(old.range_check(raw),'queue')
    recent=raw[6:]
    with np.load(p/'trace.npz') as z,np.load(f/'hold.npz') as h,np.load(folder/(site+'.npz')) as w:
        with patch.dict(assess.PROFILES,goal=tuple(plan['settings'])):
            ob=assess.decisions(z,f,'goal',run.sim.CAM,'normal')
        body=np.vstack([z['warm'][-1],z['plant'][:,:13]])
        n=len(ob)
        require(np.isfinite(z['plant']).all() and z['plant'].shape==(n,45) and
            np.isfinite(z['torques']).all() and not log['issue'] and not log['hit'] and not log['unqualified'],'plant')
        require(np.array_equal(ob[:,10],recent[:-1,5]) and (ob[:,17]<=recent[:-1,5]).all() and r['ms']==20*n,'delay')
        frames=old.video(f,z,item,ob)
        seen=pixels(folder/(site+'-rgb.npz'),log['start'],frames,arm)
        log['initial_xy']=spec['start']
        with patch.object(old.ts.c,'Terminal',old.ts.gate.factory(plan['model']['margin'])):
            old.ts.policy.replay(ob,z['requested'],log,w['log'],w['choices'],model)
        checks,resets,photos=old.tickets(spec,log,z,body,r,p,ob,recent,h)
        for onset,t,since in log['restarts']:
            require(2000<=t-since and t-onset<8000 and not ob[onset//20:t//20,17].any()
                and (ob[t//20-100:t//20,8]==since).all(),'clearance')
        act,events=physical(spec,c,z,body,log,ob,h,recent)
        stable=bool((h['peak_xy'][-25:]<=.01).all() and (h['peak_spin'][-25:]<=.05).all())
        signed=sum(v['signed'] for v in photos)
        complete=(log['reason']=='complete' and r['outcome']=='COMPLETED' and stable and all(resets)
            and all(k['strict'] for k in checks) and len(checks)==len(log['tasks']) and signed==3)
        row=dict(**key,kind=c['kind'],provider=r['mode'],target=int(c['target']),**seen,**act,
            stable_end=int(stable),reason=log['reason'],rejected=len(log['replies'])-len(checks),signed=signed,
            tasks=len(log['tasks']),steps=len(checks),strict=int(complete),
            clean=int(complete and act['overlap_ms']==0 and not act['empty_stop'] and
                       (not c['target'] or act['stopped'] and act['restarts']==1)),
            end_ms=n*20,home_mm=1000*float(np.linalg.norm(body[-1,:2]-spec['start'])),
            trace=r['npz'],source=str((p/'trace.npz').relative_to(root)))
        return [row],*[[dict(**key,**r) for r in entries] for entries in (checks,photos,events)]

def compare(root,old,new):
    require(old['site']==new['site'] and old['arm']=='base' and new['arm']=='mask' and
            old['start_ms']==new['start_ms'] and old['kind']==new['kind'],'pairs')
    ns=new['first_unknown_ns']
    with np.load(root/old['source']) as a,np.load(root/new['source']) as b:
        t=(ns+19999999)//20000000 if ns else min(len(a['plant']),len(b['plant']))
        require(np.array_equal(a['warm'],b['warm']) and all(np.array_equal(a[k][:t],b[k][:t])
            for k in ('plant','command','requested','mit','observations','torques')),'early change')
        if ns is None:require(new['trace']==old['trace'],'unjustified change')
        elif new['deny_ms'] is not None:require(new['deny_ms']>=ns/1e6,'future image')
    return dict(site=old['site'],kind=old['kind'],identical=int(old['trace']==new['trace']),shared_ms=20*t,
       before=old['strict'],after=new['strict'],before_clean=old['clean'],after_clean=new['clean'],
       prior_overlap_ms=old['overlap_ms'],new_overlap_ms=new['overlap_ms'],before_mm=old['fixed_mm'],
       after_mm=new['fixed_mm'],duration_change_ms=new['end_ms']-old['end_ms'])

def run_all(src,root,out,workers):
    plan,model=receipts.frozen(src,root)
    items=read(root/'回执.json')
    require([receipts.receipt(root,s,v) for s,v in plan['jobs']]==items,'inventory')
    with ProcessPoolExecutor(workers) as pool:
        blocks=list(pool.map(audit,[(root,plan,model,*j) for j in plan['jobs']]))
    out.mkdir()
    for name,group in zip(('任务','回执','点检','过程'),zip(*blocks),strict=True):
        rows=[r for part in group for r in part]
        print(name,len(rows))
        if name=='任务':
            csv_out(out/'逐图.csv',[compare(root,a,b) for a,b in zip(rows[::2],rows[1::2],strict=True)])
            for arm in run.MODES:
                sub=[r for r in rows if r['arm']==arm]
                print(arm,'strict',sum(x['strict'] for x in sub),'clean',sum(x['clean'] for x in sub),
                      [(x['site'],x['reason']) for x in sub if not x['strict']])
        csv_out(out/(name+'.csv'),rows)

if __name__=='__main__':run_all(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
