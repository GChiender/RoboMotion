"""Independent output checks and paired location of the first physical change."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
from s2r_margin import verify
from s2r_frontier.transfer_score import angles,policy,c,gate
from s2r_mission.branch import read,require,m,csv_out
from . import batch,forecast,after,drift_score

def prefix(a,z):
    require(np.array_equal(a['warm'],z['warm']),'different startup')
    n=min(len(a['requested']),len(z['requested']))
    req=np.flatnonzero((a['requested'][:n]!=z['requested'][:n]).any(1))
    tq=np.flatnonzero((a['mit'][:n]!=z['mit'][:n]).any((1,2)))
    k=min(int(req[0]) if len(req) else n,int(tq[0]) if len(tq) else n)
    kind='none' if k==n else 'predict' if len(req) and req[0]==k else 'hold'
    for key in ['plant','mit','torques','observations','requested','command']:
        end=k+int(k<n and (key=='observations' or (kind=='hold' and key in ('requested','command'))))
        require(np.array_equal(a[key][:end],z[key][:end]),'prefix '+key)
    if kind=='none':require(len(a['requested'])==len(z['requested']),'length')
    if kind=='hold':
        change=z['mit'][k]-a['mit'][k]
        require(not change[:12].any() and not change[-4:,[0,1,3,4,5]].any() and
            abs(z['command'][k]).max()<=1.e-10,'scope')
    if kind=='predict':
        change=z['requested'][k]-a['requested'][k]
        require(not change[:2].any() and abs(change[2])<=.14000001 and z['observations'][k,17],'scope')
    return k,kind

def independent(state,pred_model):
    signs=np.array([1,-1,-1,-1,-1,-1,-1,1,-1,1])
    inside=any(np.logical_and(x>=pred_model['low'],x<=pred_model['high']).all() for x in [state,state*signs])
    x=(state-pred_model['center'])/pred_model['spread']
    poly=np.array([1,*x,*[u*v for j,u in enumerate(x) for v in x[j:]]])
    return inside,poly@pred_model['weights']

def replay(f,action_path,maps,site,old,margin,new,use):
    timeline=m.load(f.with_name('review.json'))
    timeline['initial_xy']=maps[site]['start']
    factory=forecast.factory(new) if use else gate.Screen
    with np.load(f) as z,np.load(action_path) as a,patch.object(c,'Terminal',lambda model:factory(model,margin)):
        ob=z['observations'];req=z['requested'];cmd=z['command']
        choices,changed=policy.replay(ob,req,timeline,a['log'],a['choices'],old)
        require(np.array_equal(ob[:,0],20*np.arange(len(ob))) and not req[ob[:,17]==0].any(),'permission')
        require(np.isfinite(z['mit']).all() and z['mit'].shape==(len(ob),16,6),'motors')
        require(np.max(abs(np.diff(cmd,axis=0)),axis=0)[2]<=.04000001,'yaw ramp')
    decisions=[]
    for v in choices:
        k,eligible,action=map(int,v[:3])
        state=np.asarray(v[3:13]);gains=v[13:18]
        a=int(np.argmax(gains))
        screened=a if eligible and gains[a]-gains[0]>.75+margin else 0
        ok,p=independent(state,new)
        expected=screened
        if use and not expected and ok and abs(p[0])>=3:
            order=[i for i,x in enumerate(c.ACTIONS) if x*p[0]>0]
            candidate=min(order,key=lambda i:p[i]**2)
            if p[0]**2-p[candidate]**2>.75:expected=candidate
        require(action==expected,'action reconstruction')
        decisions.append(dict(tick=k,step=int(ob[k,1]),gain=gains[a],old=screened,action=action,inside=int(ok),
                              forecast_deg=p[0],selected_deg=p[action],changed=int(action!=screened)))
    return decisions,ob,req,cmd

def controls(mode,vel,ob,xy,h):
    if mode=='pulse':
        from . import pulse
        return pulse.reconstruct(vel,ob,xy,h)
    if mode=='hold':return drift_score.reconstruct(vel,ob,xy,h,*after.PARAMS)
    return drift_score.common('common',vel,delay(ob),xy,h)
def delay(ob):
    out=ob.copy()
    out[:,2:4]=ob[np.maximum(0,np.arange(len(ob))-5),2:4]
    return out

def verify_one(o,maps,model,new,meta,root,s,d,variant,proof=None):
    rec=m.load(root/'sync100/late'/f'{s}_{d}_normal.json')
    strokes=root/(s+'.npz')
    if proof is not None:
        require(proof['item']==rec and proof['policy_log']==m.sha(strokes),'physical record')
    def check(mode,v,z,xy,h):return controls(variant,v,z,xy,h)
    with patch.object(verify,'target',check):
        row,steps,resets,photos,holds=verify.verify((o,root,'sync100',maps,meta['noise'],rec))
    require(not row['invalid_steps'] and not row['invalid_restarts'] and not row['over_steps'],'receipts')
    require(row['steps']==len(steps) and row['signed']==sum(int(x['signed']) for x in photos),'count')
    require(not row['strict'] or row['steps']==row['tasks'] and row['signed']==3 and row['stable'],'incomplete')
    f=root/row['path']
    choices,ob,req,cmd=replay(f,strokes,maps,s,model,meta['margin'],new,variant=='predict')
    require(row['end_ms']==20*len(ob),'length')
    with np.load(f.parent.parent/'monitor.npz') as a,np.load(f.parent.parent/'hold.npz') as b,np.load(f) as z:
        cap=a['anchors'][80:,1].astype(bool);clock=b['clock'][160:];wheel=z['mit'][:,-4:,2]
        stopped=(abs(cmd).max(1)<=1.e-10)
        k=np.arange(len(cmd))
        limit=stopped&(abs(clock[:,1:5]).max(1)>=12.49)
        require(np.array_equal(cap,np.maximum.accumulate(np.where(limit,k,-1))>
             np.maximum.accumulate(np.where(~stopped,k,-1))),'clipping')
    review=row['review_ms']
    residual=None;remaining=None
    if review is not None:
        i=int(review)//20
        rem=abs(cmd[i:])
        require(len(rem) and not req[i:].any() and not ob[i:,17].any() and not rem[-1].any() and
                (np.diff(rem,axis=0)<=1.e-12).all(),'veto')
        residual=int((rem.max(1)>1.e-10).sum())*20
        remaining=int((abs(wheel[i:]).max(1)>1e-10).sum())
    arr=angles(f.parent)
    row.update(checks=len(arr),min_deg=min((a[1] for a in arr),default=None),min_mm=min((a[2] for a in arr),default=None),
            residual_ms=residual,after_veto_ticks=remaining,approach_changes=sum(r['changed'] for r in choices),
            diff_ticks=int((np.ptp(wheel,axis=1)>1.e-10).sum()),ticks=len(cmd))
    checks=[dict(sample=k,ms=t,step=int(ob[min(t//20,len(ob)-1),1]),spare_deg=g,spare_mm=y,yaw_deg=physical)
            for k,(t,g,y,physical) in enumerate(arr)]
    return f,row,steps,photos,choices,checks

def key_metrics(row):
    cols='strict reason steps tasks signed end_ms checks min_deg min_mm peak_deg_raw peak_mm_raw peak_nm active residual_ms after_veto_ticks approach_changes diff_ticks home_mm clearance_m ticks trace'
    return {k:row[k] for k in cols.split()}

def score(job):
    o,dest,maps,model,new,meta,r,case,variant=job
    s,d=r['site'],r['model']
    run=case['execute']
    root=dest/batch.channel(d) if run else r['root']
    proof=m.load(root/(s+'.json')) if run else None
    f,row,steps,photos,decisions,arr=verify_one(o,maps,model,new,meta,root,s,d,variant,proof)
    b=r['record'];base=r['trace']
    require(m.sha(base)==b['trace']==case['trace'],'reference trace')
    with np.load(base) as a,np.load(f) as z:k,kind=prefix(a,z)
    require(kind==('none' if not run else 'hold' if variant=='pulse' else variant) and (not run or k==case['first']),'first difference '+str((s,d,k,kind,case)))
    if not run:require(f==base and row['trace']==b['trace'] and int(b['strict'])==row['strict'],'unexplained reuse')
    rid=dict(variant=variant,site=s,model=d)
    summary=dict(**rid,run=run,old=int(b['strict']),reference=b['trace'],old_steps=int(b['steps']),
        old_signed=int(b['signed']),shared_ticks=k,change=kind,source=str(f.relative_to(dest if run else o)),**key_metrics(row))
    return [summary], [{**rid,**x} for x in decisions],[{**rid,**x} for x in arr],[{**rid,**x} for x in steps],[{**rid,**x} for x in photos]

def summarize(rows):
    for which,model in (('P','sr9'),('F','sr9'),('F','fit1')):
        p=[r for r in rows if r['site'][0]==which and r['model']==model]
        print(which,model,len(p),{k:sum(r[k] for r in p) for k in ['old','strict','run','steps','tasks','signed','ticks']},
            'lost',[r['site'] for r in p if r['old'] and not r['strict']],'failed',[r['site'] for r in p if not r['strict']])

def run(o,train,dest,out,n):
    spec=m.load(dest/'冻结.json')
    name=spec['variant']
    if name=='pulse':
        from . import pulse
        with pulse.options():maps,old,new,plan=batch.config(o,train,name)
    else:maps,old,new,plan=batch.config(o,train,name)
    require(plan==spec,'freeze')
    rows=batch.base(o);meta=plan['meta']
    for d in ('sr9','fit1'):
        require(m.load(dest/batch.channel(d)/'sync100/late/45/normal/normal/bounded/地图.json')==maps,'geometry')
    complete=[m.load(dest/batch.channel(c['model'])/(c['site']+'.json')) for c in plan['cases'] if c['execute']]
    require(complete==m.load(dest/'完成.json'),'missing run')
    with ProcessPoolExecutor(n) as pool:
        values=list(pool.map(score,[(o,dest,maps,old,new,meta,rows[c['site'],c['model']],c,name) for c in plan['cases']]))
    out.mkdir()
    for i,f in enumerate(('任务','选择','到位','回执','取证')):
        entries=[r for group in values for r in group[i]]
        csv_out(out/(f+'.csv'),entries)
        if not i:summarize(entries)
if __name__=='__main__':run(*map(Path,sys.argv[1:5]),int(sys.argv[5]))
