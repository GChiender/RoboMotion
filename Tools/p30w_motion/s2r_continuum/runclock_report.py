"""Independent route/clock/serial and actuator readback. No device or network layer."""
import sys,json,tempfile,csv
from pathlib import Path
from collections import Counter
import numpy as np
from s2r_headstart import grade
from s2r_headstart.source import save
from s2r_unified.dispatch import receipt
from s2r_interleave.planner import candidates
from .runclock import MS,STEP,WARM_MS
from .runclock_scene import require,sha,ROOT,TAG
from .runclock_batch import SITES,write,drive
from .runclock_external import parse,FIELDS
from .runclock_audit import audit,first_expiry
from .runclock_owner import ownership

def load(path):return json.loads(path.read_text())

def axis_stop(folder,r,epoch):
    """Log which state is sampled before and after each command. No delay fit from adjacent samples."""
    with np.load(next(folder.rglob('trace.npz'))) as z:
        obs,cmd,req,plant,axis,mit=(z[k] for k in ('observations','command','requested','plant','axis','mit'))
    with np.load(next(folder.rglob('hold.npz'))) as z:
        xy=z['peak_xy'][160:]
        rot=z['peak_spin'][160:]
    active=(xy>.01)|(rot>.05)
    n=len(obs)
    require(n==len(active)==len(mit) and not active[-5:].any(),'did not stop')
    require(len(axis)==len(set(axis))==16 and all(x.endswith('_foot_joint')==(i>=12)
             for i,x in enumerate(axis)),'axis map')
    if r['complete']:
        require(not cmd[-5:].any() and not req[-5:].any() and not mit[-5:,12:,1].any(),'bad switchover')
        return [],[],None
    fault=r['fault_ms'];i=fault//20
    require(0<i<n and not req[i:].any() and not obs[i:,17].any() and obs[i:,18].all(),'unrevoked')
    events=[];axes=[]
    first=plant[i-1,:2]
    dist=np.linalg.norm(plant[i:,:2]-first,axis=1)*1000
    require(abs(dist.max()-r['travel_mm'])<1e-10,'travel')
    def finish(mask):
        times=np.flatnonzero(mask)
        return (int(times[-1])+1)*20 if len(times) else 0
    require(finish(active[i:])==r['quiet_ms'] and finish(cmd[i:].any(axis=1))==r['zero_ms'],'stop mismatch')
    for j in range(max(0,i-5),n):
        stamp=epoch+j*20
        events.append(dict(site=r['site'],absolute_ms=stamp,local_ms=j*20,delta_ms=(j-i)*20,
                    serial=int(obs[j,15]),age_ms=obs[j,16],enabled=int(obs[j,17]),fault=int(obs[j,18]),
                    req_vx=req[j,0],req_vy=req[j,1],req_yaw=req[j,2],vx=cmd[j,0],vy=cmd[j,1],wz=cmd[j,2],
                    max_xy=xy[j],max_yaw=rot[j],active=int(active[j]),end_ms=stamp+20,
                    travel_mm=float(np.linalg.norm(plant[j,:2]-first)*1000)))
        for k,label in enumerate(axis):
            q,dq,ff,kp,kd,limit=mit[j,k]
            axes.append(dict(site=r['site'],axis=label,absolute_ms=stamp,delta_ms=(j-i)*20,kind='leg' if k<12 else 'wheel',
                   target_q=q,target_dq=dq,ff=ff,kp=kp,kd=kd,limit=limit,
                   before_q=plant[j-1,13+k],before_dq=plant[j-1,29+k],
                   after_ms=stamp+20,after_q=plant[j,13+k],after_dq=plant[j,29+k]))
    return events,axes,dict(age_at_fault_ms=obs[i,16],moving=int(active[i-1]),stop_observation_ms=(n-i)*20,
                              wheel_zero_ms=finish(mit[i:,12:,1].any(axis=1)))

def replay(root,out):
    verify=load(root/'receipt.json')
    src=root/'clock.csv' if (root/'clock.csv').is_file() else None
    require(verify['source_sha256']==(sha(src) if src else None) and not verify['device'] and verify['simulation']
        and not verify['authorized'] and not verify['transit'] and not verify['hardware'] and
        verify['model_calls']=='scripted' and verify['coordinator']=='LangGraph','metadata')
    table=parse(src)
    expected=first_expiry(table)
    allowed={s for s,*_ in candidates()}
    orders=dict.fromkeys(SITES,'continuous')
    scored=[];station=[];xy=[];arms=[];cross=[];measure=None
    cut=None
    def review(s):
        nonlocal cut,measure
        p=root/s
        if cut is None and not src:r,c,v=grade.score((p,'ahead',s,TAG))
        else:r,c,v=audit(p,s,cut,src)
        before=load(p/'result.json')
        require(before==dict(row=r,cross=c,stations=v,cut_ms=cut),'receipt differs')
        epoch=0 if cut is None else cut+WARM_MS
        if not src and cut is None:
            base=next(x for x in grade.rows(grade.HERE/'评估ahead/执行.csv') if x['site']==s)
            require(base['trace']==r['trace'],'first site drift')
        stop,controls,envelope=axis_stop(p,r,epoch)
        if stop:
            measure=envelope
            xy.extend(stop);arms.extend(controls)
        if c:cross.append(c)
        station.extend(v)
        absolute=epoch+r['fault_ms'] if r['fault_ms'] is not None else None
        if r['reason']=='image_deadline':require(absolute==expected,'absolute expiry')
        row=dict(site=s,dispatch_ms=cut or 0,epoch_ms=epoch,absolute_fault_ms=absolute,absolute_end_ms=epoch+r['end_ms'])
        for name in ('mode','trace','complete','qualified','reason','pairs','delivered','pending','visits','fault_ms','end_ms',
                     'zero_ms','quiet_ms','travel_mm','yaw_deg','home_mm','home_deg','cross_covered','revoked','axes','checked'):
            row[name]=r[name]
        scored.append(row)
        cut=epoch+r['end_ms']
        return dict(receipt(s,TAG,r,v,allowed),timing='continuous',pending_capture=r['pending_capture'],
                within_slots=[x['station'] for x in v if x['within']],photos=[x['photo'] for x in v],
                return_mm=r['home_mm'],return_deg=r['home_deg'],absolute_end_ms=cut)
    # Raising inside the graph becomes REVIEW, so also verify errors explicitly.
    state=drive(orders,review)
    require(not state.get('error') and state['state']=='REVIEW' and state['events']==
        [json.loads(r) for r in (root/'events.jsonl').read_text().splitlines()] and
        verify['planned']==list(SITES) and all(verify[k]==v for k,v in state.items()) and
        all(not (root/k).exists() for k in state['pending']),'graph evidence: '+str(state.get('error')))
    a=scored[0]
    times=[]
    counts=Counter()
    for row in table:
        seq,f,r,q,end,err=row
        tick=(end+STEP-1)//STEP*20
        if len(scored)==2:
            other=scored[1]
            owner,phase=ownership(row,a['end_ms']*MS,(other['epoch_ms']-20)*MS)
            if r>other['absolute_end_ms']*MS:owner,phase='','unused'
        else:
            owner,phase=('','unused') if r>a['end_ms']*MS else ownership(row,a['end_ms']*MS,0)
        counts[(owner,phase)]+=1
        times.append(dict(**dict(zip(FIELDS,row)),tick_ms=tick,owner=owner,phase=phase,
                          after_fault=int(tick>expected)))
    require(a['pairs']==counts['V702','active']+counts['V702','pending'] and a['pending']==counts['V702','pending'],'first exposure')
    if len(scored)==2:
        require(scored[1]['pairs']==counts['V703','active'],'next exposure')
        with np.load(root/'V703/warm.npz') as z:
            require(len(z['capture'])==counts['V703','warm'],'init exposure')
    last=scored[-1]
    result=dict(maps=len(scored),confirmed=sum(x['visits'] for x in scored),pending=state['pending'],unfinished=state['unfinished'],
        first_expiry_ms=expected,final_commit_ms=times[-1]['tick_ms'],reason=last['reason'],source=verify['source_sha256'],
        terminal_site=last['site'],fault_ms=last['absolute_fault_ms'],since_dispatch_ms=last['absolute_fault_ms']-last['dispatch_ms'],
        local_ms=last['fault_ms'],zero_ms=last['zero_ms'],quiet_ms=last['quiet_ms'],travel_mm=last['travel_mm'],yaw_deg=last['yaw_deg'],
        quarantined=counts['','quarantined'],prior_pending=counts['V702','pending'],warm=counts['V703','warm'],
        pairs=len(table),axes_rows=len(arms),state=state['state'],device=False,simulation=True,authorized=False,**measure)
    out.mkdir()
    for name,rows in [('轨迹',scored),('到站',station),('横穿',cross),('排队时钟',times),('撤销',xy),('逐轴',arms),
                      ('派发',[dict(step=x['step'],site=x['site'],action=x['action'],terminal=x.get('terminal'),
                            fault_ms=x.get('fault_ms'),approved=x.get('approved')) for x in state['events']])]:
        if rows:save(out/(name+'.csv'),rows)
    write(out/'summary.json',result)
    print(result,flush=True)
    return result

if __name__=='__main__':
    root=Path(sys.argv[1])
    if len(sys.argv)>2:replay(root,Path(sys.argv[2]))
    else:
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'check'
            replay(root,p)
            for f in p.iterdir():require(sha(f)==sha(ROOT/'正式'/f.name),'replay '+f.name)
        print('MATCH dual-clock queue, orders, odometry, MIT, stillness and all 16 axes')
