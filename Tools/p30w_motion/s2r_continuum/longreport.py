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
from .runclock_batch import write,drive
from .runclock_external import FIELDS
from .runclock_audit import first_expiry
from .runclock_owner import ownership

def load(path):return json.loads(path.read_text())

from .runclock_report import axis_stop
from .longqueue import SITES,check_state,verify_site as audit
from .endurance import parse

def envelope(p,site,epoch):
    with np.load(next(p.rglob('trace.npz'))) as z:
        u,v,axis=z['plant'],z['mit'],z['axis']
    require(u.shape[0]==v.shape[0] and len(axis)==16 and np.isfinite(u).all() and np.isfinite(v).all(),'telemetry')
    for n,label in enumerate(axis):
        yield dict(site=site,axis=label,epoch_ms=epoch,ticks=len(u),min_q=u[:,13+n].min(),max_q=u[:,13+n].max(),
            peak_speed=np.abs(u[:,29+n]).max(),last_speed=u[-1,29+n],peak_target_speed=np.abs(v[:,n,1]).max(),
            last_target_speed=v[-1,n,1],peak_body_wz=np.abs(u[:,12]).max())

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
        r,c,v=audit(p,s,cut,src)
        before=load(p/'result.json')
        require(before==dict(row=r,cross=c,stations=v,cut_ms=cut),'receipt differs')
        epoch=0 if cut is None else cut+WARM_MS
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
    require(check_state(state,scored) and state['events']==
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
        terminal_site=last['site'],fault_ms=last['absolute_fault_ms'],since_dispatch_ms=None if last['absolute_fault_ms'] is None else last['absolute_fault_ms']-last['dispatch_ms'],
        local_ms=last['fault_ms'],zero_ms=last['zero_ms'],quiet_ms=last['quiet_ms'],travel_mm=last['travel_mm'],yaw_deg=last['yaw_deg'],
        quarantined=counts['','quarantined'],prior_pending=counts['V702','pending'],warm=counts['V703','warm'],
        pairs=len(table),axes_rows=len(arms),state=state['state'],device=False,simulation=True,authorized=False,end_ms=last['absolute_end_ms'],**(measure or {}))
    out.mkdir()
    save(out/'全轴.csv',[v for row in scored for v in envelope(root/row['site'],row['site'],row['epoch_ms'])])
    for name,rows in [('轨迹',scored),('到站',station),('横穿',cross),('排队时钟',times),('撤销',xy),('逐轴',arms),
                      ('派发',[dict(step=x['step'],site=x['site'],action=x['action'],terminal=x.get('terminal'),
                            fault_ms=x.get('fault_ms'),approved=x.get('approved')) for x in state['events']])]:
        if rows:save(out/(name+'.csv'),rows)
    write(out/'summary.json',result)
    print(result,flush=True)
    return result

if __name__=='__main__':replay(*map(Path,sys.argv[1:]))
