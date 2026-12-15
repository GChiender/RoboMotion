"""Offline-only SR9 clock audit. MIT and feedback are observations, never states of the driver."""
import csv
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from s2r import yaw
from s2r_contact import policy_clock,policy_closed
from s2r_cycle.reclock import PHASE
from s2r_jointloop import phase
from s2r_passage.ground_raw import (source,baseline,labels,NAMES,TASK,D,BASE,
                                    PINS,FILES,sha,require)
from s2r_passage.ground_math import span,rotation,cause
from s2r_passage.ground_sim import record
from s2r_traction.steer import before
from .clock_math import MS,prefix,jumps,sample,switches,parity,track

HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_sweep/clock'
EXT=dict(zip([*FILES,'D1','D2'],[
    'd6f7adf5cafbd0088fb49b6bc2151f2402a83d741d37f29f10504e03046bfff6',
    '642200862c2fd8f4b47120d10c7fa21a8811b4772d406946890b9062e38c9438',
    'bd372dec1f35e9ac3337f5f07afb1b3c4be6f9ae34cc0270525f7268b92cac17',
    'c08bc2a608866f13697b0ae5c5c0919f4001ed8406726561f348668c02687843',
    '1e154ee777b64bfc8760892e8d80476557b5b8feb522e5ec1cd8de6b0b3e2cce',
    'a467a18147d212d0d1b8d07c259ddf32ce392bfa6a574e2972952eff64224c81']))
STEP=10*MS
LAG=1450


def table(out,name,rows):
    with (out/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def locate(key,raw,z,grid):
    """Verify original clocks, then extract all complete 5↔3 mode changes in the log."""
    a,b=grid[0],grid[-1]
    t=raw['raw_target_send_ns']
    x=raw['raw_target']
    u=raw['cmd_t']
    cmd=raw['cmd']
    p,n,mad=prefix(t,x,a)
    delta=p-PHASE
    coarse=before(t,x,a)
    require(coarse==round(delta/500000)*500000,'historical phase')
    offsets={'legacy':0,'coarse':coarse,'past':delta,'past_next':delta+STEP}
    info=dict(series=key,anchor_ns=a,n=n,phase_ms=p/MS,spread_mad_us=mad/1000,
              coarse_ms=coarse/MS,shift_ms=delta/MS)
    for length in (2000,1000):
        even,odd=parity(t,x,a,p,length)
        info['even_'+str(length)]=even
        info['odd_'+str(length)]=odd
    require(max(even,odd)>=40 and min(even,odd)==0,'ambiguous 20 ms parity')
    info['locked']='past_next' if odd else 'past'
    for name,stream,limit,margin in [('se2',u,100,3020),('mit',t,4,2000),
                                     ('imu',raw['raw_imu_send_ns'],10,0),
                                     ('joint',raw['send_ns'],4,0)]:
        ids=span(stream,a-margin*MS,b+20*MS,limit*MS)
        info[name+'_count']=len(ids)
        info[name+'_max_ms']=np.diff(stream[ids]).max()/MS
        if name=='mit':
            info['mit_sequence_jumps']=jumps(x[ids])
            require(info['mit_sequence_jumps']==0,'discontinuous MIT')
    left,right=u.searchsorted([a,b])
    msg=u[left:right]
    v=cmd[left:right]
    require(not np.any(v[:,:2]) and not np.any(v[0]) and not np.any(v[-1]),'SE2 range')
    edges=msg[1:][np.diff(v[:,2]!=0)].reshape(-1,2)
    np.testing.assert_array_equal(edges,z['edges'])
    require(a==edges[0,0]-200*MS and PHASE==1500000,'historical grid')
    np.testing.assert_array_equal(z['tick_ns'],a+PHASE+STEP*np.arange(len(z['tick_ns'])))
    i,j=t.searchsorted([a,b])
    indices=np.column_stack(switches(x[i:j]))+i
    names=labels(raw,key)
    np.testing.assert_array_equal(t[indices[:,1]],list(names.values()))
    changed=t[i+1:j][np.any(np.diff(x[i:j,:,:6],axis=0)!=0,axis=(1,2))]
    residual=np.abs((changed-a-p+STEP//2)%STEP-STEP//2)
    info.update(changes=len(changed),phase_p95_us=np.percentile(residual,95)/1000,
                phase_max_us=np.max(residual)/1000)
    events=[]
    for event,pair,ix in zip(names,edges,indices,strict=True):
        for tag,s,k in zip(('start','stop'),pair,ix,strict=True):
            h=u.searchsorted(s)
            require(s<t[k]<s+400*MS and t[k]-t[k-1]<=4*MS,'no local pair')
            events.append(dict(series=key,event=event,edge=tag,se2_ns=s,previous_se2_ns=u[h-1],
                yaw_before=cmd[h-1,2],yaw_after=cmd[h,2],mit_previous_ns=t[k-1],mit_ns=t[k],
                real_ms=(t[k]-s)/MS,mit_interval_ms=(t[k]-t[k-1])/MS))
    return info,offsets,events


def clocks(raw,grid,delta,guard,tracking=False):
    """Only input timing changes. Ruckig sees the entire 300-tick warmup of past samples."""
    t=raw['cmd_t']
    ticks=grid[0]+delta+PHASE+STEP*np.arange(-300,2*len(grid))
    if tracking:
        active=ticks>=grid[0]+STEP
        ticks[active]=track(raw['raw_target_send_ns'],grid[0],ticks[active])
    idx=sample(t,ticks,guard)
    requests=raw['cmd'][idx]
    shaped=policy_clock.smooth(requests)[300:]
    walk,fire=policy_closed.cycle(shaped)
    return ticks[300:],requests[300:],shaped,walk,fire


def analyze(row,events,raw,wall,delta,guard,tracking=False):
    ticks,req,shaped,walk,fire=clocks(raw,wall,delta,guard,tracking)
    k=np.flatnonzero(np.diff(walk))+1
    require(len(k)==len(events) and not walk[0] and np.all(fire[k]),'unexpected mode switches')
    rv=[]
    for ev,idx in zip(events,k,strict=True):
        s=ev['se2_ns']
        # A sample exactly at the guarded edge is ineligible.
        j=ticks.searchsorted(s+guard*1000,side='right')
        first=ticks[j]
        require(j>0 and req[j,2]==ev['yaw_after'] and req[j-1,2]==ev['yaw_before']
                and bool(walk[idx])==(ev['edge']=='start') and idx>=j,'unmatched edge')
        rv.append(dict(**row,**ev,shift_ms=delta/MS,guard_us=guard,read_tick_ns=first,
            tracked_drift_ms=(ticks[idx]-wall[0]-delta-PHASE-idx*STEP)/MS,
            boundary_us=(first-s-guard*1000)/1000,read_ms=(first-s)/MS,
            smoothing_ms=(ticks[idx]-first)/MS,sim_ns=ticks[idx],sim_ms=(ticks[idx]-s)/MS,
            sim_minus_real_ms=(ticks[idx]-ev['mit_ns'])/MS))
    return rv,(ticks,req,shaped,walk,fire)


def consistency(key,scheme,raw,grid,ticks,fire):
    t=raw['raw_target_send_ns']
    a,b=grid[0],grid[-1]
    lo,hi=t.searchsorted([a+20*MS,b-20*MS])
    x=raw['raw_target'][lo-1:hi]
    changes=t[lo:hi][np.any(np.diff(x[:,:,:2],axis=0)!=0,axis=(1,2))]
    simulated=ticks[fire]
    at=simulated.searchsorted(changes)
    residual=np.minimum(simulated[at]-changes,changes-simulated[at-1])
    return dict(series=key,scheme=scheme,observed=len(changes),
                n_within_4ms=np.count_nonzero(residual<=4*MS),
                p95_ms=np.percentile(residual,95)/MS,max_ms=residual.max()/MS)


def anomalies(key,raw,grid):
    t=raw['raw_target_send_ns']
    seq=raw['raw_target'][:,0,6]
    left,right=t.searchsorted([grid[0],grid[-1]])
    result=[]
    for i in np.flatnonzero(np.abs(np.diff(t[left:right])-2*MS)>.5*MS)+left:
        prior=t[i-49:i+1]
        after=t[i+1:i+51]
        result.append(dict(series=key,packet_ns=t[i],next_ns=t[i+1],
                      relative_ms=(t[i]-grid[0])/MS,interval_ms=(t[i+1]-t[i])/MS,
                      seq=seq[i],next_seq=seq[i+1],
                      median_phase_change_ms=np.median(after-prior-100*MS)/MS))
    return result


def sweep(raw,grid,events,delta):
    results=[]
    for name,pairs in [('phase',((d*100000,LAG) for d in range(-50,51))),
                       ('guard_legacy',((0,g) for g in range(0,2001,50))),
                       ('guard_past',((delta,g) for g in range(0,2001,50)))]:
        for offset,guard in pairs:
            r,_=analyze(dict(scan=name),events,raw,grid,offset,guard)
            results.extend(r)
    return results


def simulate(cmd,grid,p):
    """No reference events, labels or measured states provided during integration."""
    actor=phase.independent(cmd,grid,LAG,p)
    values=[]
    for _ in grid:
        values.append(record(actor))
        actor.step(None)
    states,mit=np.array(values),np.array(actor.targets)
    require(not any(w.number for w in actor.world.data.warning) and np.isfinite(states).all()
            and np.isfinite(mit).all(),'integration failure')
    return states,mit,actor.ticks,actor.shaped,actor.walking,actor.fire


def score(key,kind,raw,z,wall,state):
    """Reference samples are identical across clocks; state interpolation only for scoring."""
    q=raw['raw_imu_send_ns']
    imu=raw['raw_imu']
    t=raw['send_ns']
    order=[list(z['axis_names']).index(n) for n in NAMES]
    proj=np.column_stack([phase.project(state,order),state[:,7:10],yaw(state[:,[4,5,6,3]])])
    values=[]
    def compare(grid,use,label):
        times=grid[use]
        ii=q.searchsorted(times,'right')-1
        jj=t.searchsorted(times,'right')-1
        require(times[0]>=wall[0] and times[-1]<=wall[-1] and min(ii[0],jj[0])>=0,'range')
        ref=np.column_stack([raw['pose'][jj],imu[ii,3:6],yaw(imu[ii,6:10])])
        sim=np.column_stack([np.interp(times-wall[0],wall-wall[0],col) for col in proj.T])
        err=sim-ref
        err[:,-1]=np.degrees(err[:,-1]-err[0,-1])
        rmse=np.sqrt(np.mean(err**2,axis=0))
        return dict(series=key,scheme=kind,period=label,n=len(times),yaw_deg=rmse[-1],
            end_deg=err[-1,-1],leg_rad=max(rmse[phase.LEGS]),wheel_rad_s=max(rmse[phase.WHEELS]),
            gyro_rad_s=max(rmse[16:19]),**dict(zip([*NAMES,'wx','wy','wz'],rmse[:-1],strict=True)))
    g=z['board']
    full_grid=wall-(wall[0]-g[0])
    b=max(labels(raw,key).values())
    values.append(compare(g,(g>g[0])&(g<=b),'drive'))
    values.append(compare(g,g>g[0],'history'))
    values.append(compare(wall,(wall>=g[1])&(wall<=b),'native'))
    for ev,start in labels(raw,key).items():
        for label,l,h in [('exit',0,500),('hold',500,2500),('long',500,5500)]:
            a=start+l*MS
            b=start+h*MS
            status=cause(raw['cmd_t'],raw['cmd'],start,b)
            if b>wall[-1]:status='outside'
            if status!='ok':
                values.append(dict(series=key,scheme=kind,period=ev+'_'+label,status=status))
                continue
            r=compare(full_grid,(full_grid>=a)&(full_grid<=b),ev+'_'+label)
            truth=rotation(q,imu[:,6:10],a,b)
            pred=rotation(wall,state[:,[4,5,6,3]],a,b)
            values.append(dict(**r,status=status,real_deg=truth,sim_deg=pred,delta_deg=pred-truth))
    return values


def study(key):
    policy_clock.WORK=phase.WORK=HERE
    raw=source('D' if key.startswith('D') else key)
    z=baseline(key,raw)
    f=TASK/'正式'/(key+'.npz')
    require(sha(f)==EXT[key],'archived extension')
    with np.load(f) as old:
        wall=old['board']
        np.testing.assert_array_equal(wall[:len(z['board'])],z['board'])
        info,offsets,events=locate(key,raw,z,wall)
        cmd=dict(cmd=raw['cmd'],cmd_board_ns=raw['cmd_t'])
        variants=[]
        scores=[]
        timing=[]
        digests={}
        for kind,delta in offsets.items():
            rows,(ticks,req,shaped,walk,fire)=analyze(dict(scheme=kind),events,raw,wall,delta,LAG)
            timing.append(consistency(key,kind,raw,wall,ticks,fire))
            state,mit,*checks=simulate(cmd,wall+delta,z['params'])
            for x,y in zip(checks,[ticks,shaped,walk,fire],strict=True):
                np.testing.assert_array_equal(x,y)
            require(all(n.endswith('_foot_joint') for n in z['axis_names'][-4:]),'wheel order')
            on,off=np.column_stack(switches(mit[:,[list(z['axis_names']).index(n) for n in NAMES]])).T
            np.testing.assert_array_equal(ticks[np.column_stack((on,off)).ravel()],[r['sim_ns'] for r in rows])
            if kind=='legacy':
                for arr,k,name in [(state,'states','sim'),(mit,'mit','sim_mit')]:
                    np.testing.assert_array_equal(arr,old[k])
                    np.testing.assert_array_equal(arr[:len(z[name])],z[name])
                old_req=req
            for r in rows:r['request_diff_count']=np.count_nonzero((req!=old_req).any(axis=1))
            variants.extend(rows)
            scores.extend(score(key,kind,raw,z,wall+delta,state))
            digests[kind]={n:hashlib.sha256(np.ascontiguousarray(v)).hexdigest()
                           for n,v in [('states',state),('mit',mit),('requests',req)]}
            print(key,kind,[round(x['sim_minus_real_ms'],4) for x in rows],flush=True)
    rows,(ticks,req,_,_,fire)=analyze(dict(scheme='tracked_clock_only'),events,raw,wall,
                                      offsets[info['locked']],LAG,True)
    timing.append(consistency(key,'tracked_clock_only',raw,wall,ticks,fire))
    for r in rows:r['request_diff_count']=np.count_nonzero((req!=old_req).any(axis=1))
    variants.extend(rows)
    info.update(history_states=len(z['board']),extended_states=len(wall),target_ticks=len(ticks))
    return (info,variants,scores,sweep(raw,wall,events,offsets['past']),digests,
            timing,anomalies(key,raw,wall))


def run(out):
    file=D/'原厂策略闭环/跨速接触01/跨速积分/design.json'
    require(sha(file)==PINS[file] and json.loads(file.read_text())['lag']==LAG,'design')
    out.mkdir()
    with ProcessPoolExecutor(max_workers=3) as p:
        rows=list(p.map(study,EXT))
    table(out,'时钟与完整性',[r[0] for r in rows])
    table(out,'节拍匹配',[data for r in rows for data in r[5]])
    table(out,'节拍异常',[data for r in rows for data in r[6]])
    for k,name in enumerate(['切换','逐轴','敏感性'],1):
        table(out,name,[row for r in rows for row in r[k]])
    receipt=dict(archive={str(k.relative_to(BASE)):v for k,v in PINS.items()},extension=EXT,
                 plan=sha(HERE/'plan.md'),traces={r[0]['series']:r[4] for r in rows})
    (out/'回执.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    run(Path(sys.argv[1]))
