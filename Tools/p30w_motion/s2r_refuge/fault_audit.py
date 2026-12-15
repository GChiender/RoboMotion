"""Reconstruct independent time, actuator and physical-stop evidence from the four runs."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from s2r_rgb.inputs import require,sha
from .fault_runs import locate,report,SITES,MODES,ARM,REFERENCE,TEST
from .fault_sensor import ONSET

STEP=20


def first(bits,start):
    ids=np.flatnonzero(bits[start:])
    return int((ids[0]+start)*STEP) if len(ids) else None


def windows(enabled,requests,commands,xy,spin,start):
    """Timestamps are interval starts. Confirmation is the end of the 25th interval."""
    require(len(enabled)==len(requests)==len(commands)==len(xy)==len(spin)>start>=0,'clock length')
    off=~np.asarray(enabled,dtype=bool)
    idle=~requests.any(axis=1)
    zero=~commands.any(axis=1)
    ready=off & idle & zero & (xy<=.01) & (spin<=.05)
    count=0
    t0=None
    for j in range(start,len(ready)):
        count=count+1 if ready[j] else 0
        if count==25:
            t0=j+1
            break
    return dict(disable_ms=first(off,start),request_ms=first(idle,start),zero_ms=first(zero,start),
                quiet_start_ms=(t0-25)*STEP if t0 else None,confirmed_ms=t0*STEP if t0 else None,
                relapse=bool(t0 and not ready[t0:].all()))


def changed(a,b):
    hit=np.flatnonzero((a!=b[:len(a)]).reshape(len(a),-1).any(axis=1))
    return int(hit[0]) if len(hit) else None


def read(path):
    return json.loads(path.read_text())


def raw(path):
    with np.load(path) as z:
        return {k:z[k] for k in z.files}


def channels(folder,mode,record,obs,trip):
    capture=raw(folder/'async.npz')
    timing=capture['capture']
    video=capture['updates']
    sector=raw(folder/'ranges.npz')['samples']
    required=np.array(record['missed'])
    require(np.array_equal(required,np.arange(ONSET,len(obs)*20+1,100 if mode=='rgb' else 40)),
            'injection cadence')
    require(np.array_equal(timing[:,1],np.arange(len(timing))*100-600)
            and np.array_equal(timing[:,0],np.arange(len(timing))),'camera time')
    require(np.array_equal(timing[:,6],(timing[:,1]<ONSET)|(mode=='range')),'delivery mask')
    require(np.array_equal(video[:,0],np.arange(len(video))*20-600)
            and np.array_equal(sector[:,0],np.arange(len(sector))*20-120),'sensor time')
    updates=video[30:-1]
    scans=sector[6:-1]
    require(np.array_equal(updates[:,1],obs[:,15]) and np.array_equal(updates[:,2],obs[:,16])
            and np.array_equal(scans[:,5],obs[:,10]),'record vs controller')
    # Recompute delivery of the last range exposure, including in-flight packets.
    seq=np.arange(-120,len(obs)*20,40)
    if mode=='range':
        seq=seq[seq<ONSET]
    when=seq+np.where(seq%80==0,60,20)
    idx=np.searchsorted(when,scans[:,0],'right')-1
    require(np.array_equal(seq[idx],scans[:,1]),'range queue')
    last=ONSET//20-1
    require((scans[last:,2:4]==1).all(),'nonempty channel')
    if mode=='rgb':
        require(first(updates[:,7]>0,last)==trip and (updates[trip//20:,7]==1).all()
                and (scans[last:,5]==1).all(),'image veto')
        expected=first(updates[:,2]+20>250,last)
    else:
        require((updates[last:,7]==0).all() and (scans[trip//20:,5]==0).all(),'range veto')
        expected=first(scans[:,0]-scans[:,1]>100,last)
    require(expected==trip,'expiry mismatch')
    return scans,updates


def measure(root,site,mode):
    d=root/(site+'_'+mode)
    info=read(d/'注入.json')
    for k,v in info['digests'].items():
        require(sha(d/k)==v,'hash '+k)
    base=locate(REFERENCE,site)
    case=read(d/'case.json')
    source=read(base.parent/'case.json')
    log=read(d/'review.json')
    original=read(base/'review.json')
    for key in ('route_sha','map_sha','fixture','model','mode','graph','site'):
        require(case[key]==source[key],key)
    require(source['npz']==sha(base/'trace.npz') and source['decision']==sha(base/'review.json'),'reference')
    require(case['npz']==sha(d/'trace.npz') and case['decision']==sha(d/'review.json'),'trace')
    trace=raw(d/'trace.npz')
    hold=raw(d/'hold.npz')
    obs=trace['observations']
    n=len(obs)
    offset=ONSET//STEP
    require(np.array_equal(obs[:,0],np.arange(n)*STEP) and len(trace['warm'])==160,'control clock')
    timing=obs[:,0].astype(int)
    requested=trace['requested']
    actual=trace['command']
    enabled=obs[:,17].astype(bool)
    trip=first(obs[:,18]>0,offset)
    require(trip is not None,'no trip')
    j=trip//STEP
    records=log['events']
    after=[r for r in records if r['ms']>=ONSET and not r['permit']]
    require(after,'no rejection')
    veto=after[0]['ms']
    expected='image_deadline' if mode=='rgb' else 'range_deadline'
    scans,video=channels(d,mode,info,obs,trip)
    gyro=hold['peak_spin'][160:]
    peak=hold['peak_xy'][160:]
    q=raw(d/(site+'-body.npz'))['q']
    require(q.shape==(n*40+1,7) and np.isfinite(q).all() and
            np.array_equal(q[40::40],trace['plant'][:,:7]),'body time')
    # Pose q(t) on the 0.5 ms grid. Quaternion chord length = 2 sin(dtheta/4).
    speed=np.linalg.norm(np.diff(q[:,:2],axis=0),axis=1)*2000
    chord=np.linalg.norm(np.diff(q[:,3:7],axis=0),axis=1)
    spin=8000*np.arcsin(chord/2)
    xyerr=float(np.max(np.abs(speed.reshape(n,40).max(axis=1)-peak)))
    werr=float(np.max(np.abs(spin.reshape(n,40).max(axis=1)-gyro)))
    require(max(xyerr,werr)<1.e-8,'physical peaks')
    state=windows(enabled,requested,actual,peak,gyro,offset)
    due=state['confirmed_ms']
    require(state['zero_ms'] is not None,'no zero')
    zero=state['zero_ms']//STEP
    with np.load(base/'trace.npz') as old:
        delta={name:changed(trace[name],old[name]) for name in
               ('observations','mit','requested','command','plant')}
        require(np.array_equal(trace['warm'],old['warm']),'warmup')
    reference_q=raw(REFERENCE/ARM/(site+'-body.npz'))['q']
    body_changed=changed(q,reference_q)
    same=all(delta[k]==j for k in ('plant','mit','requested','command')) and body_changed==40*j+1
    same=bool(same and [r for r in original['events'] if r['ms']<trip]==[r for r in records if r['ms']<trip])
    graph=all(r['status']=='REVIEW' and 'STOP' in r['effects'] and 'ALERT' in r['effects']
              and not r['permit'] and r['local_fault']==expected for r in records if r['ms']>=veto)
    start_speed=float(np.linalg.norm(trace['plant'][offset-1,7:9]))
    active=bool(start_speed>.1 and enabled[offset:j].all() and actual[offset-1].any())
    disabled=bool(veto==trip==state['disable_ms']==state['request_ms'] and not enabled[j:].any()
                  and not requested[j:].any() and not actual[zero:].any())
    ramp=actual[:-1]+np.clip(requested[1:]-actual[:-1],[-.02,-.02,-.04],[.02,.02,.04])
    require(np.allclose(ramp,actual[1:],rtol=0,atol=1e-12),'ramp differs')
    require(n*STEP==records[-1]['ms']==case['ms'],'end')
    passed=bool(active and same and graph and disabled and due and not state['relapse'] and
                case['outcome']=='REVIEW' and log['reason']==expected and not log['hit'])
    displacement=np.linalg.norm(q[offset*40:,:2]-q[offset*40,:2],axis=1)*1000
    peak_id=int(displacement.argmax())
    row=dict(site=site,mode=mode,passed=passed,source_outcome=source['outcome'],fault=log['fault'],
             onset_ms=ONSET,start_speed_m_s=start_speed,trip_ms=trip,refusal_ms=veto,
             sensor_change_ms=delta['observations']*20,first_body_change_ms=.5*body_changed,
             **state,detect_delay_ms=trip-ONSET,command_zero_delay_ms=(zero-offset)*20,
             confirm_delay_ms=due-ONSET if due else None,post_confirmation_ms=n*20-due if due else None,
             peak_displacement_mm=float(displacement[peak_id]),peak_at_ms=ONSET+peak_id*.5,
             displacement_at_confirm_mm=float(displacement[(due-ONSET)*2]) if due else None,
             end_ms=n*20,missing=len(info['missed']),same_prefix=same,graph_stop=graph,disabled=disabled,
             max_speed_error=xyerr,max_spin_error=werr,case_sha=sha(d/'trace.npz'),base_sha=source['npz'],
             body_steps=len(q)-1)
    intervals=[]
    for i in range(offset-1,n):
        intervals.append(dict(site=site,mode=mode,t=int(timing[i]),last_range_ms=int(scans[i,1]),
            range_valid=int(scans[i,5]),pair_serial=int(video[i,1]),age_ms=float(video[i,2]),
            pair_valid=int(video[i,6]),fault=int(obs[i,18]),enabled=int(enabled[i]),
            request_vx=requested[i,0],request_vy=requested[i,1],request_w=requested[i,2],
            command_vx=actual[i,0],command_vy=actual[i,1],command_w=actual[i,2],
            peak_speed=peak[i],peak_angular=gyro[i],x=q[i*40,0],y=q[i*40,1]))
    return row,intervals


def score(root,dest):
    config=read(root/'设计.json')
    require(config['original']==sha(REFERENCE/'设计.json') and config['plan']==sha(TEST/'plan.md')
            and config['runner']==sha(Path(__file__).with_name('fault_runs.py'))
            and config['sensor']==sha(Path(__file__).with_name('fault_sensor.py')),'inputs')
    rows=[]
    timing=[]
    for site in SITES:
        for mode in MODES:
            try:
                row,ticks=measure(root,site,mode)
            except (AssertionError,ValueError,KeyError,OSError,TypeError,IndexError) as exc:
                row=dict(site=site,mode=mode,passed=False,error=str(exc))
                ticks=[]
            rows.append(row)
            timing.extend(ticks)
            print(site,mode,row.get('error',row['passed']),flush=True)
    dest.mkdir(exist_ok=True)
    for name,values in [('故障',rows),('时序',timing)]:
        with (dest/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=dict.fromkeys(k for r in values for k in r))
            w.writeheader()
            w.writerows(values)
    report(dest/'汇总.json',dict(passed=sum(r['passed'] for r in rows),executed=len(rows),intervals=len(timing),
            physical_steps=sum(r.get('body_steps',0) for r in rows),tests=rows))
    return all(r['passed'] for r in rows)


if __name__=='__main__':
    sys.exit(int(not score(Path(sys.argv[1]),Path(sys.argv[2]))))
