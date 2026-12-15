"""Keep true archived veto, timing-only rollout, and physical comparison separate."""
from pathlib import Path
from collections import Counter
import json,sys
import numpy as np
from s2r_async.recorded import Original, STEP, TTL, MS, windows
from s2r_rgb.inputs import write,jsonl
from .long_route import compare,reference,load,ts,digest,require,SIZE,OLD,tx

def native(work,dest):
    rows=load(work,'C')
    faults=[(v['at_ns'],v['kind']) for v in jsonl(work/'clock/errors.jsonl')]
    dest.mkdir()
    evidence=[]
    for offset in range(20):
        gate=Original(rows,'early',faults)
        start=rows[0]['ready_ns']+offset*MS
        finish=max(rows[-1]['ready_ns'],max(t for t,k in faults))
        delivered=tips=permits=seen=0
        trip=None
        ticks=0
        for t in range(start,finish+STEP,STEP):
            out=gate.tick(t)
            if trip is None and out['invalid']:trip=(out['issues'][0],t)
            delivered+=len(out['full'])
            tips+=len(out['alerts'])
            permits+=int(out['admit'])
            seen+=len([k for k in out['telemetry'] if k.endswith(('_board','_rx','_terminal'))])
            ticks+=1
        require(delivered==len(rows) and tips==sum(len(a['early']) for a in rows)
              and seen==sum(k.endswith(('_board','_rx','_terminal')) for _,k in faults),'replay')
        evidence.append(dict(offset_ms=offset,delivered=delivered,alerts=tips,faults=seen,ticks=ticks,permits=permits,
            first_issue=trip[0] if trip else None,issue_ms=(trip[1]-start)//MS if trip else None))
    ts.csv_out(dest/'原时序.csv',evidence)
    windows(rows,dest)
    slack=[a['stamp_ns']+TTL-a['conversion_ns']-b['ready_ns'] for a,b in zip(rows,rows[1:])]
    summary=dict(total=len(rows),alerts=sum(r['alarm'] for r in rows),native_slots=len(slack),
      nonnegative=sum(v>=0 for v in slack),every_phase=sum(v>=STEP for v in slack),
      median_native_ms=float(np.median(slack))/MS,
      first_issue=Counter(v['first_issue'] for v in evidence),ticks=sum(v['ticks'] for v in evidence),
      permits=sum(v['permits'] for v in evidence),n_offsets=len(evidence),rows=digest(work/'delivery/full.jsonl'))
    write(dest/'native.json',summary);print(summary)

def stop(path,r):
    """Only bound the simulated body after a brake. Each speed peak covers 40 substeps."""
    if r['review_ms'] is None:return None
    k=r['review_ms']//20
    with np.load(path) as z,np.load(path.parents[1]/'hold.npz') as h:
        require(k>0 and not z['requested'][k:].any() and not z['observations'][k:,17].any(),'post-trip commands')
        q=z['plant'][k-1:,:13]
        cmd=z['command'][k:]
        stopped=np.flatnonzero(~cmd.any(axis=1))
        require(len(stopped)>0 and not cmd[stopped[0]:].any(),'command never zero')
        theta=np.unwrap([ts.sim.gc.heading(a) for a in q])
        turn=np.rad2deg(theta-theta[0])
        dist=np.linalg.norm(q[:,:2]-q[0,:2],axis=1)*1000
        v=h['peak_xy'][160+k:];w=h['peak_spin'][160+k:]
        require(len(v)==len(w)==len(cmd)==len(q)-1 and np.all(v>=np.linalg.norm(q[1:,7:9],axis=1)-1e-12)
            and np.all(w>=np.linalg.norm(q[1:,10:13],axis=1)-1e-12),'substeps')
        good=(v<=.01)&(w<=.05)
        hits=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(good,25).all(1)) if len(good)>=25 else []
        static=(int(hits[0])+25)*20 if len(hits) else None
        return dict(at_ms=r['review_ms'],ramp_to_zero_ms=int(stopped[0])*20,
            yaw_cmd_before=float(z['command'][k-1,2]),yaw_cmd_first=float(cmd[0,2]),duration_ms=20*len(cmd),
            residual_deg=float(turn[-1]),peak_deg=float(abs(turn).max()),peak_xy_mm=float(dist.max()),
            displacement_mm=float(dist[-1]),first_500ms_under_limits_ms=static,
            final_500ms_under_limits=bool(len(good)>=25 and good[-25:].all()))

def compare_sets(work,out):
    short=work/'runs/C_short';long=work/'runs/C'
    reports=[tx.m.load(p/'outcome.json') for p in [work/'runs/D',short,long]]
    paths=[work/'runs'/r['row']['path'] for r in reports]
    require(all(digest(p)==r['row']['trace'] for p,r in zip(paths,reports,strict=True)),'trace digest')
    require(digest(paths[0])==digest(reference()),'original')
    pair=compare(paths[1],paths[2])
    if reports[1]['row']['reason']=='trace_end':
        require(reports[1]['trace_end_ms']==(OLD-1-6)*100 and
            all(v['shared']*20>=reports[1]['trace_end_ms'] for v in pair.values() if isinstance(v,dict)),
            'short and long clock source diverge early')
    with np.load(paths[1].parents[1]/'async.npz') as a,np.load(paths[2].parents[1]/'async.npz') as b:
        n=reports[1]['used_pairs_including_warmup']
        require(np.array_equal(a['capture'][:n],b['capture'][:n]),'source replay difference')
    summaries=[]
    for p,r in zip(paths,reports,strict=True):
        t=r['row']
        with np.load(p) as z:
            end=z['command'][-1]
            if t['strict']:
                require(t['steps']==45 and t['signed']==3 and t['reason']=='complete' and not end.any(),'acceptance')
            obs=z['observations']
            k=np.flatnonzero(obs[:,17])
            summaries.append(dict(version=r['version'],source_pairs=r['data_rows'],served=r['used_pairs_including_warmup'],
                end_ms=t['end_ms'],review_ms=t['review_ms'],residual_ms=t['residual_ms'],reason=t['reason'],strict=t['strict'],
                steps=t['steps'],tasks=t['tasks'],signed=t['signed'],home_mm=t['home_mm'],min_clearance_m=t['clearance_m'],
                min_arrival_deg=r['min_spare_deg'],min_arrival_mm=r['min_spare_mm'],permissions=len(k),path=t['path'],trace=t['trace']))
    out.mkdir()
    ts.csv_out(out/'对照.csv',summaries)
    write(out/'same_source.json',pair)
    write(out/'stop.json',{r['version']:stop(p,r['row']) for p,r in zip(paths,reports,strict=True)})
    print('paired',pair)
    for s in summaries:print(s)

if __name__=='__main__':{'native':native,'compare':compare_sets}[sys.argv[1]](*map(Path,sys.argv[2:]))
