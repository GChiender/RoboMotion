"""Post-run diagnostics. Integrated real wheel speeds below never enter a simulated action."""
from pathlib import Path
import sys,json,hashlib,gzip
import numpy as np
from s2r_coasting import brake_score as score
from s2r_coasting.brake_sim import DEV,CHECK,read,labels,require,sha
from s2r_contact.policy import prior
from s2r_passage.ground_raw import C,decode,NAMES
from s2r_sweep.clock_review import table
from .phase_math import BRANCHES,CAP,MS,gate,origin
from .phase_roll import digest,store,initialize

PREFIX={
 'CL2':(506,'a5ec52efe88b38aea95e380c210c909e0161f47ad063bf6355865444bb5ac2d2'),
 'CL3':(563,'e7d3e9e2b80bfd9eef1dc6c30c98e57508ad7094013647521bee93b918d0e64e'),
 'CR1':(634,'f94bb60c3a0e7ae64b76a7c3c3edd0f6793e5920f09a972442f071e2ba1de6e7'),
 'CR2':(644,'d94da2eaec392a32701bc956c47aa2830defe2df400b1906f9969d20b30f6257')}


def check_long(key,args,rows):
    """Verify that the shorter C prefix fallback agrees with the raw 30 s history."""
    last,expected=PREFIX[key]
    start=args['t'][0]
    h=hashlib.sha256()
    pairs=[]
    for i in range(last-3,last+1):
        f=C/'raw'/f'{i:06}.jsonl.gz'
        h.update(f.read_bytes())
        with gzip.open(f) as stream:
            for line in stream:
                if b'latentos/joint_state' not in line:continue
                stamp,x=decode('state',bytes.fromhex(json.loads(line)[3]))
                if start-30000*MS<=stamp<start:pairs.append((stamp,x))
    require(h.hexdigest()==expected,'C raw address')
    t,x=map(np.asarray,zip(*pairs))
    require(start-t[0]>29995*MS and np.all(np.diff(t)>0),'30s audit')
    for item in rows:
        i=NAMES.index(item['axis'])
        p=origin(t,x[:,i,0],x[:,i,1],start)
        require(all(item[k]==p[k] for k in ('history','edge','far','anchor_ns','last_ns')),'long check')
        item.update(pre30_readings=len(t),pre30_gap_ms=max(np.diff(t))/MS,pre30_q_min=min(x[:,i,0]),
                    pre30_q_max=max(x[:,i,0]),pre30_usable=p['valid_samples'])


def series_evidence(raw,args,items):
    ids=[list(raw['joint_names']).index(x) for x in args['names'][-4:]]
    start=args['t'][0]
    jt=raw['send_ns']
    rows=jt.searchsorted(start)-1
    last=jt.searchsorted(args['t'][-1])
    t=jt[rows:last]
    q=raw['q'][rows:last][:,ids]
    v=raw['dq'][rows:last][:,ids]
    require(max(np.diff(t))<=4*MS and np.all(np.abs(q)<=12.5),'wheel coverage')
    integral=np.vstack((np.zeros(4),np.cumsum(.5e-9*np.diff(t)[:,None]*(v[1:]+v[:-1]),axis=0)))
    for j,item in enumerate(items):
        inside=abs(q[:,j])<CAP
        hist=integral[:,j]+item['history']
        edge=integral[:,j]+item['edge']
        item.update(action_count=len(t),action_gap_ms=max(np.diff(t))/MS,q_min=min(q[:,j]),q_max=max(q[:,j]),
                 dq_max_abs=max(abs(v[:,j])),inside_count=sum(inside),end_integral=integral[-1,j],
                 inside_history_rmse=score.rms(hist[inside]-q[inside,j]) if any(inside) else None,
                 inside_edge_rmse=score.rms(edge[inside]-q[inside,j]) if any(inside) else None,
                 clip_history_rmse=score.rms(np.clip(hist,-12.5,12.5)-q[:,j]),
                 clip_edge_rmse=score.rms(np.clip(edge,-12.5,12.5)-q[:,j]))
    return ids,t,q,v,integral


def event(raw,args,items,trace,z,n,name,at,branch):
    ids,t,q,v,integral=trace
    mt=raw['raw_target_send_ns']
    i=mt.searchsorted(at)
    a=t.searchsorted(at)-1
    hips=[list(raw['joint_names']).index(x) for x in args['names'][:4]]
    dh=np.diff(raw['raw_target'][i-1:i+1,hips,0],axis=0)[0]
    real=max(abs(dh))
    ix=z['tick'].searchsorted(z['switch'][n])
    k=z['index'].searchsorted(ix)
    require(k>0 and z['index'][k]==ix,'policy switch')
    intended=max(abs(z['raw_leg'][k,:4]-z['mit'][ix-1,:4,0]))
    sent=max(abs(z['mit'][ix,:4,0]-z['mit'][ix-1,:4,0]))
    g=z['q_gate'][k]
    fire=int(gate(g,intended))
    label=int(gate(q[a],real))
    applied=int(z['applied'][k])
    require(applied==fire*branch.endswith('B'),'blend indicator')
    base=dict(series=items[0]['series'],event=name,branch=branch)
    trig=dict(**base,real_ns=at,sim_ns=z['switch'][n],real_hip_rad=real,raw_hip_rad=intended,
              sent_hip_rad=sent,real_cap=int(max(abs(q[a]))>=CAP),sim_cap=int(max(abs(g))>=CAP),
              real_gate=label,sim_gate=fire,applied=applied,match=int(fire==label),
              true_positive=label*fire,false_negative=label*(1-fire),false_positive=fire*(1-label))
    ii=np.flatnonzero((mt>=at)&(mt<at+300*MS))
    w=raw['raw_target'][ii][:,ids,2]
    tq=q[t.searchsorted(mt[ii])-1]
    calc=prior.CFG['cutoff_kp']*(q[a]-tq)
    tm=z['tick']
    pred=z['mit'][(tm>=tm[ix])&(tm<tm[ix]+300*MS),12:,2]
    jx=mt.searchsorted(at+(np.arange(len(pred))*10*MS),'right')-1
    ref=raw['raw_target'][jx][:,ids,2]
    wheels=[]
    for j,r in enumerate(items):
        qa=q[a,j]
        wheels.append(dict(**base,axis=r['axis'],real_rad=qa,real_speed=v[a,j],integral=integral[a,j],
             measured_speed_history_rad=r['history']+integral[a,j],measured_speed_edge_rad=r['edge']+integral[a,j],
             sim_start_rad=z['x'][0,22+j],sim_gate_rad=g[j],sim_hold_rad=z['q_hold'][k,j],
             real_cap=int(abs(qa)>=CAP),sim_cap=int(abs(g[j])>=CAP),
             signed_cap_match=int(np.sign(qa)*(abs(qa)>=CAP)==np.sign(g[j])*(abs(g[j])>=CAP)),
             real_effort_peak=max(abs(w[:,j])),sim_effort_peak=max(abs(pred[:,j])),
             measured_hold_rmse=score.rms(calc[:,j]-w[:,j]),sim_hold_rmse=score.rms(pred[:,j]-ref[:,j])))
    return trig,wheels


def summary(triggers,wheels,stops):
    rows=[]
    for cohort in ('C','D',''):
        for branch in BRANCHES:
            def take(r):return r['branch']==branch and r['series'].startswith(cohort)
            gs=list(filter(take,triggers))
            ws=list(filter(take,wheels))
            for window,*_ in score.WINDOWS:
                a=[r for r in stops if take(r) and r['phase']==window and r['status']=='ok']
                out=dict(cohort=cohort or 'CD',branch=branch,phase=window,events=len(gs),used=len(a),
                  signed_cap_match=sum(w['signed_cap_match'] for w in ws),axes=len(ws),
                  effort_rmse=score.rms([w['sim_hold_rmse'] for w in ws]))
                out.update({x:sum(g[x] for g in gs) for x in ('real_gate','sim_gate','match','false_positive','false_negative','applied')})
                if a:
                    out.update(yaw_mae=np.mean([r['abs_yaw'] for r in a]),yaw_max=max(r['abs_yaw'] for r in a))
                    out.update({x:score.rms([r[x] for r in a]) for x in ('leg','wheel','gyro','inclination')})
                    out.update({x:max(r[x] for r in a) for x in ('leg_worst','wheel_worst','gyro_worst','peak')})
                    if 'sim_still' in a[0]:
                        out.update(sim_still=sum(r['sim_still'] for r in a),
                                  paired_quiet=sum(r['sim_still'] and r['real_wz_quiet_ms'] is not None for r in a))
                rows.append(out)
    return rows


def main(out):
    metadata=[]
    wheels=[]
    triggers=[]
    stops=[]
    axes=[]
    for keys in (DEV,CHECK):
        info=json.loads((out/(keys[0][0]+'.json')).read_text())
        require(digest(out,keys)==info['sha'],'archives')
        if keys==CHECK:require(info['prior']==sha(out/'C.json'),'C first')
        for key,raw,args,_ in read(keys):
            items=initialize(key,raw,args)
            require(items==[r for r in info['initial'] if r['series']==key],'initial')
            if key in DEV:check_long(key,args,items)
            trace=series_evidence(raw,args,items)
            metadata.extend(items)
            for branch in BRANCHES:
                with np.load(out/f'{key}_{branch}.npz') as f:z=dict(f)
                for j,(name,at) in enumerate(labels(raw,key).items()):
                    g,w=event(raw,args,items,trace,z,j,name,at,branch)
                    triggers.append(g)
                    wheels.extend(w)
                    pairs,details=score.evaluate(raw,z,name,at,j,dict(series=key,branch=branch))
                    stops.extend(pairs)
                    axes.extend(details)
    sums=summary(triggers,wheels,stops)
    tables=dict(初态=metadata,触发=triggers,停车=stops,逐轴=axes,轮位=wheels,汇总=sums)
    for name,rows in tables.items():table(out,name,rows)
    store(out/'回执.json',dict(tables={k:len(v) for k,v in tables.items()},prefix=PREFIX,
               sha={f.name:sha(f) for f in out.iterdir() if f.suffix in ('.csv','.json','.npz')},
               scope='Historical C/D reanalysis only. No unseen session and no deployment.'))
    print({k:len(v) for k,v in tables.items()})


if __name__=='__main__':main(Path(sys.argv[1]))
