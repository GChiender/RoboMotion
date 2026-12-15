"""Read-only pairing of the frozen crossing runs and the six supplemental integrations."""
from pathlib import Path
import sys
import numpy as np
from s2r_coasting import check,inspect_stop
from s2r_precision.measure import holds
from . import settle,experiment as ex,metrics,grade
from .experiment import sha,load,write,require


def compare(leg,raw,cmd,cap):
    """Independent reconstruction on whole zero-command intervals."""
    n=len(leg)
    if not (n>0 and raw.shape==leg.shape==(n,12) and cmd.shape==(n,3) and cap.shape==(n,)
            and np.isin(cap,[0,1]).all() and np.isfinite(raw).all() and np.isfinite(cmd).all()):
        raise ValueError('invalid history')
    subset=np.zeros(n,bool)
    zero=abs(cmd).max(axis=1)<=1.e-10
    starts=np.flatnonzero(np.diff(np.r_[0,zero,0])).reshape((-1,2))
    for a,b in starts:
        if a>0 and cap[a]:subset[a:b]=True
    wanted=check.transition(raw,subset,'long')
    active=(leg!=raw).any(axis=1)
    if np.any(active&~zero) or not np.allclose(wanted,leg,rtol=0,atol=1.e-12):
        raise ValueError('transition mismatch')
    return int(active.sum())


def score(folder,d,rec,mode):
    row=metrics.assess(folder,d,rec)
    p=folder.parent/row.pop('source')
    with np.load(p) as z:
        cmd=z['command']
        ob=z['observations']
        stop=(abs(cmd).max(1)<=1.e-10)
        episodes=holds(ob[:,0],stop,z['plant'][:,:7])
    monitor=load(p.parent.parent/'monitor.json')
    stamp=monitor['first_alarm']
    row.update(mode=mode,alarm_ms=stamp,peak_deg=float(max(g['peak_deg'] for g in episodes)),
               alarm_bound_deg=None,alarm_true_deg=None,alarm_mm=None,alarm_fit_deg=None,alarm_prev_deg=None)
    # Report the same return waypoint separately, independent of terminal reason.
    row.update(step28_zero_ms=None,step28_first_deg=None,step28_delta1400_deg=None,
               step28_arrival_ms=None,step28_error_deg=None,step28_pad_deg=None,step28_status=None)
    if row['site']=='U812':
        doc=load(p.with_name('review.json'))
        require(doc['tasks'][27][1]==[6.6,10.] and np.isclose(doc['tasks'][27][2],3*np.pi/4),'stop')
        k,=[i for i,j in np.flatnonzero(np.diff(np.r_[0,stop,0])).reshape(-1,2)
            if int(ob[i,1])==27 and j-i>70]
        row.update(step28_zero_ms=int(k*20),step28_first_deg=float(np.rad2deg(ob[k,4])),
                   step28_delta1400_deg=float(np.rad2deg(ob[k+70,4]-ob[k,4])))
        visits=[e for e in doc['geometry'] if e['goal'][:2]==[6.6,10.] and e['ms']>=k*20]
        if visits:
            v=visits[0]
            row.update(step28_arrival_ms=v['ms'],step28_error_deg=v['result']['error_deg'],
                       step28_pad_deg=v['result']['yaw_pad_deg'],step28_status=v['result']['reason'])
    if stamp is not None:
        require(monitor['alarm']=='rotation','unexpected monitor')
        # Independent rotation monitor may trip after a prior arrival veto.
        obs,cmd,*_,yaw=inspect_stop.motion(p,load(p.with_name('review.json')))
        scans=inspect_stop.scans(p.parent.parent,d['cfg']['maps'][row['site']],obs,yaw,
                                  inspect_stop.final_zero(cmd),stamp,'drift_rotation')
        last=scans[-1]
        row.update(alarm_bound_deg=last['watch_bound_deg'],alarm_true_deg=last['truth_stamp_change_deg'],
                   alarm_mm=last['watch_distance_bound_mm'],alarm_fit_deg=last['watch_change_deg'],
                   alarm_prev_deg=scans[-2]['watch_bound_deg'])
    return row,p


def pairs(root):
    d,jobs=settle.inputs()
    baseline=ex.HERE/'三维'
    require(load(root/'设计.json')==dict(prior=settle.DESIGN,mode='long',ticks=12,
            blend=settle.BLEND,jobs=jobs,device=False),'supplemental design')
    for j,r in zip(jobs,load(root/'回执.json'),strict=True):
        require(j==r['result']['job'],'tuple')
        old,p=score(baseline,d,grade.marker(baseline,j),'base')
        new,f=score(root,d,r['result'],'long')
        print('audit',j[2:4],old['reason'],new['reason'],old['passed'],new['passed'],flush=True)
        audit,_=check.compare(p,f,'long',j[3])
        for col in ('warning_ms','entry_ms','appearance_ms','strict500','restarts','resume_ms','zero_overlap'):
            require(old[col]==new[col], 'different crossing '+col)
        require(audit['first']>=d['horizon'], 'changed before crossing audit')
        raw=ex.folder(root,j)/j[3]/j[4]/(j[2]+'-raw.npz')
        require(audit['raw']==r['raw']==sha(raw),'raw history')
        with np.load(raw) as z,np.load(f) as tr,np.load(f.parent.parent/'monitor.npz') as mon:
            active=compare(tr['mit'][:,:12,0],z['leg'][160:],tr['command'],mon['anchors'][80:,1].astype(bool))
        require(active==audit['modified'] and audit['baseline']==old['trace'],'validation')
        delta=dict(site=j[2],kind=j[3],old_passed=old['passed'],passed=new['passed'],
                   old_peak_deg=old['peak_deg'],peak_deg=new['peak_deg'],reason=new['reason'],
                   trace=new['trace'],**audit)
        yield delta,old,new


def report(root,out):
    detail=[]
    runs=[]
    for delta,b,a in pairs(root):
        detail.append(delta)
        runs.extend([b,a])
    require(len(detail)==6 and len(runs)==12,'records')
    out.mkdir()
    grade.csv_out(out/'对照.csv',detail)
    grade.csv_out(out/'轨迹.csv',runs)
    proof=dict(device=False,mode='long',ticks=12,baseline=settle.DESIGN,blend=settle.BLEND,
        inputs=sha(root/'设计.json'),receipt=sha(root/'回执.json'),
        metrics=sha(Path(metrics.__file__)),check=sha(Path(check.__file__)),
        schedule=sha(Path(ex.__file__)),entries=len(detail),
        tables={p.name:sha(p) for p in sorted(out.glob('*.csv'))})
    for label in ('base','long'):
        arm=[x for x in runs if x['mode']==label]
        proof[label]=dict(complete=sum(x['complete'] for x in arm),passed=sum(x['passed'] for x in arm),
             signed=sum(x['signed'] for x in arm),alarms=sum(x['alarm_ms'] is not None for x in arm),
             dynamic_strict=sum(x['strict500'] or 0 for x in arm),dynamic_n=sum(x['covered'] for x in arm))
    write(out/'回执.json',proof)
    print(proof)


if __name__=='__main__':report(Path(sys.argv[1]),Path(sys.argv[2]))
