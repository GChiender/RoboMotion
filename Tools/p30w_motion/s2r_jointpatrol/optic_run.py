"""Fixed methods on the same paired support. All angular units in degrees."""
from pathlib import Path
from collections import Counter
import json,csv,sys,hashlib

import numpy as np
from .optic_data import read,synthetic,CLOCKS
from .optic_math import GRID,DELTA,profile,resample,gain

GROUPS=('D1','D0','D2','C')
METHODS=('rear','front','mean','joint','nuisance','opposite')


def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()


def save(dest,name,rows):
    f=dest/(name+'.csv')
    with f.open('x',encoding='utf-8-sig',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def limits(x):
    return [float(v) for v in np.percentile(x,[0,50,100])]


def rms(v):return float(np.sqrt(np.mean(v*v)))


def stats(label,clock,rows,ref):
    ob=np.stack([r['obs'] for r in rows])
    err=ob-ref
    mean=err.mean(1)
    base=ref.mean(1)
    discrepancy=(err[:,0]-err[:,1])*.5
    out=[]
    for name in METHODS:
        if name=='rear':v=err[:,0]
        elif name=='front':v=err[:,1]
        elif name=='opposite':v=discrepancy
        else:v=np.array([x[name] for x in rows])-base
        z=v[:,2]
        out.append(dict(group=label,clock=clock,method=name,n=len(z),
             x=rms(v[:,0]),y=rms(v[:,1]),z=rms(z),xyz=rms(v),
             bias_z=float(z.mean()),p95_z=float(np.percentile(abs(z),95)),
             max_abs_z=float(abs(z).max()),worse_z=int((abs(z)>abs(mean[:,2])+1e-10).sum()),
             camera_corr_z=float(np.corrcoef(err[:,0,2],err[:,1,2])[0,1]),
             common_power=rms(mean[:,2])**2,opposite_power=rms(discrepancy[:,2])**2))
    return out


def envelope(curve,ticks):
    i=int(curve.argmin())
    low=ticks[curve<=curve[i]*1.05]
    return dict(best_ms=int(ticks[i]),rms_deg=float(curve[i]),
                within5_ms=[int(low[0]),int(low[-1])],count=len(low))


def phase(label,clock,axes,rows,residual):
    sq=residual[:,:,:,2]**2 if axes=='z' else (residual**2).mean(-1)
    loss=sq.mean(0)
    common,diff=profile(loss)
    block=[v['event'] if label=='C' else (v['seq']-rows[0]['seq'])//10 for v in rows]
    uncertainty=resample(sq,block)
    score=dict(group=label,clock=clock,axes=axes,n=len(rows),
        rear=envelope(np.sqrt(loss[0]),GRID),front=envelope(np.sqrt(loss[1]),GRID),
        common=envelope(common,GRID),difference=envelope(diff,DELTA),resample=uncertainty,
        at0=rms(residual[:,:,20,2] if axes=='z' else residual[:,:,20,:]),
        at11=rms(residual[:,:,31,2] if axes=='z' else residual[:,:,31,:]))
    rec=[]
    for i,ms in enumerate(GRID):
        rec.append(dict(group=label,clock=clock,axes=axes,n=len(rows),ms=int(ms),
                  rear=float(np.sqrt(loss[0,i])),front=float(np.sqrt(loss[1,i])),
                  common=float(common[i]),difference=float(diff[ms+20]) if ms<=20 else None))
    return rec,score


def robustness(rows):
    """Exploratory paired sensitivity, measured independently of retention checks."""
    out={}
    for label in ('D2','C'):
        z=[r for r in rows if r['event'].startswith(label)]
        block=[v['event'] if label=='C' else (v['seq']-z[0]['seq'])//10 for v in z]
        ref=np.array([v['ref'][:,:,31,2].mean(1) for v in z])
        mean=np.array([v['mean'][2] for v in z])
        nuisance=np.array([v['nuisance'][2] for v in z])
        out[label]=dict(raw_translation=gain(mean-ref[:,0],nuisance-ref[:,0],block),
            smooth_only=gain(mean-ref[:,0],mean-ref[:,1],block),
            smooth_translation=gain(mean-ref[:,1],nuisance-ref[:,1],block),
            both=gain(mean-ref[:,0],nuisance-ref[:,1],block))
    return out


def aggregate(rows):
    scores=[];scans=[];summary=[]
    for label in GROUPS+tuple('C'+str(i) for i in range(1,8)):
        z=[r for r in rows if r['event']==label or (label=='C' and r['event'].startswith('C'))]
        ref=np.array([r['ref'] for r in z])
        observed=np.array([r['obs'] for r in z])
        for j,name in enumerate(CLOCKS):
            scores.extend(stats(label,name,z,ref[:,j,:,31,:]))
            if label in GROUPS:
                for axes in ('xyz','z'):
                    lines,meta=phase(label,name,axes,z,observed[:,:,None,:]-ref[:,j])
                    scans.extend(lines);summary.append(meta)
    return scores,scans,summary


def checks(scores):
    options={}
    for label in ('D2','C'):
        q={v['method']:v for v in scores if v['group']==label and v['clock']=='raw'}
        a,b=q['mean'],q['nuisance']
        options[label]=dict(better_z=b['z']<a['z'],better_tail=b['p95_z']<a['p95_z'],
                    xy_not_both_worse=not (b['x']>a['x'] and b['y']>a['y']))
    return options,all(all(v.values()) for v in options.values())


def main(dest):
    if dest.exists():raise ValueError('new output required')
    all_rows,rows,meta=read()
    scores,scans,summary=aggregate(rows)
    controls=synthetic(rows)
    quality,accept=checks(scores)
    dest.mkdir()
    for name,data in [('配对',all_rows),('转角',scores),('相位',scans),('视差反例',controls)]:
        save(dest,name,data)
    clocks={}
    for g in GROUPS:
        r=[v for v in all_rows if v['event']==g or (g=='C' and v['event'].startswith('C'))]
        clocks[g]=dict(status=dict(Counter(x['status'] for x in r)),
            **{key:limits([x[key] for x in r if x[key] is not None])
               for key in ('start_skew_ms','end_skew_ms','rear_delay','front_delay','condition')})
    result=dict(inputs=meta,device=False,training=False,pairs=len(all_rows),valid=len(rows),
        samples=len(scores),scans=len(scans),counterexamples=len(controls),clocks=clocks,
        phase=summary,paired_gain=robustness(rows),criteria=quality,retain_nuisance=accept,
        hashes={p.name:sha(p) for p in sorted(dest.glob('*.csv'))})
    with (dest/'摘要.json').open('x',encoding='utf-8') as out:
        json.dump(result,out,ensure_ascii=False,indent=2,allow_nan=False)
        out.write('\n')
    print('pairs',len(all_rows),len(rows),quality,accept,flush=True)


if __name__=='__main__':main(Path(sys.argv[1]))
