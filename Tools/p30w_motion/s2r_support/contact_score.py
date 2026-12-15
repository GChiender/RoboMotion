"""Event windows for D7. Keep intermittent loss separate from sustained low support."""
import numpy as np
from .contact_trace import LEGS,MS,STEP,real,require
from .contact import slip,ranges,early

SIDE=dict(left=(0,2),right=(1,3),front=(0,1),rear=(2,3),FL_RR=(0,3),FR_RL=(1,2))
DT=STEP/MS

def marker(mask,n=1):
    hits=ranges(mask,n)
    return hits[0][0]*DT if hits else None

def tags(mask):
    result={name:mask[:,j] for j,name in enumerate(LEGS)}
    result.update({tag:mask[:,axes].all(1) for tag,axes in SIDE.items()})
    result['one_or_less']=mask.sum(1)>=3
    return result

def spans(case,z,start):
    events=[]
    for test,mask in [('load1',z['load']<=1),('load10',z['load']<=10),
                      ('load25',z['load']<=25),('clear5',z['edge']>.005)]:
        for group,active in tags(mask).items():
            for left,right in ranges(active,40):
                events.append(dict(case=case,test=test,group=group,start_ms=left*DT,stop_ms=right*DT,
                    start_ns=start+left*STEP,confirmation_ms=(left+39)*DT,duration_ms=(right-left)*DT,
                    right_censored=right==len(mask),other_before_end=int((z['other'][:right]>1).any())))
    return events

def summary(case,z,previous,start,events):
    row=dict(case=case,mu=z['mu'],steps=len(z['state']),contacts=z['contacts'],force_error=z['force_error'],
             moment_error=z['moment_error'],state=real.fingerprint(z['state']),control=z['control'],
             contact_sha=real.fingerprint(z['load'],z['energy'],z['edge'],z['normal'],z['horizontal']))
    for th in [2,3,5,10,15,30,60]:
        hit=np.flatnonzero(z['tilt']>th)
        row['tilt%d_ms'%th]=z['tilt_ms'][hit[0]] if len(hit) else None
        if case in previous and th>=15:
            v=previous[case]['first%d_s'%th]
            require((not v and not len(hit)) or (v and len(hit) and abs(float(v)*1000-row['tilt%d_ms'%th])<1e-8),'prior threshold')
    row.update(peak_tilt=max(z['tilt']),other_ms=marker(z['other']>1),other_geom=z['impact'])
    for group in ('left','right','front','rear','one_or_less'):
        for test in ('load10','clear5'):
            picks=[e['start_ms'] for e in events if e['case']==case and e['test']==test and e['group']==group
                       and e['start_ms']>=200 and early(e,row['other_ms'])]
            row[group+'_'+test]=min(picks) if picks else None
    return row

def measure(case,z,left,right):
    sel=slice(left*2,right*2)
    t=z['tilt_ms']
    tilt=z['tilt'][(t>=left)&(t<right)]
    n=z['load'][sel]
    a=z['energy'][sel]
    shear=z['shear'][sel]
    load=n.sum(1)
    on=n>10
    diag=(on[:,0]&on[:,3]&~on[:,1]&~on[:,2])|(on[:,1]&on[:,2]&~on[:,0]&~on[:,3])
    summary=dict(case=case,start_ms=left,end_ms=right,min_height=z['state'][sel,2].min(),
        tilt_peak_deg=max(tilt),tilt_rms_deg=real.rms(tilt),
        roll_rate_mean=z['state'][sel,7].mean(),pitch_rate_mean=z['state'][sel,8].mean(),
        normal_roll=z['normal'][sel,0].mean(),shear_roll=z['horizontal'][sel,0].mean(),
        normal_pitch=z['normal'][sel,1].mean(),shear_pitch=z['horizontal'][sel,1].mean(),
        mean_N=load.mean(),other_peak_N=z['other'][sel].max(),slip=slip(n,a),
        shear_to_load=shear.sum()/load.sum() if load.sum()>0 else None,
        diagonal_ms=diag.sum()*DT,at_most_one_ms=(on.sum(1)<=1).sum()*DT,zero_ms=(on.sum(1)==0).sum()*DT)
    for limit in (1,10,25):
        active=n>limit
        summary['diagonal_%d_ms'%limit]=DT*np.sum((active[:,0]&active[:,3]&~active[:,1]&~active[:,2])|
                                                  (active[:,1]&active[:,2]&~active[:,0]&~active[:,3]))
    for group,ix in SIDE.items():
        summary[group+'_low_ms']=(~on[:,ix].any(1)).sum()*DT
        summary[group+'_share']=n[:,ix].sum()/load.sum() if load.sum()>0 else None
    for j,k in enumerate(LEGS):
        summary[k+'_N']=n[:,j].mean()
        summary[k+'_slip']=slip(n[:,j],a[:,j])
        summary[k+'_low_ms']=(~on[:,j]).sum()*DT
        summary[k+'_mean_mm']=z['edge'][sel,j].mean()*1000
    return summary

def trace(case,z):
    return [measure(case,z,k,k+100) for k in range(0,4000,100)]
