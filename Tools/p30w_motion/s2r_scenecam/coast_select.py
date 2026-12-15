"""Rank four fixed conservative interventions using C alone, before opening D for rollout."""
from pathlib import Path
import json,sys
import numpy as np
from s2r_sweep.clock_review import table
from .coast_run import free,rule,save,require,pinned,C_ARMS,PIN
from . import coast_measure as meas

POOLED=('yaw_rmse_deg','tilt_deg','gyro_rmse','leg_rmse','wheel_rmse')
GUARDS=POOLED+('worst_leg','worst_wheel','worst_gyro')


def pool(rows,key):
    if (len(rows)!=4 or {r['sequence'] for r in rows}!=set(free.DEV) or
        any(r['observations']<=0 or not np.isfinite(r[key]) for r in rows)):
        raise ValueError('C only')
    return float(np.sqrt(sum(r[key]**2*r['observations'] for r in rows)/sum(r['observations'] for r in rows)))


def compare(totals,axes,windows):
    rows=[]
    for arm in C_ARMS:
        whole=[r for r in totals if r['arm']==arm]
        short=[r for r in windows if r['arm']==arm]
        require(len(short)==4 and {s['event'] for s in short}==set(free.DEV),'C brakes only')
        metrics={k:pool(whole,k) for k in POOLED}
        per_axis={}
        for axis in dict.fromkeys(r['axis'] for r in axes):
            matches=[v for v in axes if v['arm']==arm and v['axis']==axis]
            size={v['sequence']:v['observations'] for v in whole}
            per_axis[axis]=pool([dict(r,observations=size[r['sequence']]) for r in matches],'rmse')
        legs=list(per_axis)[:12];wheels=list(per_axis)[12:16];gyro=list(per_axis)[16:]
        require(len(legs)==12 and len(wheels)==4 and gyro==['gyro_x','gyro_y','gyro_z'],'groups')
        for group,labels in [('leg',legs),('wheel',wheels),('gyro',gyro)]:
            name=max(labels,key=per_axis.get)
            metrics['worst_'+group]=per_axis[name]
            metrics['worst_'+group+'_axis']=name
        base=rows[0] if rows else metrics
        ratio={k:metrics[k]/base[k] for k in GUARDS}
        last=max(ratio,key=ratio.get)
        rows.append(dict(arm=arm,mae=np.mean([v['abs_deg'] for v in short]),**metrics,
             rr_rmse=per_axis['RR_foot_joint'],worst_ratio=ratio[last],limiting=last,
             eligible=int(arm in rule.CANDIDATES and ratio[last]<=rule.TOLERANCE and
                          np.mean([v['abs_deg'] for v in short])<base['mae'])))
    return rows


def signature():
    return dict(pinned(),**{p.name:free.sha(p) for p in (Path(__file__),Path(meas.__file__))})


def validate(path,dest):
    lock=json.loads((dest/'选择.json').read_text())
    require(lock['prior']==PIN and lock['sources']==signature() and
            all(free.sha(dest/k)==v for k,v in lock['tables'].items()),'C lock')
    require(json.loads((path/'plan.json').read_text())==pinned(),'initial options')
    select=[dict(arm=r['arm'],mae=float(r['mae']),worst_ratio=float(r['worst_ratio']))
            for r in meas.read(dest/'C择优.csv') if r['arm']!='online']
    require(rule.pick(select)==(lock['admitted'],lock['candidate']),'C selection')
    return lock['candidate']


def run(path,dest):
    pins=signature()
    require(json.loads((path/'plan.json').read_text())==pinned(),'C inputs')
    totals,axes,windows,changes=meas.gather(path,free.DEV,C_ARMS)
    rows=compare(totals,axes,windows)
    admitted,candidate=rule.pick([r for r in rows if r['arm']!='online'])
    dest.mkdir()
    for name,values in [('C择优',rows),('C全程',totals),('C逐轴',axes),('C制动',windows),('C时钟',changes)]:
        table(dest,name,values)
    lock=dict(stage='C',hardware=False,prior=PIN,sources=pins,settings=rule.CANDIDATES,
              limits=rule.TOLERANCE,admitted=admitted,candidate=candidate,
              tables={p.name:free.sha(p) for p in sorted(dest.glob('*.csv'))})
    save(dest/'选择.json',lock)
    require(validate(path,dest)==candidate,'selection locked')
    print('C locked',admitted,candidate,free.sha(dest/'选择.json'))


if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
