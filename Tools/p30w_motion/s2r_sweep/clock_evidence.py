"""Postprocess the four fixed-grid offline SR9 rollouts without selecting on trajectory scores."""
import csv
import sys
from pathlib import Path
import numpy as np

from s2r_passage.ground_raw import source,require,TASK
from .clock_math import MS,equivalent,sample
from .clock_review import PHASE,STEP,LAG,table


def load(root,name):
    with (root/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def bands(r,raw,wall):
    """Freshness check at both limits; exact inequality, no rounded grid search."""
    t=raw['cmd_t']
    cmd=raw['cmd']
    for kind,shift in [('legacy',0),(r['locked'],round(float(r['shift_ms'])*MS)
                               +(STEP if r['locked']=='past_next' else 0))]:
        ticks=wall[0]+PHASE+shift+STEP*np.arange(-300,2*len(wall))
        low,high=equivalent(t,cmd,ticks,LAG)
        low_us=(low+999)//1000
        high_us=min(2000,(high-1)//1000)
        u=cmd[sample(t,ticks,LAG)]
        require(low_us<=LAG<=high_us,'guard interval')
        for g in [low_us,high_us,low_us-1,high_us+1]:
            if 0<=g<=2000:
                same=np.array_equal(cmd[sample(t,ticks,g)],u)
                require(same==(low_us<=g<=high_us),'guard boundary')
        yield dict(series=r['series'],scheme=kind,low_ns_inclusive=low,high_ns_exclusive=high,
                   guard_min_us=low_us,guard_max_us=high_us)


def run(out):
    info=load(out,'时钟与完整性')
    edge=load(out,'切换')
    periods=load(out,'逐轴')
    timing=load(out,'节拍匹配')
    scans=load(out,'敏感性')
    require(len(edge)==80 and len(scans)==2928,'rows')
    limits=[]
    evidence=[]
    sensitivity=[]
    for row in info:
        key=row['series']
        if key!='D2':raw=source('D' if key=='D1' else key)
        with np.load(TASK/'正式'/(key+'.npz')) as f:
            limits.extend(bands(row,raw,f['board']))
        for policy,kind in [('legacy','legacy'),('prefix',row['locked'])]:
            def selected(rows):
                return [x for x in rows if x['series']==key and x['scheme']==kind]
            t,=selected(timing)
            sim=selected(periods)
            e=selected(edge)
            drive,=[x for x in sim if x['period']=='drive']
            native,=[x for x in sim if x['period']=='native']
            x=[abs(float(y['sim_minus_real_ms'])) for y in e]
            evidence.append(dict(series=key,policy=policy,scheme=kind,
                count=len(e),mae_ms=np.mean(x),peak_ms=max(x),
                matched=t['n_within_4ms'],observed=t['observed'],
                yaw_deg=drive['yaw_deg'],native_yaw_deg=native['yaw_deg'],
                leg_rad=drive['leg_rad'],wheel_rad_s=drive['wheel_rad_s'],gyro_rad_s=drive['gyro_rad_s']))
        for test in ['phase','guard_legacy','guard_past']:
            rows=[q for q in scans if q['series']==key and q['scan']==test]
            for event in sorted(set(q['event'] for q in rows)):
                for action in ['start','stop']:
                    d=[q for q in rows if q['event']==event and q['edge']==action]
                    errors=np.array([float(q['sim_minus_real_ms']) for q in d])
                    sensitivity.append(dict(series=key,event=event,edge=action,scan=test,n=len(errors),
                              min_ms=errors.min(),max_ms=errors.max(),n_within4=np.count_nonzero(abs(errors)<=4)))
    table(out,'读入等价范围',limits)
    table(out,'相位对照',evidence)
    table(out,'边沿敏感性',sensitivity)


if __name__=='__main__':
    run(Path(sys.argv[1]))
