"""Reread every run, check all channels and latency comparisons, report POST-command crossings."""
from pathlib import Path
import json,csv
import numpy as np
import p30_pair as p
from report import save_csv
from score_case import read, evaluate

def rows(file):
    with file.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def verify(folder):
    main=folder.name=='v1'
    root=folder/'reports'
    table=[]
    for g in ['fit','holdout']:
        k=0 if g=='fit' else 1
        w=p.cut(p.load(),k,right_only=not main)
        results=list((folder/g).glob('*/run.json'))
        p.require(len(results)==(14 if main and k==0 else 3),'case count')
        for f in results:
            r=read(f)
            mt=read(f.parent/'metrics.json')
            p.require(r['group']==k and r['input']==w['audit'] and r['verified_torque'],'provenance')
            p.require(mt['rank'][0]==1 and r['max_tilt_deg']>45,'stability result changed')
            with np.load(f.parent/'trajectory.npz') as archive:
                t=archive['t_ns']
                p.require(t[0]==w['t0'] and t[-1]==w['t1'] and p.sha(t)==r['clock_hash'],'grid')
                p.require(all(len(archive[x])==len(t) and np.isfinite(archive[x]).all() for x in archive.files),'corrupt')
            aligned=root/(g+'_'+f.parent.name+'.npz')
            if not aligned.exists():continue
            with np.load(aligned) as fz:
                a=dict(fz)
            start=w['gates'][0,0]
            valid=a['tu']>=start
            ii=np.flatnonzero(valid&(np.abs(a['sim_yaw']-a['yaw'])>1))
            onset=float((a['tu'][ii[0]]-start)/p.NS) if len(ii) else None
            one=mt['metrics']['first_second']
            p.require(one==evaluate(a,start,start+p.NS),'metric drift')
            table.append(dict(group=g,profile=mt['name'],start_ns=start,
                post_command_yaw_gt1_s=onset,tilt_error_gt5_s=mt['tilt_error_exceeds_5_s'],
                tilt_gt45_s=mt['tilt_above_45_s'],**{n:one[n] for n in
                ['yaw_deg','tilt_deg','leg_rad','wheel_rad_s','gz_rad_s']}))
    p.require(len(table)==6,'selected tables')
    p.require(len(rows(root/'axes.csv'))==16*6*(5 if main else 4),'axis table')
    p.require(len(rows(root/'delays.csv'))==16*6*(2 if main else 1),'edge table')
    if not (root/'first_second.csv').exists():save_csv(root/'first_second.csv',table)
    else:
        p.require(rows(root/'first_second.csv')==[{k:str(v) for k,v in r.items()} for r in table],'post-command table')
    for row in table:print(row['group'],row['profile'],round(row['post_command_yaw_gt1_s'],4))

if __name__=='__main__':
    root=p.OUT/'v1'
    p.require(not read(root/'frozen.json')['candidate_admitted'],'admission changed')
    verify(root)
    verify(root/'right_only')
    for file in (root/'contacts').glob('*.npz'):
        with np.load(file) as f:
            p.require(len(f['normal_N'])+1==len(f['t_ns']) and np.isfinite(f['normal_N']).all(),'support')
    p.require(len(rows(root/'contacts'/'support.csv'))==6,'contact count')
    print('23 trajectories verified, 12 alignment tables matched, 6 contact summaries')
