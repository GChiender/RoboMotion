"""Bias injection at the virtual camera extrinsic and gyro-referenced odometry interface."""
import json,math,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from . import margin
from . import hold_replay as r
from .hold_age import rotate,save

PROFILES=('zero','minus03','plus03','minus06','plus06','minus10','plus10','wave06','jump','wave10')


def offset(name,t):
    if name=='zero':return 0.
    if name=='jump':return .6 if t>=25660 else -.6
    magnitude=int(name[-2:])/10.
    if name.startswith('wave'):return magnitude*math.sin(math.tau*t/2600.)
    return magnitude*(-1 if name.startswith('minus') else 1)


def reflect(q,room,goal):
    """Mirror XZ plane in the room. Angular velocities are axial vectors."""
    h=room['size'][1]
    s=dict(room,boxes=[[x,h-v,u,h-y,z] for x,y,u,v,z in room['boxes']])
    b=q.copy();b[:,1]=h-b[:,1];b[:,[4,6,8,10,12]]*=-1.
    return b,s,[goal[0],h-goal[1],-goal[2]]


def work(job):
    root,entry,room,mirror,profile=job
    sid=entry['scene']
    base=entry['group']+'_'+entry['name']
    previous=json.loads((root/entry['group']/entry['name']/'review.json').read_text())
    _,point,h,inspect=previous['tasks'][len(previous['replies'])]
    r.need(inspect,'arrival metadata')
    target=[*point,h]
    with np.load(root/'延续'/(base+'.npz'),allow_pickle=False) as a:q=a['pose_rates']
    if mirror:q,room,target=reflect(q,room,target)
    run=base+('_reflected' if mirror else '')
    gate=r.GeometryGate(room)
    assumption=dict(run=run,source='synthetic_only',issued_ms=0,expires_ms=30600,limit_deg=.6)
    virtual=q.copy()
    if profile!='zero':
        for j in range(len(q)):
            virtual[j]=rotate(q[j],offset(profile,20*j))
    times=range(3000,30601,20) if sid=='P46' else r.TIMES
    rows=[]
    for t in times:
        j=t//20
        # Only synthesized messages reach eligibility. Referee and offset labels are attached afterwards.
        loc,_=r.stamp(t,j-5,virtual,target,gate,room,17731+int(sid[1:]))
        base_ok=loc['position'] and loc['heading']
        z=margin.assess(run,t,t,loc,assumption)
        default=margin.assess(run,t,t,loc)
        r.need(not (default['current'] or default['both']),'unchecked uncertainty')
        r.need((not z['current'] or base_ok) and (not z['both'] or z['current']),'veto bypass')
        actual=r.judge(q,j,target)
        r.need(actual['true_still'],'unexpected motion')
        rows.append(dict(source=base,sid=sid,model=entry['model'],mirror=int(mirror),
               profile=profile,elapsed_ms=t,bias=offset(profile,t),bias_at_exposure=offset(profile,t-100),
               current_obs=loc['estimate_deg'],depth_obs=loc['fit_deg'],depth_pad=loc['pad_deg'],
               prior=int(base_ok),unknown=int(default['current']),current=int(z['current']),both=int(z['both']),
               why=z['reason'],true_deg=actual['true_deg'],valid=int(actual['physical'])))
    return rows


def selections(parent,prior):
    records=json.loads((prior/'原件.json').read_text())
    for key,val in records.items():r.need(r.digest(parent/key)==val,'changed source '+key)
    entries=[]
    for s in r.csv_read(parent/'逐次.csv'):
        if s['review']=='1' and (s['group']=='natural' or s['scene']=='P45'):entries.append(s)
    r.need(len(entries)==12,'original trajectories')
    rooms={s['id']:s for s in r.layouts()}
    jobs=[]
    for row in entries:
        for m in ([False,True] if row['scene']=='P46' else [False]):
            for profile in PROFILES:jobs.append((parent,row,rooms[row['scene']],m,profile))
    return jobs


def identical(rows,prior):
    lookup={(x['model'],int(x['elapsed_ms']),float(x['bias_deg'])):x
        for x in r.csv_read(prior/'时延偏角逐拍.csv') if x['age_ms']=='100'}
    checked=0
    for row in rows:
        if row['mirror'] or row['sid']!='P46' or row['profile'] not in ('zero','plus06','minus06'):continue
        old=lookup[row['model'],row['elapsed_ms'],row['bias']]
        r.need((old['eligible']=='True')==bool(row['prior']) and
            (old['physical']=='True')==bool(row['valid']) and
            float(old['geom_deg'])==row['depth_obs'],'baseline changed')
        checked+=1
    r.need(checked==8286,'old sample count')
    return checked


def main(out,parent,prior,mode):
    jobs=selections(parent,prior)
    with ProcessPoolExecutor(max_workers=6) as pool:
        data=list(pool.map(work,jobs))
    rows=[row for group in data for row in group]
    dense=[r0 for r0 in rows if r0['sid']=='P46']
    fixed=[r0 for r0 in rows if not r0['mirror'] and r0['elapsed_ms'] in r.TIMES]
    match=identical(rows,prior)
    r.need(len(fixed)==1200 and len(dense)==55240,'denominator')
    if mode=='run':out.mkdir()
    save(out,'十二轨迹.csv',fixed,mode)
    save(out,'双向逐拍.csv',dense,mode)
    print(mode,len(fixed),len(dense),match)


if __name__=='__main__':main(*map(Path,sys.argv[1:4]),sys.argv[4])
