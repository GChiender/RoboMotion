"""Post-hoc matching, independent zero-command reconstruction, and retained sensor timing."""
from pathlib import Path
from collections import Counter
from statistics import median
import numpy as np
from s2r_coast import proof
from s2r_crossing.grade import read
from s2r_reentry import brake
from .coast_run import OLD,require,sha,load


def angle_window(yaw,a,b):
    if not (0<=a<b<len(yaw) and np.isfinite(yaw[a:b+1]).all()):raise ValueError('window')
    if b-a<70:return None
    y=np.degrees(np.unwrap(yaw[a:a+71]))
    return dict(d120_deg=y[6]-y[0],d400_deg=y[20]-y[0],d1400_deg=y[70]-y[0],tail_deg=y[70]-y[20])


def spans(zero):
    return np.flatnonzero(np.diff(np.r_[0,zero,0])).reshape(-1,2)


def reconstruct(raw,gz,zero,cap,mode):
    n=len(raw)
    if (raw.shape!=(n,12) or any(a.shape!=(n,) for a in (gz,zero,cap)) or
            not np.isfinite(raw).all() or not np.isfinite(gz).all() or mode not in ('base','long','split','even')):
        raise ValueError('source shape')
    out=raw.copy()
    chosen={}
    for a,b in spans(zero):
        if not a or not cap[a] or np.max(abs(raw[a,:4]-raw[a-1,:4]))<.2:continue
        count=6 if mode=='even' or mode=='split' and abs(gz[a])<=.025 else 12
        chosen[int(a)]=count
        if mode=='base':continue
        j=min(a+count-1,b)
        r=np.arange(1,j-a+1)[:,None]/count
        out[a:j]=(1-r)*raw[a-1]+r*raw[a:j]
    return out,chosen


def archived():
    pairs=read(OLD/'全量对照.csv')
    table=read(OLD/'全量轨迹.csv')
    require(len(pairs)==96 and len(table)==192,'matrix')
    result={}
    for j,pair in enumerate(pairs):
        rows=table[2*j:2*j+2]
        key=(pair['site'],pair['kind'])
        require(key not in result and [v['mode'] for v in rows]==['base','long'],'paired')
        refs=[]
        for v in rows:
            base=v['mode']=='base'
            parent=brake.BASE.parent if base else brake.ROOT/('扩展' if v['split']=='extension' else '')
            f=parent/v['source']
            require(pair['baseline' if base else 'trace']==v['trace'] and
                    (v['site'],v['kind'])==key,'trace join')
            refs.append((f,v,None if base else pair['raw']))
        result[key]=refs
    return result


def decode(path,row,raw_sha,mode):
    """Use simulation state only as an output. Inputs come from actor-side archives."""
    folder=path.parent.parent
    proof_doc=load(folder/'result.json')
    require(sha(path)==row['trace']==proof_doc['npz'] and sha(folder/'async.npz')==proof_doc['additional']
            and sha(folder/'hold.npz')==row['peaks'] and sha(folder/'monitor.npz')==row['monitor']
            and sha(path.with_name('review.json'))==row['log'],'source')
    with np.load(path) as tr,np.load(folder/'hold.npz') as h,np.load(folder/'monitor.npz') as m, \
            np.load(folder/'async.npz') as sensor:
        cmd=tr['command'];ob=tr['observations'];leg=tr['mit'][:,:12,0]
        q=np.vstack((tr['warm'][-1,:7],tr['plant'][:,:7]))
        clk=h['clock'][160:];cap=m['anchors'][80:,1].astype(bool)
        gyro=sensor['gyro'][159:-1]
        require(tr['columns'][5]=='gyro' and tuple(tr['axis'][-4:])==
                tuple(x+'_foot_joint' for x in ('FL','FR','RL','RR')),'axes')
    proof.clock_check(clk,ob,cap,cmd)
    require(np.array_equal(gyro[:,0],ob[:,0]) and np.array_equal(gyro[:,1]+5,gyro[:,0])
            and max(abs(gyro[:,4]-ob[:,5]))<5.01e-6,'delivered gyro')
    gz=gyro[:,4]
    zero=abs(cmd).max(axis=1)<=1.e-10
    raw=leg
    if mode!='base':
        source=next(x for x in path.parents if x.name=='lookout')/(row['site']+'-raw.npz')
        require(sha(source)==raw_sha,'unmixed targets')
        with np.load(source) as data:
            raw=data['leg'][160:]
            if mode in ('split','even'):
                np.testing.assert_array_equal(gz,data['gz'][160:])
                selections=data['n'][160:]
    predicted,chosen=reconstruct(raw,gz,zero,cap,mode)
    np.testing.assert_allclose(predicted,leg,rtol=0,atol=1.e-12)
    changed=(leg!=raw).any(1)
    require(not changed[~zero].any(),'moving handoff')
    if mode in ('split','even'):
        require(all(selections[a]==duration for a,duration in chosen.items()),'duration')
    w,x,y,z=q[:,3:7].T
    yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    rows=[]
    for a,b in spans(zero):
        if not a:continue
        segment=angle_window(yaw,a,b)
        if not segment:continue
        wheel=clk[a,5:9]
        i=int(np.argmax(abs(gz[a:a+21])))
        rows.append(dict(step=int(ob[a,1])+1,zero_ms=int(a*20),hold_ms=int((b-a)*20),
             eligible=int(a in chosen),selection=chosen.get(a) if mode!='base' else None,
             gz0=float(gz[a]),gz120=float(gz[a+6]),gz400=float(gz[a+20]),
             early_peak_rad_s=abs(gz[a+i]),early_peak_ms=i*20,
             right_minus_left_rad_s=float(np.mean(wheel[[1,3]])-np.mean(wheel[[0,2]])),
             spread_rad_s=float(np.ptp(wheel)),wheel_max_rad_s=float(abs(wheel).max()),
             hip_jump_rad=float(max(abs(leg[a,:4]-leg[a-1,:4]))),
             raw_jump_rad=float(max(abs(raw[a,:4]-raw[a-1,:4]))),**segment))
    multiple=Counter(u['step'] for u in rows)
    return {v['step']:v for v in rows if multiple[v['step']]==1},changed,chosen,ob,len(rows)


def bucket(a,b):
    if not (a and b):return 'missing'
    if not (a['eligible'] and b['eligible']):return 'unmatched_trigger'
    flags=[abs(v['gz0'])<=.025 for v in (a,b)]
    return 'low' if all(flags) else 'high' if not any(flags) else 'changed_band'


def match(key,refs):
    s,k=key
    cases=[]
    counts=[]
    for f,row,digest in refs:
        info,_,_,_,n=decode(f,row,digest,row['mode'])
        cases.append(info)
        counts.extend([n,len(info)])
    before,after=cases
    a,b=[load(v[0].with_name('review.json'))['tasks'] for v in refs]
    require(a==b,'task list')
    rows=[]
    for step in sorted(set(before)|set(after)):
        x,y=before.get(step),after.get(step)
        target=a[step-1]
        item=dict(site=s,kind=k,step=step,goal_x=target[1][0],goal_y=target[1][1],
                  band=bucket(x,y))
        for prefix,part in (('base',x),('long',y)):
            if part:item.update({prefix+'_'+name:value for name,value in part.items() if name!='step'})
        if x and y:
            item.update({m:abs(y[m])-abs(x[m]) for m in ('d120_deg','d400_deg','tail_deg','d1400_deg')})
        rows.append(item)
    return rows,counts


def describe(rows):
    out=[]
    for label in ('triggered','low','high','changed_band','unmatched_trigger','missing'):
        rr=[r for r in rows if r['band']==label or label=='triggered' and r['band'] in ('low','high','changed_band')]
        rec=dict(band=label,stops=len(rr),sites=len(set(r['site'] for r in rr)))
        if rr and label!='missing':
            for field in ('d120_deg','d400_deg','tail_deg','d1400_deg'):
                rec['median_delta_abs_'+field]=median(r[field] for r in rr)
                rec['worse_'+field]=sum(r[field]>0 for r in rr)
            rec['shorter_early_larger_final']=sum(r['d400_deg']<0<r['d1400_deg'] for r in rr)
        out.append(rec)
    return out
