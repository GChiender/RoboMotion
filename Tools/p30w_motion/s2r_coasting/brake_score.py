"""C selection is sealed before D scoring. 20 ms source time, no per-profile alignment."""
from pathlib import Path
import json,sys
import numpy as np
from s2r_sweep.seeded import inclination
from s2r_sweep.clock_review import table
from s2r_passage.ground_math import cause,rotation
from . import brake_sim as sim
from .brake_sim import HERE,DEV,CHECK,GRID,file,sha,require,MS,labels
from .brake_math import choose

WINDOWS=(('in',-1000,0),('first',0,300),('exit',0,500),('hold',500,2500),
         ('settle',0,2500),('tail',500,5500),('all',0,5500))


def eligible(raw,t,at,end):
    if end>t[-1]:return 'outside'
    return cause(raw['cmd_t'],raw['cmd'],at,end) if end>at else 'ok'


def last_quiet(speed):
    """Time to final run of at least 25 quiet samples, counting the 25th. Gyro Z only."""
    bad=np.flatnonzero(np.abs(speed)>.05)
    first=bad[-1]+1 if len(bad) else 0
    return int((first+25)*20) if len(speed)>=first+25 else None


def end_still(w,vxy):
    return len(w)>=25 and np.all(np.abs(w[-25:])<=.05) and np.all(np.linalg.norm(vxy[-25:],axis=1)<=.01)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def evaluate(raw,z,event,at,idx,prefix):
    names=list(z['axes'])
    t=z['t']
    s=z['x']
    real=raw['raw_imu']
    it=raw['raw_imu_send_ns']
    jt=raw['send_ns']
    order=[list(raw['joint_names']).index(k) for k in names]
    mt=raw['raw_target_send_ns']
    pairs=[]
    axes=[]
    sim_at=z['switch'][idx]
    for phase,a,b in WINDOWS:
        lo,hi=at+a*MS,at+b*MS
        status=eligible(raw,t,at,hi)
        meta=dict(**prefix,event=event,phase=phase,status=status,at_ns=at,switch_error_ms=(sim_at-at)/MS)
        if status!='ok':
            pairs.append(meta)
            continue
        mask=(t>lo)&(t<=hi)
        grid=t[mask]
        require(len(grid)==(b-a)//20,'sampling period')
        i=it.searchsorted(grid,'right')-1
        j=jt.searchsorted(grid,'right')-1
        require(min(i[0],j[0])>=0 and (grid-it[i]).max()<=10*MS and (grid-jt[j]).max()<=4*MS,'gap')
        pose=raw['pose'][j][:,order]
        err=np.column_stack([s[mask,10:22]-pose[:,:12],s[mask,38:42]-pose[:,12:],s[mask,7:10]-real[i,3:6]])
        values=np.sqrt((err*err).mean(0))
        tilt=inclination(real[i,6:10],s[mask][:,[4,5,6,3]])
        turn=rotation(it,real[:,6:10],lo,hi)
        pred=rotation(t,s[:,[4,5,6,3]],lo,hi)
        tm=z['tick']
        kp=(tm>lo)&(tm<=hi)
        # Target agreement is a diagnostic. Recorded MIT never enters simulation.
        im=mt.searchsorted(tm[kp],'right')-1
        commands=raw['raw_target'][im][:,order,:6]
        delta=z['mit'][kp]-commands
        loss=values[:12];wv=values[12:16];g=values[16:]
        loads=z['loads_N'][mask]
        total=loads.sum()
        require(total>0,'missing contact')
        row=dict(**meta,n=len(grid),real_deg=turn,sim_deg=pred,yaw_error=pred-turn,abs_yaw=abs(pred-turn),
                 leg=rms(loss),wheel=rms(wv),gyro=rms(g),inclination=rms(tilt),peak=max(tilt),
                 leg_worst=max(loss),wheel_worst=max(wv),gyro_worst=max(g),leg_ok=sum(loss<=.02),
                 wheel_ok=sum(wv<=.15),gyro_ok=sum(g<=.05),incl_ok=int(rms(tilt)<=1 and max(tilt)<=3),
                 mit_leg_rad=rms(delta[:,:12,0]),mit_wheel_rad_s=rms(delta[:,12:,1]),
                 physical_slip_mm_s=1000*np.sqrt(z['contact_sq_N_m2s2'][mask].sum()/total),
                 supported_fraction=np.mean((loads>0).all(axis=1)))
        if not a:
            def timing(signal):
                d=last_quiet(signal)
                return None if d is None else (grid[d//20-1]-at)/MS
            row.update(real_wz_quiet_ms=timing(real[i,5]),sim_wz_quiet_ms=timing(s[mask,9]),
                       sim_still=int(end_still(s[mask,9],z['vxy'][mask])))
        pairs.append(row)
        axes.append(dict(**meta,**dict(zip(names+['gyro_x','gyro_y','gyro_z'],values,strict=True))))
    return pairs,axes


def group(out,keys,config):
    rows=[]
    axes=[]
    for key,raw,args,label in sim.read(keys):
        for slot,k in config:
            branch='paired' if k else 'full' if slot else 'sr9'
            with np.load(file(out,key,slot,k)) as src:z=dict(src)
            np.testing.assert_array_equal(z['t'],args['t'])
            np.testing.assert_array_equal(z['axes'],args['names'])
            for j,(evt,at) in enumerate(labels(raw,key).items()):
                if k and k!=j+1:continue
                vals,cols=evaluate(raw,z,evt,at,j,dict(series=key,slot=slot,branch=branch))
                rows+=vals;axes+=cols
    return rows,axes


def write(path,data):
    with path.open('x') as fp:
        json.dump(data,fp,indent=2,ensure_ascii=False,allow_nan=False)
        fp.write('\n')


def pins(out):
    files=[HERE/'plan.md',*[Path(__file__).parent/n for n in ('brake_sim.py','brake_math.py','brake_score.py')],
           *[out/n for n in ('开发.csv','排序.csv')],*[file(out,k,i) for k in DEV for i in GRID]]
    return {p.name:sha(p) for p in files}


def run(out):
    dev,ax=group(out,DEV,[(s,0) for s in GRID])
    table(out,'开发',dev)
    best,omitted,rank=choose([r for r in dev if r['phase']=='settle' and r['status']=='ok'])
    table(out,'排序',rank)
    freeze=out/'冻结.json'
    write(freeze,dict(slot=best,leave_one_out=omitted,dev=list(DEV),check=list(CHECK),pins=pins(out),
                      baseline=sim.LOCK))
    print('C fixed',best,omitted,flush=True)
    sim.jobs(out,DEV,[best],True)
    paired,supp=group(out,DEV,[(best,1)])
    lock=json.loads(freeze.read_text())
    require(lock['slot']==best and lock['pins']==pins(out),'freeze')
    sim.jobs(out,CHECK,[0,best])
    sim.jobs(out,CHECK,[best],True)
    review,cols=group(out,CHECK,[(0,0),(best,0),(best,1),(best,2)])
    table(out,'逐窗',[r for r in dev if r['slot'] in (0,best)]+paired+review)
    table(out,'逐轴',ax+supp+cols)
    require(lock['pins']==pins(out),'changed parameters')


if __name__=='__main__':run(Path(sys.argv[1]))
