"""Audit without importing any of the control, simulator or scorer implementations."""
import csv, json, sys, hashlib, math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

ms=1000000
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def check(x,y,eps=1e-8):
    np.testing.assert_allclose(x,y,rtol=0,atol=eps)
def rms(x):
    return np.linalg.norm(x)/len(x)**.5
def lookup(path,keys):
    with path.open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    d={tuple(r[k] for k in keys.split()):r for r in rows}
    assert len(rows)==len(d)
    return d

def signal(u):
    vel=acc=0.
    answer=[]
    for request in u*1.3:
        gap=request-vel
        direction=1. if gap>=acc*abs(acc)/60 else -1.
        top=math.sqrt(max(0,acc*acc*.5+30*gap*direction))
        first=(top-direction*acc)/30
        if first+top/30<=.01:
            vel,acc=request,0.
        else:
            up=min(.01,max(0.,first))
            vel+=.01*acc+direction*30*(.00005-(.01-up)**2)
            acc+=direction*30*(2*up-.01)
        answer.append(vel)
    return np.array(answer)

def analyze(x,y):
    n=len(x)
    t=np.arange(n)/50
    z=np.stack((x,y),axis=1)
    spec=np.fft.rfft((z-z.mean(0))*np.hanning(n)[:,None],n=65536,axis=0)
    unit=50/65536
    lo,hi=math.ceil(1/unit),math.floor(4/unit)
    freqs=(lo+np.argmax(abs(spec[lo:hi+1]),axis=0))*unit
    angles=[]
    for k in range(50,n-51,25):
        part=z[k-50:k+51]
        w=np.hanning(101)
        centered=part-np.average(part,axis=0,weights=w)
        p=(w*np.exp(-2j*np.pi*freqs[0]*np.arange(101)/50))@centered
        assert min(2*abs(p)/w.sum()/np.average(centered**2,axis=0,weights=w)**.5)>=.25
        angles.append(np.angle(p[1]/p[0]))
    return [*freqs,(len(angles)-1)*.5,np.rad2deg(np.sum(np.angle(np.exp(1j*np.diff(angles)))))]

def torque(raw,tag,begin,end,margin,tbl):
    st,tt=raw['state_board_ns'],raw['target_board_ns']
    k=np.where((st>=begin+margin)&(st<end-margin))[0]
    t=st[k]
    assert np.diff(t).max()<=4*ms
    j=np.searchsorted(tt,t+1)-1
    j5=np.searchsorted(tt,t-5*ms+1)-1
    assert np.diff(tt[j[0]-6:j[-1]+1]).max()<=4*ms
    out=[]
    for w in range(3,16,4):
        name=raw['joint_names'][w]
        u=raw['target'][:,w]
        v,tau=raw['state'][k,w,1:3].T
        def predicted(index):
            assert not u[index,2:4].any()
            return (u[index,1]-v)*u[index,4]
        immediate,back,prior5=map(predicted,(j,j-3,j5))
        gain=np.linalg.lstsq(back[:,None],tau,rcond=None)[0][0]
        age=(t-tt[j-3])/ms
        ref=tbl.pop((tag,name))
        stats=[len(k),gain,np.median(age),rms(tau-immediate),rms(tau-.5*immediate),
               rms(tau-.5*back),rms(tau-.5*prior5),rms(back)]
        check(stats,[float(ref[c]) for c in list(ref)[2:]],1e-10)
        out.append(dict(tag=tag,name=name,n=len(k),gain=gain,age_ms=np.median(age),
            lag5_same=int(sum(j-3==j5)),rmse_0=stats[4],rmse_3=stats[5],rmse_5=stats[6],
            zero_fraction=float(np.mean(tau==0)),at_max=int(sum(np.abs(back)>=u[j-3,5]))))
    return out

def phase(table,key,m,ref,pred,names,score):
    results=[]
    for i in range(3,16,4):
        h=analyze(ref[m,i],pred[m,i])
        csvrow=table.pop((*key,names[i]))
        fields=['real_hz','sim_hz','span_s','shift_deg']
        for row in (score[i//4],csvrow):
            check(h,[float(row[f]) for f in fields],1e-7)
        results.append(h)
    return np.mean(results,axis=0).tolist()

def trial(raw,archive,prior,row,params,byaxis,byphase):
    group=row['split']+1
    i=row['model']
    key=str(group),str(i)
    f=archive/row['trace']
    assert f.name==f'g{group}_m{i:02d}.npz' and sha(f)==row['sha256'] and params==row['params']
    with np.load(f) as z:
        a=dict(z)
    with np.load(prior/'时序'/f'g{group}_4_10_-1.npz') as z:
        for name in z:
            if i==0 or name not in ('sim','relative_angle','sim_mit'):
                np.testing.assert_array_equal(a[name],z[name])
    edges=raw['turn_command_board_ns'][2*group-2:2*group]
    grid=np.arange(edges[0,0]-200*ms,edges[-1,1]+1500*ms,20*ms)
    tick=np.arange(2*len(grid))*10*ms+grid[0]+1500000
    check(grid-a['board'],0)
    check(tick-a['tick_ns'],0)
    j=raw['cmd_board_ns'].searchsorted(tick)-1
    assert not raw['cmd'][j,:2].any()
    req=signal(raw['cmd'][j,2])
    check(req,a['filtered'])
    moving=req**2>.05
    changes=set((np.flatnonzero(np.diff(moving))+1).tolist())
    fire=[]
    for k in range(len(tick)):
        if not fire or k-fire[-1]==2 or k in changes:fire.append(k)
    np.testing.assert_array_equal(fire,np.where(a['fired'])[0])
    steps=3+np.array(fire)*20
    check(a['sensor_tick'],np.c_[steps,(steps-4).clip(0),(steps-10).clip(0)])
    mit=a['sim_mit']
    assert np.isfinite(mit).all()
    np.testing.assert_array_equal(mit[~a['fired']],mit[:-1][~a['fired'][1:]])
    sim=a['sim']
    assert sim.shape==(len(grid),42) and np.isfinite(sim).all()
    names=list(raw['joint_names'])
    assert row['joint_order']==names
    order=[list(a['axis_names']).index(n) for n in names]
    delays=[8 if 'hip' in n else params[-1]*2 if 'foot' in n else
            12 if params[0] and 'calf' in n and n[0]=='F' else 0 for n in names]
    check(a['delay_ticks'][order,0],delays)
    state=raw['state'][np.searchsorted(raw['state_board_ns'],grid+1)-1]
    ref=np.where(np.arange(16)%4==3,state[:,:,1],state[:,:,0])
    pred=sim[:,10+np.array(order)+16*(np.arange(16)%4==3)]
    errs=np.linalg.norm(pred-ref,axis=0)/len(ref)**.5
    check(errs,row['per_axis_rmse_rad_or_rad_s'])
    for idx,name in enumerate(names):
        entry=byaxis.pop((*key,name))
        check(errs[idx],float(entry['rmse']))
        assert entry['unit']==('rad/s' if idx%4==3 else 'rad')
    wheel=np.arange(16)%4==3
    check([max(errs[~wheel]),max(errs[wheel]),sum(errs<=np.where(wheel,.15,.02))],
        [row[k] for k in ['worst_leg_rmse','worst_wheel_rmse','pass_count']])
    mt=raw['imu_board_ns']-grid[0]
    loc=grid-grid[0]
    imu=raw['imu']
    true=Rotation.from_quat(imu[:,6:]).as_matrix()
    world=Rotation.from_quat(sim[:,[4,5,6,3]]).as_matrix()
    yaw=lambda r:np.unwrap(np.arctan2(r[:,1,0],r[:,0,0]))
    guess=yaw(world)
    seen=np.interp(loc,mt,yaw(true))
    guess-=guess[0]
    seen-=seen[0]
    check(seen,a['real_angle'])
    check(guess,a['relative_angle'])
    err=np.rad2deg(guess-seen)
    z=sim[:,9]-np.interp(loc,mt,imu[:,5])
    check([rms(err),max(abs(err)),np.median(err[-25:]),rms(z),z.mean()],
          [row[k] for k in ['yaw_rmse_deg','yaw_peak_error_deg','final_error_deg','gyro_z_rmse_rad_s','gyro_z_bias']])
    prior_i=mt.searchsorted(loc+1)-1
    roll=np.rad2deg(np.arccos(np.clip(np.sum(true[prior_i,2]*world[:,2],axis=1),-1,1)))
    gyro=np.linalg.norm(sim[:,7:10]-imu[prior_i,3:6],axis=0)/len(grid)**.5
    check(gyro,row['gyro_xyz_rmse'])
    check([rms(roll),max(roll)],[row['tilt_error_deg'],row['tilt_error_peak_deg']])
    out=dict(group=group,model=i,yaw=rms(err),peak=max(abs(err)),leg=max(errs[~wheel]),wheel=max(errs[wheel]),
             passed=row['pass_count'],gyro_z=rms(z),gyro_causal=gyro[2],samples=len(grid),fired=len(fire))
    for (begin,end),label in zip(edges,('left','right')):
        m=(grid>=begin+1000*ms)&(grid<end-1000*ms)
        out[label]=phase(byphase,(*key,label),m,ref,pred,names,row[label])
    return out


def main(path,current,prior,out):
    src=prior/'跨场原片'
    config=json.loads((current/'plan.json').read_text())
    assert sha(path)==config['input']
    raw=dict(np.load(path))
    sources=[path,*current.glob('*'),src/'sessions.json']
    byaxis=lookup(current/'逐轴.csv','group model joint')
    byphase=lookup(current/'轮速相位.csv','group model direction joint')
    rb=lookup(current/'回读比例.csv','segment joint')
    facts=[]
    for tag in ('A0','B6','C79','C184','D27'):
        p=src/(tag+'.npz')
        sources.append(p)
        assert sha(p)==json.loads((src/'sessions.json').read_text())['cases'][tag]['sha256']
        z=dict(np.load(p))
        lo,hi=int(z['start_ns']),int(z['end_ns'])
        if tag=='A0':
            stand=(np.abs(z['target'][:,np.arange(16)%4!=3,0]-np.tile([0,.8,-1.5],4))<1e-10).all(1)
            lo=z['target_board_ns'][np.where(stand&(z['target_board_ns']<hi))[0][-1]+1]
        facts.extend(torque(z,tag,lo,hi,20*ms,rb))
    for tag,(a,b) in zip(('D_L1','D_R1','D_L2','D_R2'),raw['turn_command_board_ns']):
        facts.extend(torque(raw,tag,a,b,1000*ms,rb))
    assert not rb and len(facts)==36
    print('readback verified',sum(q['n']-q['lag5_same'] for q in facts[-16:]),flush=True)
    runs=json.loads((current/'scores.json').read_text())
    assert len(runs)==32 and {(x['split'],x['model']) for x in runs}=={(a,b) for a in range(2) for b in range(16)}
    summaries=[]
    for row in runs:
        r=trial(raw,current,prior,row,config['grid'][row['model']],byaxis,byphase)
        summaries.append(r)
        print(row['trace'],r['yaw'],r['leg'],r['wheel'],r['passed'],flush=True)
    assert not byaxis and not byphase
    sources.extend(prior/'时序'/f'g{n}_4_10_-1.npz' for n in (1,2))
    out.write_text(json.dumps(dict(sha256={str(p):sha(p) for p in sources},results=summaries,readback=facts),
                              ensure_ascii=False,indent=2,allow_nan=False))

if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
