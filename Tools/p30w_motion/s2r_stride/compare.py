"""Score the unchanged clock, never aligning phases or resetting the state between D turns."""
import sys
from pathlib import Path
import numpy as np
from s2r_prefix import score,turns
from s2r_response import cycle_math as cm
from .stride import (W,DEV,CHECK,free,LEADS,GRID,load,sha,table,MS,require,selection,pins)

def rms(x):return float(np.sqrt(np.mean(x*x)))

def entry(raw,z,length):
    t=z['frame'][:length+1]
    j=raw['send_ns'].searchsorted(t,'right')-1
    i=raw['raw_imu_send_ns'].searchsorted(t,'right')-1
    m=raw['raw_target_send_ns'].searchsorted(t,'right')-1
    require(max(t-raw['send_ns'][j])<=4*MS and max(t-raw['raw_imu_send_ns'][i])<=10*MS
            and max(t-raw['raw_target_send_ns'][m])<=4*MS,'entry clock')
    q=[list(raw['joint_names']).index(n) for n in z['axes']]
    x=W.in_sensor(z['body'][:length+1],z['rotation'])
    v=np.c_[x[:,10:22],x[:,38:42]]-raw['pose'][j][:,q]
    w=x[:,7:10]-raw['raw_imu'][i,3:6]
    a=z['shaped'][:length]
    observed=raw['raw_target'][m,3,4]==3
    expected=z['walk'][:length+1]
    tedge=np.flatnonzero(np.diff(expected))+1
    medge=np.flatnonzero(np.diff(observed))+1
    require(len(tedge)==len(medge)==2 and not expected[0],'entry edges')
    return dict(count=length,x_min=a[:,0].min(),x_max=a[:,0].max(),y_peak=abs(a[:,1]).max(),
          leg=rms(v[1:,:12]),wheel=rms(v[1:,12:]),gyro=rms(w[1:]),
          cut_leg=rms(v[-1,:12]),cut_wheel=rms(v[-1,12:]),cut_gyro=rms(w[-1]),
          start_frame=int(tedge[0]),stop_frame=int(tedge[1]),measured_start_frame=int(medge[0]),
          measured_stop_frame=int(medge[1]),walk_ticks=int(expected.sum()))

def measure(folder,keys,hashes):
    rows=[];axis=[];stops=[];lead_rows=[];freq=[];phase_rows=[]
    for k,raw,a,ev in free.source(keys):
        it=raw['raw_imu_send_ns']
        if keys==CHECK:bounds,tags=turns.segments(raw,a)
        for lead in (LEADS if keys==CHECK else [0]):
            for trial,(model,h) in enumerate(GRID):
                path=folder/f'{k}_{lead}_{trial:02d}.npz'
                digest=sha(path)
                require(hashes[path.name]==digest,'record')
                with np.load(path) as fp:z=dict(fp)
                np.testing.assert_array_equal(z['t'],a['t'])
                np.testing.assert_array_equal(z['axes'],a['names'])
                np.testing.assert_array_equal(z['frame'][lead//10::2][:len(a['t'])],a['t'])
                if trial in (0,7) and not lead:
                    old=free.original(k,'full') if trial==0 else None
                    if old:
                        for f in ('t','x','tick','mit'):np.testing.assert_array_equal(old[f],z[f])
                tag=dict(series=k,lead=lead,trial=trial,model=model,observe=h)
                y=score.aligned(raw,z)
                windows,axes=score.by_time(z,y,tag)
                total,=[r for r in windows if r['window']=='total']
                axis.extend(r for r in axes if r['window']=='total')
                if lead:lead_rows.append(dict(**tag,**entry(raw,z,lead//10)))
                errors=[]
                for name,at in ev.items():
                    edges=at+np.array([0,400])*MS
                    use=slice(it.searchsorted(at)-1,it.searchsorted(edges[-1])+1)
                    real=turns.angles(it[use],raw['raw_imu'][use,6:10],edges)[0]
                    sim=turns.angles(z['t'],z['x'][:,[4,5,6,3]],edges)[0]
                    errors.append(abs(sim-real))
                    stops.append(dict(**tag,event=name,real=real,sim=sim,error=sim-real,abs_error=abs(sim-real)))
                rows.append(dict(**total,stop=np.mean(errors),worst_stop=max(errors),source='连续/'+path.name,digest=digest))
                if keys!=CHECK:continue
                for j,(event,stage) in enumerate(tags):
                    if stage!='active':continue
                    lo,hi=bounds[j:j+2]+np.array([1500,-1500])*MS
                    use=(y['t']>=lo)&(y['t']<hi)
                    for label,idx in [('leg',slice(12)),('wheel',slice(12,16))]:
                        real=y['actual'][use,idx];sim=y['sim'][use,idx]
                        f0=cm.peak(real);f1=cm.peak(sim)
                        drift=cm.drift(real,sim,f0)
                        parts=cm.split(real,sim).mean(axis=1)
                        freq.append(dict(**tag,event=event,signal=label,n=len(real),begin_ns=lo,end_ns=hi,
                              real_hz=f0,sim_hz=f1,delta_hz=f1-f0,rmse=rms(sim-real),
                              phase_mse=parts[7],amp_mse=parts[6],**(drift or {})))
    return rows,axis,stops,lead_rows,freq

def execute(folder,out):
    config=load(folder/'设计.json')
    receipt=load(folder/'回执.json')
    freeze=load(folder/'冻结.json')
    require(config['inputs']==pins() and freeze['plan']==sha(folder/'设计.json') and
            freeze['scores']==sha(folder/'选择.csv') and receipt['frozen']==sha(folder/'冻结.json')
            and receipt['stance']==sha(folder/'静立.csv') and receipt['leads']==sha(folder/'起点.csv'),'seal')
    hashes=receipt['files']
    require(len(hashes)==112 and all(hashes[k]==v for k,v in freeze['development'].items()),'freeze')
    c=measure(folder,DEV,hashes)
    choice,ranking=selection(c[0])
    require(choice==freeze['choice'],'chosen on C')
    d=measure(folder,CHECK,hashes)
    out.mkdir()
    for tag,left,right in zip(('整段','逐轴','停车','平移','频差'),c,d):
        table(out,tag,left+right)
    print('Scored',choice,[len(a)+len(b) for a,b in zip(c,d)])

if __name__=='__main__':execute(*map(Path,sys.argv[1:]))
