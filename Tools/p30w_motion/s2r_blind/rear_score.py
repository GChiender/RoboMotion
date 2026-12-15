"""Window score on independent original joint and IMU clocks."""
import numpy as np
from .rear_state import NS,STEP,START,require

import csv
import json
import sys
from pathlib import Path
from .rear_state import FACTORS,HEIGHTS,LABELS,MODES,gains
from .rear_roll import e,checked,OLD,CHECK

def align(t,x):
    """Read (boundary, boundary+20ms] independently from each branch."""
    require(t.ndim==1 and np.all(np.diff(t)>0) and t.size and t[0]>20*NS and t[-1]<=200*NS
            and x.shape==(9,16,41) and np.isfinite(x).all(),'boundary support')
    idx=(t-1)//(20*NS)-1
    delta=t-START[idx]
    j=(delta-1)//STEP
    f=(delta-j*STEP)/STEP
    return ((1-f)*x[idx,:,j].T + f*x[idx,:,j+1].T)

def metrics(data,meas,key,mode,level,reference,windows,scores,samples):
    level_id=HEIGHTS.index(level)
    d=data[mode+'_dense'][:,level_id]
    first=data[mode+'_first']
    normal=data[mode+'_normal'][:,level_id]
    dz=data[mode+'_dz'][:,level_id]
    require(d.shape==(9,16,41,45) and normal.shape==(9,16,40,4),'shape')
    for i,axis in enumerate(LABELS):
        t=meas['state_ns'] if i<4 else meas['imu_ns']
        target=meas['state'][:,12+i,1] if i<4 else meas['imu'][:,i-1]
        col=38+i if i<4 else i+3
        use=t>20*NS
        y=align(t[use],d[:,:,:,col])
        x0=np.interp(t[~use],np.arange(41)*STEP,first[:,col])
        fname=axis+'_foot_joint' if i<4 else axis
        actual=np.sqrt(np.mean((np.r_[x0,y[0]]-target)**2))
        old=reference[key['case'],mode+'_given',fname]
        require(abs(actual-old)<1e-10,'unmodified branch')
        stamp=t[use];truth=target[use]
        which=(stamp-1)//(20*NS)-1
        age=stamp-START[which]
        common=dict(**key,model=mode,height=level,axis=axis)
        for j,clock in enumerate(stamp):
            samples.append(dict(**common,ns=clock,boundary_ms=START[which[j]]//NS,measured=truth[j],
                 **{'m%02d'%k:v for k,v in enumerate(y[:,j])}))
        bands=[('main',20,200,0),('tail',20,200,10),('left_peak',50,80,0),
               ('left_peak_tail',50,80,10),('right_peak_tail',20,40,10)]
        bands+= [('b%d'%l,l,l+20,0) for l in range(20,200,20)]
        for band,lo,hi,warm in bands:
            select=(stamp>lo*NS)&(stamp<=hi*NS)&(age>warm*NS)
            require(select.any(),'empty interval')
            err=y[:,select]-truth[select]
            mse=np.mean(err*err,axis=1)
            phi=gains(mse)
            item=dict(**common,band=band,from_ms=lo,to_ms=hi,age_gt_ms=warm,n=int(select.sum()))
            scores.append(dict(**item,origin_200_rmse=actual,baseline=np.sqrt(mse[0]),legs=np.sqrt(mse[3]),
                body_legs=np.sqrt(mse[7]),wheel=np.sqrt(mse[8]),all_state=np.sqrt(mse[15]),
                **dict(zip(FACTORS[:-1]+('wheel_speed',),phi)),sum_gain=phi.sum()))
            if not band.startswith('b'):continue
            seq=lo//20-1
            for k in range(16):
                peak=np.argmax(abs(err[k]))
                row=dict(**item,mask=k,rmse=np.sqrt(mse[k]),dz_mm=1000*dz[seq,k],
                    obs_at_peak=truth[select][peak],sim_at_peak=y[k,select][peak],peak_ms=stamp[select][peak]/NS,
                    min_measured=truth[select].min(),min_sim=y[k,select].min(),
                    max_measured=truth[select].max(),max_sim=y[k,select].max())
                if i<4:
                    f=normal[seq,k,:,i]
                    load=np.flatnonzero(f>1)
                    row.update(peak_load_N=f.max(),impulse_Ns=f.sum()*.0005,contact_ms=None if not len(load) else lo+load[0]*.5)
                windows.append(row)

def main(folder):
    records=json.loads((folder/'分叉.json').read_text())
    require(records['prior']==CHECK and len(records['jobs'])==8,'source')
    with checked(OLD/'逐轴.csv').open(encoding='utf-8-sig')as f:
        reference={(a['case'],a['mode'],a['axis']):float(a['rmse'])for a in csv.DictReader(f) if a['band']=='all'}
    windows=[];scores=[];samples=[]
    for r in records['jobs']:
        name=r['file']
        require(e.sha(folder/name)==r['digest'],'trace')
        path=OLD/r['group']/(r['case']+'_measured.npz')
        with np.load(folder/name) as z,np.load(checked(path)) as x:
            data=dict(z);meas=dict(x)
        require(data['at']==meas['at'],'trigger')
        np.testing.assert_array_equal(data['start_ns'],START)
        np.testing.assert_array_equal(data['axes'],meas['axes'])
        key=dict(group=r['group'],case=r['case'])
        for model in MODES:
            for level in HEIGHTS:metrics(data,meas,key,model,level,reference,windows,scores,samples)
    print('windows',len(windows),'scores',len(scores),'board samples',len(samples))
    for file,rows in [('分轴归因',scores),('窗口',windows),('板时',samples)]:e.table(folder/(file+'.csv'),rows)
    e.write(folder/'计分.json',dict(windows=len(windows),scores=len(scores),samples=len(samples),
          code=e.sha(Path(__file__)),files={f.name:e.sha(f)for f in sorted(folder.iterdir())if f.suffix in ('.csv','.npz','.json')}))

if __name__=='__main__':main(Path(sys.argv[1]))
