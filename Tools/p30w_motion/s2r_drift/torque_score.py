"""Paired endpoint comparisons with distinct autonomous and recorded-input evidence."""
from pathlib import Path
import sys
import numpy as np
from collections import defaultdict
from .torque_run import load,sha,read,csv_out,write,require,errors,NAMES,RMS,MS,STEP,series,I
from s2r_dispatch.initial import block_weights

def pair(xs):
    names=['v','position','gyro']
    return {k:RMS(q)for k,q in zip(names,xs)}

def loaded(x,n,specs,err):
    for j,m in enumerate(NAMES):
        force=x['normal'][:,j]
        for split,q in [('real',x['support']),('sim_fit1',np.where(x['normal'][:,0]<1,-1,np.where(x['normal'][:,0]>=85,1,0)))]:
            for p in [-1,0,1,2]:
                z=q==p
                if not z.any():continue
                yield dict(source=n,proxy=split,level=p,model=m,count=int(z.sum()),
                    v=RMS(err[0][:,j][z]),conditional=RMS(err[1][:,j][z]),normal_mean=force[z].mean(),
                    unloaded_count=int(sum(force[z]<1)),high_count=int(sum(force[z]>=85)),
                    power_scale=specs[j,0])

def readback(raw,z,spec):
    u=raw['state_board_ns']
    v=raw['state']
    k=[list(raw['joint_names']).index(name) for name in z['axes'][12:]]
    phys=[];reported=[]
    for i,a in enumerate(z['start']):
        sl=slice(*u.searchsorted([a,a+20*MS]))
        slot=(u[sl]-a)//STEP
        phys.append(z['torque'][i][:,slot])
        reported.append(v[sl][:,k,2])
    torque=np.concatenate(phys,axis=1)
    y=np.concatenate(reported)
    return np.stack([torque-y,.5*torque-y,.5*torque/spec[:,0,None,None]-y],3).transpose(1,0,2,3)

def run(inputs,out):
    lock=load(out/'冻结.json')
    specs=np.array([lock['parameters'][m] for m in NAMES])
    summary=[];by_axis=[];supports=[];direction=[];detail=[];readings=[]
    for stage in ['开发','复验']:
        data=defaultdict(list)
        for r in read(out/stage/'轨迹.csv'):
            n=r['source']
            path=out/stage/r['file']
            require(sha(path)==r['sha256'],'hash')
            with np.load(path)as f:x=dict(f)
            np.testing.assert_array_equal(x['params'],specs)
            require((x['cutoff']<x['start'][:,None]).all(),'leak')
            raw=series(inputs,n,int(n.startswith('D') and r['segment'].endswith('R')))[0]
            a=readback(raw,x,specs)
            data[n].append((x,a))
            for j,m in enumerate(NAMES):
                for k in [0,4,9]:
                    for name in ('sim','replay'):
                        wheel=x[name][:,j,k+1,38:42]-x['truth'][:,k,12:,1]
                        direction.append(dict(segment=r['segment'],model=m,run=name,ms=20*(k+1),rmse=RMS(wheel)))
            for j,at in enumerate(x['start']):
                for i,label in enumerate(x['axes'][12:]):
                    measured=x['truth'][j,0,12+i,1]
                    detail.append(dict(segment=r['segment'],start=at,axis=label,proxy=x['support'][j,i],
                       simulated_N=x['normal'][j,0,i],measured=measured,
                       **{m:x['sim'][j,k,1,38+i] for k,m in enumerate(NAMES)}))
        for n,parts in data.items():
            z={k:np.concatenate([x[k]for x,_ in parts])for k in ('sim','replay','truth','gyro','normal','support','torque')}
            report=np.concatenate([a for _,a in parts])
            w=block_weights([len(x['start'])for x,_ in parts])/len(z['sim'])
            for j,m in enumerate(NAMES):
                readings.append(dict(source=n,model=m,n=report[:,j,:4,0].size,
                     direct=RMS(report[:,j,:4,0]),half=RMS(report[:,j,:4,1]),scale_adjusted=RMS(report[:,j,:4,2]),
                     peak_motor=abs(z['torque'][:,j]).max(),peak_demand=abs(z['torque'][:,j]).max()/specs[j,0]))
            first=[]
            for name in ('sim','replay'):
                err=errors(z,name)
                first.append(err[0][:,:,0])
                for k in [0,1,4,9]:
                    e=err[0][:,:,k]
                    bywindow=np.mean(e**2,axis=2)
                    for j,m in enumerate(NAMES):
                        meta=dict(stage=stage,source=n,model=m,run=name,ms=20*(k+1),windows=len(e))
                        old,new=bywindow[:,0],bywindow[:,j]
                        lo,hi=np.percentile((w@old)**.5-(w@new)**.5,[2.5,97.5])
                        metrics=pair([v[:,j,k]for v in err])
                        summary.append(dict(**meta,**metrics,gain=old.mean()**.5-new.mean()**.5,lo=lo,hi=hi,
                            passes=int(sum(np.mean(e[:,j]**2,axis=0)**.5<=.15))))
                        for i,key in enumerate(parts[0][0]['axes'][12:]):
                            a=e[:,j,i]
                            by_axis.append(dict(**meta,axis=key,rmse=RMS(a),bias=a.mean(),passed=int(RMS(a)<=.15)))
            supports.extend(loaded(z,n,specs,first))
    tables=dict(分组=summary,分轮=by_axis,分载=supports,方向=direction,首拍=detail,力矩尺度=readings)
    for k,v in tables.items():csv_out(out/(k+'.csv'),v)
    write(out/'统计.json',dict(script=sha(Path(__file__)),counts={k:len(v)for k,v in tables.items()},reps=2000,block=5))

if __name__=='__main__':
    *args,out=map(Path,sys.argv[1:])
    run(tuple(args),out)
