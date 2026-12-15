"""Per-axis impulse diagnostics and paired closed / recorded-input errors."""
from pathlib import Path
import sys
import numpy as np
from s2r_provenance.drive_score import sensitivity
from . import drive_clock as pulse
from .drive_run import c,old,MODES,locked
from . import drive_replay


def clock(raw,order,z,meta,stored,curves,peaks):
    a=pulse.extract(raw,order,z['start'][0],z['start'][-1]+200*c.MS)
    for k,v in a.items():stored[meta['segment']+'_'+k]=v
    u,y=a['delta'],a['y']
    times=(a['times']-a['edges'][:,None])/c.MS
    g=dict(projection=pulse.response(u,y),partial=pulse.response(u,y,True),
           effort=pulse.response(u,a['effort']),dv=pulse.response(u,a['dv']),
           shift1=pulse.response(np.roll(u,1,axis=0),y),shift5=pulse.response(np.roll(u,5,axis=0),y))
    check=np.linalg.cond(u/np.linalg.norm(u,axis=0))
    for j,axis in enumerate(z['axes']):
        ctx=dict(meta,axis=axis,events=len(times),skipped=len(z['start'])*10-len(times),condition=check)
        row=dict(ctx)
        for name,values in g.items():
            if name=='dv':continue
            k=pulse.peak(values[:,j])
            row.update({name+'_slot':k,name+'_gain':values[:,j].max()})
        best=pulse.peak(g['projection'][:,j])
        for boundary,b in [('before',0),('peak',1)]:
            row[boundary+'_ms']=None if best is None else np.median(times[:,best+b])
        peaks.append(row)
        for k in range(7):
            q=np.percentile(times[:,k:k+2],(5,50,95),axis=0)
            curves.append(dict(ctx,offset=k,prev05=q[0,0],prev50=q[1,0],prev95=q[2,0],
               now05=q[0,1],now50=q[1,1],now95=q[2,1],**{key:v[k,j]for key,v in g.items()}))


def errors(z,raw,order,par,group):
    at=z['start'][:,None]+20*c.MS*np.arange(1,11)
    im=raw['imu'][raw['imu_board_ns'].searchsorted(at,'right')-1]
    fb=raw['state'][raw['state_board_ns'].searchsorted(at,'right')-1]
    np.testing.assert_array_equal(im[:,:,3:6],z['gyro'])
    np.testing.assert_array_equal(fb[:,:,order,:2],z['truth'][:,:,:,:2])
    wheel,leg,gyro=c.base.errors(z,'sim')
    B,S=old.rotations(par,group)
    q=z['sim'][:,:,1:,3:7]
    rotate=c.s.state.speed.rotate
    pred=rotate(q.reshape(-1,4)[:,[1,2,3,0]]).reshape(*q.shape[:-1],3,3)
    pred=S@pred@B
    real=rotate(im[:,:,6:10].reshape(-1,4).astype(float)).reshape(len(q),1,10,3,3)
    d=(pred[...,2,:]*real[...,2,:]).sum(-1)
    cross=np.linalg.norm(np.cross(pred[...,2,:],real[...,2,:]),axis=-1)
    tilt=np.degrees(np.arctan2(cross,d))
    yaw=lambda A:np.arctan2(A[...,1,0],A[...,0,0])
    psi=np.degrees(np.angle(np.exp(1j*(yaw(pred)-yaw(real)))))
    return wheel,leg,gyro,tilt[...,None],psi[...,None]


def summary(groups,stage,kind,prior,records,outcome):
    original=c.read(prior/stage/'指标.csv')
    metrics=[]
    for source,parts in groups.items():
        v=old.metrics([np.concatenate(x) for x in zip(*parts)])
        metrics.append(v)
        for j,model in enumerate(MODES):
            for k,ms in enumerate((20,100,200)):
                if kind=='autonomous' and model in ('full','history'):
                    a,=[r for r in original if r['source']==source and r['model']==model and int(r['ms'])==ms]
                    np.testing.assert_allclose([float(a[label])for label in old.LABELS],v[j,k],rtol=0,atol=1e-10)
                records.append(dict(stage=stage,input=kind,source=source,model=model,ms=ms,
                       **dict(zip(old.LABELS,v[j,k]))))
    arr=np.stack(metrics)
    ratio=arr/arr[:,:1]
    for j,name in enumerate(MODES):
        current=ratio[:,j]
        worst=np.unravel_index(current.argmax(),current.shape)
        a,b,c0=worst
        wheel=current[:,:,0].mean()
        outcome.append(dict(stage=stage,input=kind,model=name,
            **{label:current[:,:,i].mean()-1 for i,label in enumerate(old.LABELS)},
            worst_source=list(groups)[a],worst_ms=(20,100,200)[b],worst_metric=old.LABELS[c0],
            worst=current.max()-1,passes=int(wheel<1 and current.max()<=1.05)))


def run(inputs,base,prior,dest,out):
    c.require(locked(inputs,base,prior)==c.load(dest/'冻结.json'),'version')
    par=c.load(base.parent/'坡度辨识01/冻结.json')['estimate']
    axes=[];paired=[];records=[];outcome=[];curves=[];peaks=[];stored={};bywindow=[];effect=[]
    for stage in ['开发','复验']:
        c.require(c.sha(dest/(stage+'.csv'))==c.load(dest/(stage+'锁定.json'))['digest'],'sealed')
        groups={'autonomous':{},'recorded':{}}
        for i,(row,board)in enumerate(zip(c.read(dest/(stage+'.csv')),c.read(dest/(stage+'回放.csv')),strict=True)):
            tag=row['segment']
            n=row['source']
            c.require(board['segment']==tag and all(c.sha(dest/z['file'])==z['sha256'] for z in (row,board)),'paired')
            raw,b=c.s.state.source(inputs,n)
            with np.load(dest/row['file'])as f,np.load(dest/board['file'])as h:
                z=dict(f)
                np.testing.assert_array_equal(z['start'],h['start'])
                np.testing.assert_array_equal(z['models'],h['models'])
                np.testing.assert_array_equal(z['models'],MODES)
                forced=h['sim']
            order=[list(raw['joint_names']).index(k)for k in z['axes']]
            meta=dict(stage=stage,source=n,segment=tag)
            names=[z['axes'][12:],z['axes'][:12],['gx','gy','gz'],['tilt'],['heading']]
            clock(raw,order,z,meta,stored,curves,peaks)
            for kind in groups:
                if kind=='recorded':z['sim']=forced
                ctx=dict(meta,input=kind)
                values=errors(z,raw,order,par,n[0])
                groups[kind].setdefault(n,[]).append(values)
                for t in (0,4,9):
                    ms=20*(t+1)
                    for key,err,labels in zip(old.LABELS,values,names,strict=True):
                        x=err[:,:,t]
                        rmse=np.mean(x*x,axis=(0,2))**.5
                        arg=dict(ctx,time_ms=ms,metric=key)
                        effect.append(dict(arg,legs=rmse[1]-rmse[0],wheels=rmse[2]-rmse[0],
                            both=rmse[3]-rmse[0],interaction=rmse[3]-rmse[2]-rmse[1]+rmse[0],
                            timing_given_history=rmse[5]-rmse[4]))
                        for j,model in enumerate(MODES):
                            for k,axis in enumerate(labels):
                                axes.append(dict(arg,model=model,axis=axis,rmse=c.RMS(x[:,j,k])))
                            if j:
                                paired.append(dict(arg,model=model,**sensitivity(x[:,[0,j]],20261212+i)))
                        if key==old.LABELS[0]:
                            for j,stamp in enumerate(z['start']):
                                for k,axis in enumerate(labels):
                                    bywindow.append(dict(ctx,time_ms=ms,index=j+1,start_ns=stamp,axis=axis,
                                                   **dict(zip(MODES,x[j,:,k]))))
        for kind,split in groups.items():summary(split,stage,kind,prior,records,outcome)
    if dest!=out:out.mkdir()
    with (out/'输入差分.npz').open('xb')as f:np.savez_compressed(f,**stored)
    for key,rows in [('时序峰值',peaks),('逐拍差分',curves),('逐轴',axes),('分段配对',paired),
                     ('分组误差',records),('相对变化',outcome),('轮速窗',bywindow),('四格对照',effect)]:
        print(key,len(rows))
        c.csv_out(out/(key+'.csv'),rows)
    c.write(out/'统计版本.json',{p.name:c.sha(p) for p in [Path(__file__),Path(pulse.__file__),
             Path(drive_replay.__file__),Path(drive_replay.tape.__file__)]})


if __name__=='__main__':
    *inputs,base,prior,dest,out=map(Path,sys.argv[1:])
    run(tuple(inputs),base,prior,dest,out)
