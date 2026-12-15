"""Unchanged commands and ground truth for autonomous and initialized counterfactuals."""
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from . import asym as a, autonomous as au
from .state_score import (measure,compare,source,p,require,write,load,read,sha,csv_out,MS,yaw)
from .state_eval import metrics,score,ranges,PREFIX


def ablations(v):
    variants=dict(sr9=a.ROOT,full=tuple(v),common=tuple(x if i%2==0 else 0. for i,x in enumerate(v)),
                  mirror=tuple(x if i%2==0 else -x for i,x in enumerate(v)))
    for k,j in zip(['loss','hip','drag'],[0,2,4]):
        variants[k]=(*a.ROOT[:j],*v[j:j+2],*a.ROOT[j+2:])
    return variants


def increment(t,y,start,end):
    require(t[0]<=start<end<=t[-1] and np.all(np.diff(t)>0),'coverage')
    vals=np.interp([int(start)-int(t[0]),int(end)-int(t[0])],t-t[0],y)
    return float(vals[1]-vals[0])


def mechanics(m,v):
    names=p.contact.NAMES
    for k,nm in enumerate(names):
        if nm.endswith('foot_joint'):j=4;arr=m.dof_damping
        elif nm.endswith('hip_joint'):j=2;arr=m.dof_armature
        else:j=0;arr=m.dof_frictionloss
        val=v[j]+(v[j+1] if nm[:2].endswith('L') else -v[j+1])
        arr[m.joint(nm).dofadr[0]]=val
    a.mj.mj_setConst(m,a.mj.MjData(m))


def autonomous(inputs,n,model,v,mode):
    t,u,y,guard,origin,_,_,_,_,_=au.source(inputs,n)
    old=au.transfer.set_spin
    def install(m,params):
        old(m,params)
        mechanics(m,v)
    with patch.object(au.transfer,'set_spin',install):
        z=au.trajectory(t,u,y['board'],origin,mode,0,guard)
    k=len(z['board'])
    return z['sim'],z['mit'][-2*k:-2]


def run_one(job):
    inputs,n,out,v=job
    raw,b=source(inputs,n)
    rows=[];axes=[];files=[];cross=[]
    def add(name,i,sim,mit,tag,age,model,segment=None,keep=True):
        t=b['board'][i:i+len(sim)]
        header=dict(source=n,tag=tag,age=age,model=model,segment=segment or n)
        if keep:
            with (out/name).open('xb') as f:
                np.savez_compressed(f,board=t,sim=sim,mit=mit,axis_names=b['axis_names'],order=b['order'])
            files.append(dict(**header,file=name,sha256=sha(out/name),input=b['proof']))
        quality=metrics(b,raw,i,sim,mit)
        if tag=='prefix':
            j=int(segment.endswith('R') and n.startswith('D'))
            stop=b['edges'][j+1,0] if j+1<len(b['edges']) else b['board'][-1]+1
            intervals=ranges(b['board'],i,b['edges'][j],stop)
            intervals={k:v for k,v in intervals.items() if k in ('200','1000','3000','long','release','all')}
        else:
            intervals={'all':(1,len(t)-1)}
            for j,edge in enumerate(b['edges']):
                left,right=t.searchsorted([edge[0]+1000*MS,edge[1]-1000*MS])
                intervals['steady_'+str(j)]=(left,right-1)
        for label,(start,end) in intervals.items():
            if end>=len(sim):continue
            if tag!='prefix' and label=='all':
                en=np.mean(quality[0][0]**2,axis=0)**.5
                rates=np.mean(quality[0][1]**2,axis=0)**.5
                rms=lambda x:float(np.mean(x*x)**.5)
                m=dict(samples=len(sim),leg=rms(quality[0][0][:,p.LEGS]),wheel=rms(quality[0][0][:,p.WHEELS]),
                     yaw=rms(quality[0][2]),end=quality[0][2][-1],gyro=rms(quality[0][1]),gx=rates[0],gy=rates[1],gz=rates[2],
                     tilt=rms(quality[0][3]),peak=max(quality[0][3]),leg_max=max(en[p.LEGS]),wheel_max=max(en[p.WHEELS]),
                     axes=int(sum(en<=p.LIMIT)),pose_ok=int(rms(quality[0][3])<=1 and max(quality[0][3])<=3 and max(rates)<=.05),
                     stable=int(quality[0][-1].all()),mit_leg=rms(quality[1]),mit_wheel=rms(quality[2]))
                start=0
            else:m,en=score(quality,(start,end))
            item=dict(**header,horizon=label,first_ns=t[start],last_ns=t[end])
            freq=ref=None
            if label=='long' or label.startswith('steady'):
                ref=p.frequency(b['actual'][i+start:i+end+1,p.WHEELS])
                freq=p.frequency(p.project(sim,b['order'])[start:end+1,p.WHEELS])
            rows.append(dict(**item,actual_hz=ref,sim_hz=freq,**m))
            if keep:
                for nm,e,lim in zip(raw['joint_names'],en,p.LIMIT,strict=True):
                    axes.append(dict(**item,joint=nm,error=e,limit=lim,passed=int(e<=lim)))
        if n.startswith('D') and tag!='prefix':
            angle=np.degrees(yaw(sim[:,[4,5,6,3]]))
            for rec in read(out/'视点.csv'):
                if n!='D'+str((int(rec['event'])+1)//2):continue
                start,end=int(rec['start_ns']),int(rec['return_ns'])
                if start<t[0] or end>t[-1]:continue
                est=increment(t,angle,start,end)
                cross.append(dict(**header,event=rec['event'],turns=rec['turns'],i=rec['i'],start=start,end=end,
                              measured=float(rec['degree']),sim=est,error=est-float(rec['degree'])))
    for k,u in ablations(v).items():
        require(a.domain(u),'outside grid')
        if k in ('sr9','full'):
            for mode in ('reset','recent'):
                sim,mit=autonomous(inputs,n,k,u,mode)
                if k=='sr9' and mode=='reset':
                    np.testing.assert_array_equal(sim,b['sim'])
                    np.testing.assert_array_equal(mit,b['sim_mit'][:-2])
                add(f'{n}_{k}_{mode}.npz',0,sim,mit,mode,0,k)
        for j in range(len(b['edges'])):
            seg=n+'LR'[j] if n.startswith('D') else n
            for ms in (PREFIX if k=='full' and n.startswith('D') else (1000,2000,3000) if k=='full' else (2000,)):
                i,(sim,mit,_,_)=a.conditioned(inputs,n,j,u,ms,'all' if ms==2000 else 'long')
                if k=='sr9':
                    with np.load(out.parent/'复验'/(seg+'_tuned.npz')) as z:
                        np.testing.assert_array_equal(sim,z['sim'])
                        np.testing.assert_array_equal(mit,z['sim_mit'])
                add(f'{seg}_{k}_seed.npz',i,sim,mit,'prefix',ms,k,seg,keep=ms==2000)
    print(n,len(rows),len(files),len(cross),flush=True)
    return rows,axes,files,cross


def run(inputs,base,vision):
    fit=base/'双向拟合'
    f=load(fit/'frozen.json')
    require(f['trace']==sha(fit/'搜索.csv') and f['design']==sha(fit/'design.json') and
             sha(Path(a.__file__))==load(fit/'design.json')['code'],'frozen fit')
    out=base/'双向复验'
    out.mkdir()
    loop=vision/'双路回环.csv'
    data=read(loop)
    require(len(data)==96,'visual coverage')
    csv_out(out/'视点.csv',data)
    write(out/'design.json',dict(code=sha(Path(__file__)),auto=sha(Path(au.__file__)),vision=sha(loop),
              fit=sha(fit/'frozen.json'),models=ablations(f['best']),prefix=PREFIX))
    with ProcessPoolExecutor(max_workers=5) as pool:
        result=list(pool.map(run_one,[(inputs,n,out,f['best']) for n in p.TRAIN+p.TEST]))
    for j,k in enumerate(['对照.csv','分轴.csv','文件.json','视觉核验.csv']):
        rows=[r for d in result for r in d[j]]
        (write if j==2 else csv_out)(out/k,rows)
        print(k,len(rows))


if __name__=='__main__':
    *inputs,base,vision=map(Path,sys.argv[1:])
    run(tuple(inputs),base,vision)
