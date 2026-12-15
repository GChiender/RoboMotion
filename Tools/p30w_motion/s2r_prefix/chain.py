"""Free-run the overlapping D clips as one trial with no reset at D2."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
import sys
from . import run as sim,refresh as fr,score
from .run import DEV,CHECK,base,HERE,MS,sha,load,write,require,phase
from s2r_passage.ground_math import span
from s2r_sweep.clock_review import table

def merge(a,b):
    step=20*MS
    for v in (a,b):
        if len(v)<2 or v.dtype.kind!='i' or not np.all(np.diff(v)==step):raise ValueError('clock')
    start=int(b[0]-a[0])
    n=(start+step//2)//step
    if n<=0 or n>=len(a) or n+len(b)<=len(a) or abs(start-n*step)>1000:raise ValueError('overlap')
    return a[0]+np.arange(n+len(b),dtype=np.int64)*step

def dispatch(job):
    root,out,name,args,p=job
    original=phase.independent
    branch=name.removesuffix('_10')
    sweep=name!=branch
    recording=[]
    def setup(*values):
        r=original(*values)
        views,gaps,offset=sim.install(r,p,branch)
        if sweep:r.targets=fr.Targets(r,offset if branch!='sr9' else np.zeros(4))
        recording.append((r,views,gaps,offset))
        return r
    with patch.object(base,'HERE',HERE),patch.object(phase,'independent',setup):
        z=base.integrate(**args,slot=0,ordinal=0)
    (r,observed,gaps,offset),=recording
    z.update(index=np.flatnonzero(r.fire),observed_q=np.array(observed),gaps=gaps,offset=offset,
             shaped=r.shaped,walk=r.walking,log=np.array(r.log),delay=r.delay)
    if sweep:z['angles']=np.array(r.targets.q)
    path=root/('刷新' if sweep else '试验')
    with np.load(path/f'D1_{branch}.npz') as src:
        for field in ('t','tick','walk','mit','x','shaped','vxy','loads_N','switch'):
            np.testing.assert_array_equal(src[field],z[field][:len(src[field])])
    f=out/(name+'.npz')
    with f.open('xb') as io:np.savez_compressed(io,**z)
    print(name,len(z['t']),len(z['switch']),sha(f)[:12],flush=True)
    return name,sha(f)

def setup():
    (k,raw,a,_),(k2,raw2,b,_)=list(base.read(CHECK))
    require((k,k2)==('D1','D2') and raw2 is raw,'same source')
    args=dict(a,t=merge(a['t'],b['t']))
    n=len(args['t'])-len(b['t'])
    for k in ('params','names'):np.testing.assert_array_equal(a[k],b[k])
    for key,gap in [('send_ns',4),('raw_target_send_ns',4),('raw_imu_send_ns',10),('cmd_t',100)]:
        span(raw[key],args['t'][0],args['t'][-1]+20*MS,gap*MS)
    return raw,args,n,b['t']

def design(root):
    return dict(plan=sha(HERE/'连续计划.md'),source=sha(Path(__file__)),pins=sim.pins(),
                clock=sha(Path(fr.__file__)),base=[sha(root/p/'复核.json') for p in ['试验','刷新']],
                options=score.ALL,origin='D1',reset=False)

def execute(root,out,n):
    raw,args,h,b=setup()
    out.mkdir()
    p=sim.inputs('D1',raw,args)
    write(out/'设计.json',design(root))
    tasks=[(root,out,k,args,p) for k in score.ALL]
    with sim.ProcessPoolExecutor(n) as pool:done=dict(pool.map(dispatch,tasks))
    write(out/'回执.json',dict(hashes=done,plan=sha(out/'设计.json')))

def check(root,src,out):
    out.mkdir()
    raw,args,n,b=setup()
    rec=load(src/'回执.json')
    cfg=design(root)
    cfg['options']=list(cfg['options'])
    require(load(src/'设计.json')==cfg and rec['plan']==sha(src/'设计.json'),'sources')
    rows=[];axes=[];events=[];joins=[]
    for name in score.ALL:
        f=src/(name+'.npz')
        require(sha(f)==rec['hashes'][name],'trace')
        with np.load(f) as arr:z=dict(arr)
        y=score.aligned(raw,z)
        require(len(z['switch'])==4 and len(y['t'])==n+len(b),'continuous')
        if name.endswith('_10'):
            with np.load(src/(name[:-3]+'.npz')) as old:fr.verify(z,old,z['angles'])
        part=root/('刷新' if name.endswith('_10') else '试验')
        oldname=name.removesuffix('_10')
        with np.load(part/f'D2_{oldname}.npz') as fp:
            alt=dict(fp)
        np.testing.assert_array_equal(alt['t'],b)
        np.testing.assert_array_equal(z['t'][n:]+637,b)
        np.testing.assert_array_equal(z['walk'][2*n:],alt['walk'])
        d=score.aligned(raw,alt)
        head=y['yaw'][n]
        gap=np.abs(z['shaped'][2*n:]-alt['shaped'])
        joins.append(dict(branch=name,source='连续/'+f.name,digest=sha(f),start_ns=z['t'][0],
                pivot_ns=z['t'][n],offset_ns=z['t'][n]-b[0],duration_s=(z['t'][-1]-z['t'][0])*1e-9,
                shaped_max=gap.max(),stable_yaw=head,final_yaw=y['yaw'][-1],max_abs_yaw=max(abs(y['yaw'])),
                leg_start=score.old.rms((y['sim'][n]-y['actual'][n])[:12]),
                wheel_start=score.old.rms((y['sim'][n]-y['actual'][n])[12:]),
                raw_disagreement=sum(np.any(d['actual']!=y['actual'][n:],axis=1)),
                changed_target_ids=sum(y['k'][2*n:]!=d['k'])))
        for tag,cut in [('D12',0),('D2_tail',n)]:
            v={k:a[cut*(2 if k in ('ticks','mit','offset','k','near') else 1):] for k,a in y.items()}
            v['yaw']=v['yaw']-v['yaw'][0]
            body,ax=score.by_time(z,v,dict(series=tag,branch=name))
            rows+=body;axes+=ax
        for j,(key,when) in enumerate([*base.labels(raw,'D1').items(),*base.labels(raw,'D2').items()]):
            ev,_=score.old.evaluate(raw,z,key,when,j,dict(series='D12',branch=name))
            events+=ev
    for name,data in [('衔接',joins),('连续窗口',rows),('连续轴',axes),('连续停车',events)]:table(out,name,data)

if __name__=='__main__':
    root=Path(sys.argv[1])
    if sys.argv[2]=='run':execute(root,root/'连续',int(sys.argv[3]))
    else:check(root,root/'连续',Path(sys.argv[3]))
