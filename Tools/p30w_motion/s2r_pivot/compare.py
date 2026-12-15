"""Score all fixed MIT tape branches on a common board clock, with no lag fitting."""
import csv,sys
from pathlib import Path
import numpy as np
from s2r_prefix import turns,score
from s2r_sweep.clock_review import table
from .context import HERE,load
from .free import DEV,CHECK,MS,STEP,ARMS,require,sha,source,EVENTS
from . import fork,groups

def match(clock,query,limit):
    i=clock.searchsorted(query,'right')-1
    require(i.min()>=0 and (query-clock[i]).max()<=limit,'missing sample')
    return i

def impulse(samples):
    force,moment,energy=samples.sum(axis=0)
    return dict(vertical=force*5e-4,moment=moment*5e-4,
                slip=np.sqrt(energy/force) if force>0 else None)

def matrix(root):
    cf=root/'替换'
    gf=root/'分轴'
    p=load(gf/'设计.json')
    require(load(cf/'配置.json')['source']==fork.pins() and p['code']==sha(Path(groups.__file__))
            and p['plan']==sha(HERE/'分轴计划.md') and p['base']==sha(cf/'D.json'),'sources')
    def read(name):
        with (gf/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
    a=read('组合')
    b=read('贡献')
    require((len(a),len(b))==(512,240),'cardinality')
    result={}
    for e in EVENTS:
        for lead in (0,100):
            def select(rows):
                return [r for r in rows if r['event']==e and int(r['lead'])==lead]
            c=select(a)
            require([int(z['mask']) for z in c]==list(range(32)),'combinations')
            for stage in ('first','last','total'):
                values=np.array([float(r[stage]) for r in c])
                r=[s for s in select(b) if s['stage']==stage]
                require([s['axes'] for s in r]==list(groups.NAMES),'groups')
                np.testing.assert_allclose(groups.contribution(values),[float(s['contribution']) for s in r],atol=1e-12,rtol=0)
                if stage=='total':result[e,lead]=values
    return result

def rms(x):
    return np.sqrt(np.mean(np.square(x)))

def evaluate(raw,z,info,out,axes,wheels,ref):
    t=z['t']
    at=int(z['at'])
    e=info['event']
    p=z['axes']
    jt,it=raw['send_ns'],raw['raw_imu_send_ns']
    order=[list(raw['joint_names']).index(k) for k in p]
    sel=np.where((t>=at)&(t<at+400*MS))[0]
    require(len(sel)==800 and np.all(np.diff(t)==STEP),'cadence')
    jt_i=match(jt,t[sel],4*MS)
    it_i=match(it,t[sel],10*MS)
    q=raw['pose'][jt_i][:,order]
    imu=raw['raw_imu'][it_i]
    cuts=at+np.array([0,100,400])*MS
    ic=slice(it.searchsorted(at)-1,it.searchsorted(cuts[-1])+1)
    truth=turns.angles(it[ic],raw['raw_imu'][ic,6:10],cuts)
    require(list(zip(z['arm'],z['lead']))==fork.SWAPS,'branches')
    for j,(kind,lead) in enumerate(fork.SWAPS):
        x=z['x'][j]
        quat=x[:,[4,5,6,3]]
        pred=turns.angles(t,quat,cuts)
        if info['branch']=='full' and lead<=100:
            for delay in ([0,100] if kind=='free' else [lead]):
                mask={'free':0,'wheels':16,'legs':15,'all':31}[kind]
                require(abs(pred.sum()-ref[e,delay][mask])<1e-10,'swap mismatch')
        v=x[sel]
        torque=z['tau'][j,sel]
        delta=np.c_[v[:,10:22],v[:,38:42]]-q
        force=z['contact'][j,sel]
        residual=np.diff(z['momentum'][j])[0]-z['contact'][j,:,:,1].sum()*5e-4
        require(abs(residual)<.001,'angular momentum')
        tags=dict(event=e,branch=info['branch'],kind=kind,lead=lead)
        for a,name in enumerate(p):
            axes.append(dict(**tags,axis=name,unit='rad' if a<12 else 'rad/s',rmse=rms(delta[:,a]),
                   bias=delta[:,a].mean(),peak=max(abs(delta[:,a])),torque_rms=rms(torque[:,a]),
                   torque_max=max(abs(torque[:,a]))))
        for a,name in enumerate(p[12:]):
            wheels.append(dict(**tags,axis=name,**impulse(force[:,a])))
        err=pred.sum()-truth.sum()
        out.append(dict(**info,kind=kind,lead=lead,at_ns=at,measured=truth.sum(),predicted=pred.sum(),
                   error=err,abs_error=abs(err),measured100=truth[0],first100=pred[0],post300=pred[1],
                   leg=rms(delta[:,:12]),wheel=rms(delta[:,12:]),gyro=rms(v[:,7:10]-imu[:,3:6]),
                   tilt=rms(score.old.inclination(imu[:,6:10],quat[sel])),actuator=rms(torque),
                   front=force[:,:2,0].sum()*5e-4,rear=force[:,2:,0].sum()*5e-4,
                   momentum_error=residual,**impulse(force.sum(1))))

def main(root,dest):
    ref=matrix(root)
    out=[];axes=[];wheels=[]
    path=root/'替换'
    for keys,part,prev in [(DEV,'C','配置'),(CHECK,'D','C')]:
        meta=load(path/(part+'.json'))
        require(meta['previous']==sha(path/(prev+'.json')) and len(meta['files'])==8,'order')
        for key,raw,args,events in source(keys):
            for branch in ARMS:
                for event,at in events.items():
                    f=path/(event+'_'+branch+'.npz')
                    h=sha(f)
                    require(meta['files'][f.name]==h,'bad tape')
                    info=dict(event=event,branch=branch,source='替换/'+f.name,digest=h)
                    with np.load(f) as z:
                        require(z['at']==at and list(z['axes'])==list(args['names']),'alignment')
                        evaluate(raw,dict(z),info,out,axes,wheels,ref)
    require((len(out),len(axes),len(wheels))==(160,2560,640),'outputs')
    dest.mkdir()
    for name,rows in [('窗口',out),('逐轴',axes),('冲量',wheels)]:table(dest,name,rows)
    print('branches',len(out),'max angular residual',max(abs(r['momentum_error']) for r in out))

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
