"""Conditional board-timestamp reconstruction with no changes to the measured records."""
import json,sys,itertools,gzip
from pathlib import Path
import numpy as np
from s2r_clock import edge as e
from s2r_contactfit import brake as b
from .time_frames import residual,pick,common,interval,unique,need
MS=e.MS
HERE=Path(__file__).resolve()
PLAN=HERE.parents[3]/'unit_tests/task_p30w_s2r_recovery/timing/plan.md'
KEYS=('small','pre','D1L','D1R','D2L','D2R')
C=dict(CL2='原地左转60度_002',CR1='原地右转60度_001',CL3='原地左转60度_003',CR2='原地右转60度_002')
TRAIN=('D1L','D1R','CL2','CR1')
REVIEW=('D2L','D2R','CL3','CR2')

def load(path,d):
    with np.load(path,allow_pickle=False) as z:
        need(list(z['joint_names'])==e.AXES and list(z['target_fields'])==e.TARGET,'schema')
        if d:
            need(e.sha(path)==b.prior.RAW and list(z['state_fields'])==e.STATE,'D')
            raw={k:z[k] for k in z.files if k.startswith(('imu','state','target','cmd'))}
        else:
            p=json.loads(path.with_suffix('.json').read_text())
            need(p['native_sha256']==e.sha(path) and p['trial']['device']=='P30W-C0-HW0D3'
                 and p['trial']['execution_status']=='aborted' and p['session']=='C','C')
            raw=dict(state=np.stack([z[k] for k in ('q','dq','tau',*e.STATE[3:])],axis=2),
                     imu=z['raw_imu'],target=z['raw_target'])
            for k,tag in [('imu','raw_imu_'),('target','raw_target_'),('state','')]:
                raw[k+'_board_ns']=z[tag+'send_ns']
                raw[k+'_host_mono_ns']=z[tag+'mono_ns']
            seq=path.parents[3]/'自动补录'/path.stem/'data/arbitrated_se2.jsonl.gz'
            with gzip.open(seq)as f:data=list(map(json.loads,f))
            raw['cmd_board_ns']=np.array([a['send_time_ns']for a in data])
            raw['cmd']=np.array([[a[c] for c in ('x','y','yaw')]for a in data])
            raw['path']=seq
    for k in ('state','target','imu','cmd'):
        t=raw[k+'_board_ns']
        need(t.dtype.kind=='i' and np.all(np.diff(t)>0) and np.isfinite(raw[k]).all(),'timing')
    return raw

def events(main,old):
    order=np.array([e.AXES.index(v)for v in b.prior.Driver('zero').walk.names])
    paths=[(KEYS,main)]+[((k,),old/(tag+'.npz')) for k,tag in C.items()]
    for keys,path in paths:
        r=load(path,keys==KEYS)
        ix=b.triggers(r['target_board_ns'],r['target'])
        for k,j in zip(keys,ix,strict=True):
            yield k,r,j,order,path

def ids(r,j):
    t=r['target_board_ns']
    u=r['target']
    i=j+np.arange(10)*10
    need(np.all(u[i,3::4,4]==5) and np.all(abs((t[i]-t[j])-np.arange(10)*20*MS)<MS),'stand schedule')
    a,bx=t[j]-120*MS,t[j]+210*MS
    for tag,bound in [('imu',10),('target',4),('state',4)]:
        x=r[tag+'_board_ns']
        l,h=x.searchsorted([a,bx])
        need(l>0 and h<len(x) and np.diff(x[l-1:h+1]).max()<=bound*MS,'gap '+tag)
        if tag=='state':
            need(np.all(r[tag][l-1:h+1,:,5]==4096) and not r[tag][l-1:h+1,:,6].any(),'joint fault')
    return i

def action(driver,im,x,speed):
    q=im[[9,6,7,8]];q/=np.linalg.norm(q)
    return driver.action(False,im[3:6],b.gravity(q),x[:,0],x[:,1],speed)

def match(k,r,j,order,profile):
    t=r['target_board_ns']
    ix=ids(r,j)
    it,jt=r['imu_board_ns'],r['state_board_ns']
    ref=r['target'][ix][:,order,:6]
    trials=[];taps=[]
    for si,sj in itertools.product(range(3),repeat=2):
        driver=b.Feed(b.prior.Driver('zero'),'limited')
        errors=[]
        for p,h in enumerate(ix):
            at=t[h]
            u,v=pick(it,at,0)-si,pick(jt,at,0)-sj
            pred=action(driver,r['imu'][u],r['state'][v,order],profile[p])
            loss=np.max(abs(pred[:12,0]-ref[p,:12,0]))
            packet=abs(pred-ref[p])
            entry=dict(case=k,tick=p,stamp_ns=at,imu_skip=si,state_skip=sj,
                  imu_index=u,state_index=v,imu_age_ns=at-it[u],state_age_ns=at-jt[v],
                  imu_host_age_ns=r['target_host_mono_ns'][h]-r['imu_host_mono_ns'][u],
                  state_host_age_ns=r['target_host_mono_ns'][h]-r['state_host_mono_ns'][v],
                  x=profile[p,0],y=profile[p,1],yaw=profile[p,2],leg_max=loss,packet_hits=int(np.all(packet<=np.array([1e-6,1e-5,1e-8,1e-8,1e-8,1e-8]))))
            both=common([interval(it,at,u),interval(jt,at,v)])
            entry.update(low_ns=both[0] if both else None,high_ns=both[1] if both else None)
            taps.append(entry)
            errors.append(loss)
        trials.append(dict(case=k,imu_skip=si,state_skip=sj,peak=max(errors),hits=sum(v<=1.e-6 for v in errors),first=errors[0]))
    return trials,taps

def candidate(rows,field):
    by={k:[r for r in rows if r['case']==k]for k in (*TRAIN,*REVIEW,'small','pre')}
    result={}
    for k,group in by.items():
        i=unique([r[field] for r in group])
        result[k]=None if i is None else (group[i]['imu_skip'],group[i]['state_skip'])
    return result

def run(main,old,out,mode):
    out.mkdir()
    data=[];taps=[];src={}
    for k,r,j,order,path in events(main,old):
        if 'path' in r:src[str(r['path'])]=e.sha(r['path'])
        if mode=='release':
            t=r['target_board_ns']
            grid=t[j%5:j:5]
            gaps=np.flatnonzero(abs(np.diff(grid)-10*MS)>=MS)
            if len(gaps):grid=grid[gaps[-1]+1:]
            speed=residual(grid,r['cmd_board_ns'],r['cmd'],t[j])
            print(k,len(grid),speed[0],flush=True)
        else:speed=np.zeros((10,3))
        cases,t=match(k,r,j,order,speed)
        data.extend(cases)
        taps.extend(t)
        src[str(path)]=e.sha(path)
    e.table(out/'候选.csv',data)
    e.table(out/'选帧.csv',taps)
    result={}
    for field in ['first','peak']:
        winner=candidate(data,field)
        summary=[]
        for k,pair in winner.items():
            records=[r for r in taps if k==r['case'] and pair==(r['imu_skip'],r['state_skip']) and (field=='peak' or not r['tick'])]
            span=common([(r['low_ns'],r['high_ns'])for r in records if r['low_ns'] is not None])
            if any(r['low_ns'] is None for r in records):span=None
            summary.append(dict(case=k,field=field,pair=pair,interval=span,full_packets=sum(r['packet_hits']for r in records)))
        used=[v['interval'] for v in summary if v['case']in TRAIN]
        train=common(used) if all(used) else None
        result[field]=dict(selection=summary,train=train)
        print(field,train)
        for v in summary:print(v)
    result.update(inputs=src,onnx=b.prior.HASHES,plan=e.sha(PLAN))
    e.write(out/'辨认.json',result)
if __name__=='__main__':run(*map(Path,sys.argv[1:4]),sys.argv[4])
