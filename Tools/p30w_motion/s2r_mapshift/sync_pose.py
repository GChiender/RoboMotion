"""Offline attitude consistency on contiguous body rotations. No control."""
import gzip,json,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.spatial.transform import Rotation as R,Slerp
from .sync_math import runs,M
from .sync_inputs import HERE,read,sha,signed,sessions,require
from .sync_run import put,save,code

def residual(rot,pred):
    r,p=rot.as_matrix(),pred.as_matrix()
    a=np.arctan2(r[:,1,0],r[:,0,0])-np.arctan2(p[:,1,0],p[:,0,0])
    return np.degrees(np.arctan2(np.sin(a),np.cos(a))),np.degrees((rot.inv()*pred).magnitude())

def chain(q):
    res=np.empty((len(q)+1,3,3))
    res[0]=np.eye(3)
    for j,v in enumerate(q.as_matrix()):res[j+1]=res[j]@v
    return res

def attitude(times,quat,query):
    if np.max(abs(np.linalg.norm(quat,axis=1)-1))>.01:raise ValueError('invalid attitude')
    return Slerp((times-times[0])/1e9,R.from_quat(quat))((query-times[0])/1e9)

def source(event,meta):
    imu=[]
    for name,digest in sorted(meta['inputs'].items()):
        if not name.endswith('.jsonl.gz'):continue
        f,h=signed(event[0],'raw/'+name)
        require(h==digest,'source')
        with gzip.open(f,'rb') as raw:
            for line in raw:
                if b'"latentos/imu"' not in line:continue
                stamp,val=sessions.decode('imu',bytes.fromhex(json.loads(line)[3]))
                imu.append((stamp,val[3:6],val[6:10]))
    require(len(imu)==meta['imu_records'],'imu count')
    return tuple(map(np.array,zip(*imu)))

def integrated(t,w,query,expected):
    k=t.searchsorted(query)
    t=t[k[0]-1:k[-1]+1];w=w[k[0]-1:k[-1]+1]
    require(t[0]<=query[0]<=query[-1]<=t[-1] and np.all((np.diff(t)>0)&(np.diff(t)<=10*M)),'discontinuity')
    u=np.union1d(t,query)
    steps=np.diff(u)/1e9
    omega=np.stack([np.interp(u-u[0],t-u[0],axis) for axis in w.T],axis=1)
    dv=.5*(omega[:-1]+omega[1:])*steps[:,None]
    k=u.searchsorted(query)
    if expected is not None:
        est=np.diff(np.vstack([np.zeros(3),np.cumsum(dv,axis=0)])[k],axis=0)
        require(np.max(abs(np.degrees(est)-expected))<1e-8,'integral')
    return chain(R.from_rotvec(dv))[k]

def vectors(segment,key):
    return np.array([[float(r[key+axis]) for axis in 'xyz'] for r in segment])

def window(segment,offset,t,w,q):
    info={}
    for cam in ('rear','front'):
        a=np.array([int(r[cam+'_a']) for r in segment])
        b=np.array([int(r[cam+'_b']) for r in segment])
        require((b[:-1]==a[1:]).all(),'non-consecutive')
        x=np.r_[a[0],b]+offset*M
        image=chain(R.from_rotvec(vectors(segment,cam+'_image_'),degrees=True))
        check=None if offset==0 else vectors(segment,cam+('_baseline_' if offset==11 else '_fit_'))
        gyro=integrated(t,w,x,check)
        orientation=attitude(t,q,x)
        for n in (5,10,30,60):
            if len(segment)<n:continue
            d=info.setdefault(n,{})
            d[cam+'_ms']=(x[n:]-x[:-n])/M
            for key,z in [('flow',image),('gyro',gyro)]:
                rot=R.from_matrix(z[:-n].swapaxes(1,2)@z[n:])
                yaw,angle=residual(orientation[n:],orientation[:-n]*rot)
                require(np.max(abs(yaw))<90,'yaw ambiguous')
                d[cam+'_'+key+'_yaw']=yaw
                d[cam+'_'+key+'_3d']=angle
    for n,record in info.items():
        for i in range(len(segment)+1-n):
            items=segment[i:i+n]
            group=items[0]['event']
            strict=all(float(r['skew_ms'])<=10 and not any(int(r[c+'_'+key]) for c in ('front','rear')
                       for key in ('camera_late','gap')) for r in items)
            sig=int(items[0]['signed'])
            pad=all(r['pad'] and float(r['pad'])*sig>.02 for r in items)
            d=dict(event=group,ms=offset,n=n,sign=sig,pad_agree=int(pad) if group.startswith('D') else None,
                   strict=int(strict),rear_seq=int(items[0]['rear_seq']),front_seq=int(items[0]['front_seq']),
                   separate=int(i%n==0))
            for key,val in record.items():d[key]=float(val[i])
            for key in ('flow','gyro'):d[key+'_yaw']=.5*(d['rear_'+key+'_yaw']+d['front_'+key+'_yaw'])
            yield d

def group(rows):
    values=defaultdict(list)
    for r in rows:
        event=r['event']
        partition='D' if event[0]=='D' else 'Cmanual' if event.startswith('C_M') else 'train'
        side='left' if r['sign']>0 else 'right'
        labels=['active',side,event]
        if r['pad_agree']:labels+=['pad_'+side]
        if r['strict']:labels+=['strict']
        for label in labels:
            for independent in range(1+r['separate']):
                values[partition,label,r['ms'],r['n'],independent].append(r)
    for (phase,label,ms,n,separate),items in sorted(values.items()):
        data=dict(phase=phase,label=label,ms=ms,n=n,separate=separate,count=len(items))
        for key in ('flow_yaw','gyro_yaw','rear_flow_yaw','front_flow_yaw','rear_flow_3d','front_flow_3d'):
            x=np.array([r[key] for r in items])
            data[key+'_median_signed']=float(np.median(x))
            for p,name in zip([50,95,100],['median','p95','worst']):
                data[key+'_'+name]=float(np.percentile(abs(x),p))
        x=np.abs([r['flow_yaw'] for r in items])
        data.update(over_06=int(sum(x>.6)),over_3=int(sum(x>3)))
        yield data

def compute(out):
    rows=[];deps={}
    for tag,name in [('C','冻结'),('验证','验证')]:
        f=out/(name+'.json')
        meta=json.loads(f.read_text())
        deps[f.name]=sha(f)
        require(meta['code']==code() and meta['lag_ms']==10,'unexpected lag lock')
        f=out/(tag+'时段.csv')
        require(sha(f)==meta['tables'][f.name],'intervals')
        base=read(f)
        for event,spec in meta['cases'].items():
            raw=source(event,spec)
            chosen=[r for r in base if r['event']==event and r['state']=='ok' and int(r['signed'])]
            ids=[(r['signed'],int(r['rear_seq']),int(r['front_seq'])) for r in chosen]
            for indices in runs(ids):
                if len(indices)<5:continue
                for off in (0,10,11):
                    rows.extend(window([chosen[j] for j in indices],off,*raw))
    files=[out/'姿态窗.csv',out/'姿态汇总.csv']
    save(files[0],rows);save(files[1],list(group(rows)))
    put(out/'姿态核验.json',dict(inputs=deps,source=sha(Path(__file__)),plan=sha(HERE/'pose_plan.md'),
      outputs={f.name:sha(f) for f in files},windows=len(rows),code='SO3 body, XYZW, SLERP, degrees'))
    print('attitude checks',len(rows))
if __name__=='__main__':compute(Path(sys.argv[1]))
