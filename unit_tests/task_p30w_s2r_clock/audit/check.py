"""Independent board-clock and saved trajectory audit. No simulator imports."""
from pathlib import Path
import hashlib,sys,csv,gzip,json
import numpy as np
from scipy.spatial.transform import Rotation

root,d,index,c,logs=map(Path,sys.argv[1:])
if not __debug__: raise RuntimeError('Assertions must be enabled')
print('audit',root.name,sys.version.split()[0],np.__version__)
ms=1000000
index=json.loads(index.read_text())['data']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def raw(n,proof):
    if n.startswith('D'):
        assert sha(d)==proof['cmd']==proof['raw']
        z=np.load(d)
        k=0 if n=='D1' else 2
        return (z['turn_command_board_ns'][k:k+2],z['cmd_board_ns'],z['state_board_ns'],z['state'][:,:,:2],
                z['imu_board_ns'],z['imu'],z['target_board_ns'],z['target'],z['joint_names'])
    p=c/index[n]['source']
    cmd=logs/p.stem/'data/arbitrated_se2.jsonl.gz'
    assert sha(p)==proof['raw'] and sha(cmd)==proof['cmd']
    z=np.load(p)
    with gzip.open(cmd) as f:r=list(map(json.loads,f))
    u=np.array([v['send_time_ns'] for v in r])
    j=np.flatnonzero([v['yaw'] for v in r])
    return (np.array([[u[j[0]],u[j[-1]+1]]]),u,z['send_ns'],np.stack([z['q'],z['dq']],axis=2),
            z['raw_imu_send_ns'],z['raw_imu'],z['raw_target_send_ns'],z['raw_target'],z['joint_names'])

def pair(x,y):
    a=abs(x[:,None]-y)
    keep=(a==a.min(1)[:,None])
    other=(a==a.min(0))
    valid=keep & other & (keep.sum(1)[:,None]==1) & (other.sum(0)==1) & (a<10*ms)
    return a[valid]/ms
def rms(a):return np.linalg.norm(a.ravel())/np.sqrt(a.size)
def angles(q):
    r=Rotation.from_quat(q).as_matrix()
    return np.unwrap(np.arctan2(r[:,1,0],r[:,0,0])),r[:,2,:]
def yaw(x,y):return np.degrees((x-x[0])-(y-y[0]))
def csvrows(f):return list(csv.DictReader(f.open(encoding='utf-8-sig')))
def key(r):return tuple(r[k] for k in ('source','segment','age','mode'))
from collections import Counter
bad=Counter()
def check(r,**values):
    for k,v in values.items():
        if (r[k]=='' if v is None else (int(r[k])==int(v) if isinstance(v,(int,np.integer,bool)) else abs(float(r[k])-v)<1e-7)):continue
        if not bad[k]:print('discrepancy',key(r),r.get('horizon',''),k,r[k],v)
        bad[k]+=1

counts=Counter()
for group in ('开发','复验'):
    f=root/group
    runs=csvrows(f/'时钟.csv')
    errors=csvrows(f/'误差.csv')
    joints=csvrows(f/'逐轴.csv')
    assert len(set(map(key,runs)))==len(runs)==36
    assert len(errors)*16==len(joints)
    byid={key(r)+(r['horizon'],r['joint']):r for r in joints}
    assert len(byid)==len(joints)
    for meta in json.loads((f/'sources.json').read_text()):
        n=meta['source']
        edges,u,st,state,it,im,s,x,names=raw(n,meta['proof'])
        end=edges[-1,1]+1500*ms
        board=np.arange(edges[0,0]-200*ms,end if n.startswith('D') else min(end,u[-1],it[-1]),20*ms)
        assert board[0]==meta['start'] and board[-1]==meta['end'],(n,board[[0,-1]],meta)
        changes=np.flatnonzero((x[1:,:,:2]!=x[:-1,:,:2]).any((1,2)))+1
        assert all((np.diff(time)>0).all() for time in (st,it,s,u))
        assert ((x[:,3::4,4]==3)==(x[:,3:4,4]==3)).all()
        flips=np.flatnonzero(np.diff(x[:,3,4]==3))+1
        assert np.isin(flips,changes).all()
        hy,_=angles(im[:,6:10])
        mins=[]
        for r in runs:
            if r['source']!=n:continue
            mode=r['mode']; age=int(r['age'])
            j=int(n.startswith('D') and r['segment'].endswith('R'))
            i=board.searchsorted(edges[j,0]+age*ms) if age else 0
            t=board[i:]
            assert sha(f/r['file'])==r['sha256']
            with np.load(f/r['file']) as load:z=dict(load)
            assert np.array_equal(z['board'],t)
            order=np.array([list(z['axis_names']).index(v) for v in names])
            assert np.array_equal(order,z['order'])
            ns=s[changes]; y=ns[ns<t[0]][-(5 if age else 12):]
            for m in range(len(y)-1,0,-1):
                if abs(y[m]-y[m-1]-20*ms)>500000:y=y[m:];break
            assert len(y)>=5
            first=int(round(np.median(y-t[0]+np.arange(len(y),0,-1)*20*ms)))
            early=first<11250000
            off=first-1500000-(0 if early else 10*ms)
            delta=off if mode in ('both','ten') else 0
            ticks=t[0]+1500000+delta+np.arange(2*(len(t)-1))*10*ms
            ex=t[0]+np.rint((ticks-t[0])/500000).astype('i8')*500000
            assert np.array_equal(z['ticks'],ticks) and np.array_equal(ex,z['executed'])
            ii=u.searchsorted(ticks-1450000)-1
            counts['idxplus'+str(len(z['target_index'])-len(ii))]+=1
            assert np.array_equal(ii,z['target_index'][-len(ii):]) and min(ii)>=0
            walk=(z['profile']**2).sum(1)>.05
            assert np.array_equal(walk,z['walking'])
            fire=z['fire']
            assert np.array_equal(fire[1:],(~fire[:-1]) | np.diff(walk))
            counts['fire_not_changed']+=int(np.sum(fire[1:]!=np.diff(z['mit'][:,:,:2],axis=0).any((1,2))))
            if not age and mode=='fixed':
                assert fire[0]
                base=fire
            if not age:
                assert fire[0]==(early if mode in ('both','parity') else True)
            if age:
                assert np.allclose(z['sim'][0,10:26][order],state[st.searchsorted(t[0])-1,:,0],rtol=0,atol=1e-12)
                assert np.allclose(z['sim'][0,26:][order],state[st.searchsorted(t[0])-1,:,1],rtol=0,atol=1e-12)
                assert np.allclose(z['sim'][0,7:10],im[it.searchsorted(t[0])-1,3:6],rtol=0,atol=1e-12)
                if not fire[0]:
                    assert np.array_equal(z['mit'][0][order],x[s.searchsorted(t[0])-1,:,:6])
                if mode=='both':
                    assert max(abs(y-(ticks[0]+(0 if early else 10*ms)-np.arange(5,0,-1)*20*ms)))<500000
                    counts['anchored_prefix']+=1
            start=early if mode in ('both','parity') else base[2*i]
            assert start==fire[0]==z['first']
            pending=max(0,8-round((20*ms-first)/500000)) if age and mode=='both' else 0
            assert pending==z['pending']
            if pending:counts['pending_prefix']+=1
            counts['not_paired']+=int(r['miss']); counts['extras']+=int(r['extra'])
            counts['switch_matches']+=int(r['matched'])
            temp=ex-u[ii]; mins.append(temp.min())
            counts['guard_rounded']+=int(sum(temp<=1450000)); counts['fire_guard_rounded']+=int(sum(temp[fire]<=1450000))
            counts['exec_end']+=int(sum(ex[fire]>=t[-1]))
            assert min(temp)>0
            real=ns[(ns>=t[0]) & (ns<t[-1])]; pred=ticks[fire]
            dist=pair(real,pred); d2=pair(real,ex[fire])
            v=flips[(s[flips]>=t[0]) & (s[flips]<t[-1])]
            truth=np.c_[s[v],x[v,3,4]==3]
            sw=np.flatnonzero(np.diff(walk))+1
            model=np.c_[ticks[sw],walk[sw]]
            assert np.array_equal(truth,z['actual_switch']) and np.array_equal(model,z['expected_switch'])
            match=np.array_equal(truth[:,1],model[:,1])
            check(r,offset_ns=off,early=early,chosen_ns=delta,fired=start,pending_ticks=pending,
             expected=len(real),produced=len(pred),paired=len(dist),miss=len(real)-len(dist),extra=len(pred)-len(dist),
             mae=np.mean(dist) if len(dist) else None,p95=np.percentile(dist,95) if len(dist) else None,
             within_half=sum(dist<=.5),within_four=sum(dist<=4),first_error=(pred[0]-real[0])/ms,
             flips=len(truth),pred_flips=len(model),matched=match,
             switch_worst=max(abs(truth[:,0]-model[:,0]))/ms if match and len(model) else None,
             step_mae=np.mean(d2) if len(d2) else None)
            counts['runs']+=1;counts['ticks']+=len(ticks);counts['expected']+=len(real);counts['paired']+=len(dist)
            q=z['sim']
            w=np.arange(16)%4==3
            actual=state[st.searchsorted(t,'right')-1]
            err=q[:,10+order+16*w]-np.where(w,actual[:,:,1],actual[:,:,0])
            imu=im[it.searchsorted(t,'right')-1]
            g=q[:,7:10]-imu[:,3:6]
            ang,down=angles(q[:,[4,5,6,3]])
            prev,vertical=angles(imu[:,6:10])
            tilt=np.degrees(np.arccos(np.clip((down*vertical).sum(1),-1,1)))
            head=yaw(ang,np.interp(t-t[0],it-t[0],hy)); prior=yaw(ang,prev)
            mit=z['mit'][ticks.searchsorted(t[1:],'right')-1]-x[s.searchsorted(t[1:],'right')-1][:,order.argsort(),:6]
            windows={} if age else {'whole':np.ones(len(t),bool)}
            for k,(l,h) in enumerate(edges):
                cap=min(h+1500*ms,edges[k+1,0] if k+1<len(edges) else t[-1]+1)
                release=(t>=h)&(t<cap)
                if not age:
                    windows['onset'+str(k)]=(t>=l)&(t<l+1000*ms)
                    windows['steady'+str(k)]=(t>=l+1000*ms)&(t<h-1000*ms)
                    windows['release'+str(k)]=release
                elif j==k:
                    windows.update({'200':(t>t[0])&(t<=t[0]+200*ms),'1000':(t>t[0])&(t<=t[0]+1000*ms),
                        'long':(t>t[0])&(t<h-1000*ms),'all':t>t[0],'release':release})
            for entry in [a for a in errors if key(a)==key(r)]:
                h=entry['horizon']; idx=windows.pop(h)
                a=t[idx][0]; b=t[idx][-1]
                ax=np.sqrt(np.mean(err[idx]**2,axis=0))
                lim=np.where(w,.15,.02)
                for name,val,limit in zip(names,ax,lim):
                    check(byid.pop(key(r)+(h,name)),first_ns=a,last_ns=b,error=val,limit=limit,ok=val<=limit)
                m=mit[idx[1:]]
                check(entry,first_ns=a,last_ns=b,n=idx.sum(),leg=rms(err[idx][:,~w]),wheel=rms(err[idx][:,w]),
                 tilt=rms(tilt[idx]),peak=tilt[idx].max(),yaw=rms(head[idx]),yaw_prior=rms(prior[idx]),end=head[idx][-1],
                 gyro=rms(g[idx]),gx=rms(g[idx,0]),gy=rms(g[idx,1]),gz=rms(g[idx,2]),axes=sum(ax<=lim),
                 stable=int(((q[idx,2]>.25)&(down[idx,2]>2**-.5)).all()),mit_q=rms(m[:,:12,0]),mit_dq=rms(m[:,12:,1]))
                counts['windows']+=1;counts['axes']+=16
            assert not windows
        print(n,'min age ns',min(mins),counts)
    assert not byid
print('differences',bad)
assert not bad and counts['runs']==72
