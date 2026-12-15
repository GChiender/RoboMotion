"""Independent, archive-only calculations. No simulator and no application imports."""
from pathlib import Path
from collections import Counter
import hashlib,json,sys,csv
import numpy as np
from scipy.spatial.transform import Rotation

LEGS=['FL','RL','FR','RR']
JOINTS=[f'{l}_{p}_joint' for l in LEGS for p in ['hip','thigh','calf','foot']]
W=np.arange(3,16,4); ISW=np.arange(16)%4==3;MS=10**6
FILES={}

def sha(p):
    FILES[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    return FILES[str(p)]

def load(p):
    sha(p)
    if p.suffix=='.npz':
        with np.load(p) as z:return dict(z)
    if p.suffix=='.csv':
        with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
    return json.loads(p.read_bytes())

def near(a,b):np.testing.assert_allclose(a,b,rtol=0,atol=2e-10)
def same(a,b):np.testing.assert_array_equal(a,b)
def rms(x,axis=None):return np.sqrt(np.mean(x*x,axis=axis))
def windows(x):
    ids=np.where(x)[0]
    result=[]
    for part in np.split(ids,np.where(np.diff(ids)>1)[0]+1):
        rest=part[2:-2]
        while len(rest)>=17:
            result.append(int(rest[0]))
            rest=rest[16:]
    return result

def commands(t,x,delay,lo,hi):
    board=t+delay
    first=board.searchsorted(lo,side='right')-1
    last=board.searchsorted(hi,side='left')-1
    assert np.all(first>=0) and np.all(last>=first)
    switches=np.flatnonzero(x[1:]!=x[:-1])+1
    start=switches.searchsorted(first,'right')
    finish=switches.searchsorted(last,'right')
    assert np.all(finish-start<=1)
    split=hi.copy()
    change=start!=finish
    split[change]=board[switches[start[change]]]
    assert np.all(split>lo) and np.all(split<=hi)
    return x[first],x[last],split-lo

def geometry(d,zero):
    s=d['state']
    imu_idx=d['tu'].searchsorted(d['t'],'right')-1
    assert np.all(d['t']-d['tu'][imu_idx]<=10*MS)
    imu=d['imu'][imu_idx]
    vertical=Rotation.from_quat(imu[:,6:]).as_matrix()[:,2]@d['R'].T
    omega=imu[:,3:6]@d['R'].T
    h,a,b=s[:,::4,0]-zero,s[:,1::4,0],s[:,2::4,0]
    lat=np.array([1.,1.,-1.,-1.])
    x0=np.array([.3015,-.3015,.3015,-.3015])
    rz=-.32*(np.cos(a)+np.cos(a+b))
    wheel=np.stack([x0-.32*(np.sin(a)+np.sin(a+b)),
          lat*(.067+.21279*np.cos(h))-np.sin(h)*rz,
          lat*.21279*np.sin(h)+np.cos(h)*rz],axis=2)
    axis=np.stack([np.zeros_like(h),np.cos(h),np.sin(h)],axis=2)
    az=np.einsum('nwk,nk->nw',axis,vertical)
    bottom=np.einsum('nwk,nk->nw',wheel,vertical)-.108*np.sqrt(1-az**2)-.0225*abs(az)
    gap=bottom-bottom.min(1,keepdims=True)
    near(gap,d['gap'])
    carrier=np.einsum('nwk,nk->nw',axis,omega)+s[:,1::4,1]+s[:,2::4,1]
    return carrier

def extract(base,source,raw,ref,i):
    path=base/source['file']
    assert sha(path)==source['sha256']
    d=load(path)
    same(d['R'],ref)
    if i>=0:
        s=raw;gates=raw['turn_command_board_ns'][i]
    else:
        assert source['aborted']
        s={'state':np.stack([raw[k] for k in ['q','dq','tau','motor_temp','pcb_temp','state_num','err_num','heart']],2)}
        for k in ('state','target','imu'):
            p='' if k=='state' else 'raw_'+k+'_'
            s[k+'_board_ns']=raw[p+'send_ns']
            s[k+'_host_mono_ns']=raw[p+'mono_ns']
            if p:s[k]=raw['raw_'+k]
        kd=s['target'][:,W,4]
        same(kd,np.broadcast_to(kd[:,:1],kd.shape))
        steps=np.where(np.diff(kd[:,0])!=0)[0]+1
        same(kd[np.r_[0,steps],0],[5,3,5])
        gates=s['target_board_ns'][steps]
    same(gates,d['gates'])
    same(raw['joint_names'],JOINTS)
    same(raw['target_fields'][:6],['position','velocity','effort','stiffness','damping','max_effort'])
    same(raw['imu_fields'][3:],['wx','wy','wz','qx','qy','qz','qw'])
    t=d['t']
    for key,tk,hk,val in [('state','t','hs','state'),('imu','tu','hu','imu'),('target','tc','hc','u')]:
        full=s[key+'_board_ns']
        host=s[key+'_host_mono_ns']
        if key=='state':use=(full>=gates[0]+1000*MS)&(full<gates[1]-1000*MS)
        else:use=(full>=t[0]-30*MS)&(full<=t[-1]+10*MS)
        same(full[use],d[tk]);same(host[use],d[hk]);same(s[key][use,:,:6] if key=='target' else s[key][use],d[val])
        lo,hi=full.searchsorted([t[0]-25*MS,t[-1]+5*MS]);st=slice(lo-1,hi+1)
        db,dh=np.diff(full[st]),np.diff(host[st])
        assert np.all(db>0) and db.max()<=(10 if key=='imu' else 4)*MS
        summary=source['proof'][key]
        near(db.max()/MS,summary['board_max_ms'])
        near(dh.max()/MS,summary['host_max_ms'])
        assert (dh>20*MS).sum()==summary['host_over_20ms']
    assert (d['state'][:,:,5:7]==[4096,0]).all()
    assert np.all(d['u'][:,W][:,:,[0,2,3,4,5]]==[0,0,0,3,60])
    low=(d['gap']>=.015)&(d['balance']<85)&(d['command']<85)
    high=(d['gap']<=.0005)&(d['balance']>=85)&(d['command']>=85)
    same(high.astype(int)-low.astype(int),d['label'])
    same(low.sum(0),source['low']);same(high.sum(0),source['loaded'])
    return d

def sources(root,path,old):
    design=load(root/'轮轴辨识/design.json')
    inp=root/'转向输入'
    m=load(inp/'inputs.json')
    fixed=load(old.parent/'支撑与响应复验/补充/fixed.json')
    zero=np.asarray(fixed['profiles']['ref_j']['hip_ref_rad'])
    pose=root.parent/'轮地复核01/static_frozen.json'
    assert sha(pose)==m['rotation']==design['reference']
    r=load(pose)
    ref=Rotation.from_euler('xy',[r['alpha_deg'],r['beta_deg']],degrees=True).as_matrix()
    near(ref,r['R'])
    same(r['axes'],LEGS)
    raw=load(path)
    assert sha(path)==r['source']==design['source']
    same(raw['turn_direction'],['CCW','CW']*2)
    a=raw['turn_command_board_ns'][0,0]
    assert a-r['first_end']==1800*MS and a-r['first_start']==3000*MS
    runs={}
    for name,case in m['data'].items():
        i=case['index']
        src=path if i>=0 else old/case['source']
        assert sha(src)==case['source_sha256']
        d=extract(inp,case,raw if i>=0 else load(src),r['R'],i)
        d['carrier']=geometry(d,zero)
        runs[name]=d
    return runs

def advance(z,u,n,w,params,comp=True):
    gain,arm,damping,dry=np.asarray(params).reshape(-1,4).T[:,:,None]
    I=.0089754
    c=3*gain+damping
    t=np.diff(z['t'],axis=0)
    slope=np.diff(z['carrier'],axis=0)*1e9/t if comp else np.zeros(t.shape)
    result=[]
    v=z['ref'][0]
    max_torque=0.
    for i,d in enumerate(t):
        for dt,ref in ((w[i],u[i]),(d-w[i],n[i])):
            if not np.any(dt):continue
            k=(1-np.exp(-c*dt*1e-9/(I+arm)))/c
            force=3*gain*(ref-v)
            max_torque=max(max_torque,float(np.abs(3*(ref-v)).max()))
            y=v+k*(force-damping*v-I*slope[i])
            v=y-np.clip(y,-dry*k,dry*k)
        result.append(v)
    return np.stack(result,1),max_torque

def compile_commands(z,legs,d):
    out=[np.zeros((16,len(z['items'])),dtype=k) for k in (float,float,np.int64)]
    for seg,ds in legs.items():
        for j in range(4):
            ids=(z['items'][:,0]==seg)&(z['items'][:,1]==j)
            t=z['t'][:,ids]
            values=commands(ds['tc'],ds['u'][:,4*j+3,1],round(d*MS),t[:-1],t[1:])
            for key,val in zip(out,values):key[:,ids]=val
    return out

def seed(legs,threshold=15,gate=True):
    out=[]
    for i,d in legs.items():
        for j in range(4):
            mask=(d['gap'][:,j]*1000>=threshold)
            if gate:mask&=(d['command'][:,j]<85)&(d['balance'][:,j]<85)
            for a in windows(mask):out.append((i,j,a))
    return np.asarray(out)

def wheels(path,data):
    lock=load(path/'frozen.json')
    logs=load(path/'空载窗口.csv')
    outputs=[]
    for g in (1,2):
        z=load(path/f'g{g}.npz')
        legs={k:data[name] for k,name in enumerate(['D1L','D1R','D2L','D2R']) if k//2+1==g}
        ids=seed(legs)
        same(ids,z['items'])
        unique=set()
        contaminated=[]
        common=Counter()
        for col,(seg,j,a) in enumerate(ids):
            p=legs[seg]
            use=slice(a,a+17)
            for key in ('t','gap','carrier','command','balance'):
                near(z[key][:,col],p[key][use] if key=='t' else p[key][use,j])
            same(z['ref'][:,col],p['state'][use,4*j+3,1])
            lo,hi=p['t'][[a,a+16]]
            i0=p['tu'].searchsorted(lo,'right')-1
            i1=p['tu'].searchsorted(hi,'right')
            intervals=[]
            for k,h in [('t','hs'),('tc','hc'),('tu','hu')]:
                b=p[k].searchsorted(lo,'right')-1
                e=p[k].searchsorted(hi,'right')
                if np.any(np.diff(p[h][b:e])>20*MS):intervals.append(k)
            contaminated.append(bool(intervals))
            common.update(intervals)
            unique.update((seg,j,t) for t in p['t'][use])
        duration=np.diff(z['t'][[0,-1]],axis=0).ravel()/MS
        magnitude=(np.abs(z['balance'])>=85).any(0)|(np.abs(z['command'])>=85).any(0)
        print('group',g,'windows',len(ids),'t bounds',np.percentile(duration,[0,50,100]),
              'duplicated shared endpoints',z['t'].size-len(unique),'host jitter',sum(contaminated),dict(common),
              'signed gate',int(magnitude.sum()),z['balance'].min(),z['command'].min())
        for threshold,gate in [(10,True),(15,True),(18,True),(25,True),(15,False)]:
            items=seed(legs,threshold,gate)
            for row in logs:
                if int(row['group'])!=g or row['corrected']!='True' or float(row['gap_mm'])!=threshold or (row['force_gate']=='True')!=gate:continue
                seg=int(row['segment'])
                k=-1 if row['leg']=='all' else LEGS.index(row['leg'])
                select=((items[:,0]==seg)|(seg<0))&((items[:,1]==k)|(k<0))
                assert select.sum()==int(row['windows'])
        for name,par in lock['models'].items():
            args=compile_commands(z,legs,par[-1])
            for key,value in zip(['u','next','ns'],args):same(z[name+'_'+key],value)
            predictions,torque=advance(z,*args,par[:4])
            isolated,_=advance(z,*args,par[:4],comp=False)
            near(z[name],predictions[0]);near(z[name+'_isolated'],isolated[0])
            err=predictions[0]-z['ref'][1:]
            iso=isolated[0]-z['ref'][1:]
            persist=z['ref'][0]-z['ref'][1:]
            for row in logs:
                if (int(row['group'])!=g or row['config']!=name or row['corrected']!='True' or
                    float(row['gap_mm'])!=15 or row['force_gate']!='True'):continue
                seg=int(row['segment'])
                k=-1 if row['leg']=='all' else LEGS.index(row['leg'])
                sel=((ids[:,0]==seg)|(seg<0))&((ids[:,1]==k)|(k<0))
                if not sel.any():
                    assert row['rmse']==''
                    continue
                eq=rms(np.asarray([rms(err[:,sel&(ids[:,1]==j)]) for j in np.unique(ids[sel,1])]))
                near([rms(err[:,sel]),rms(iso[:,sel]),rms(persist[:,sel]),rms(err[-1,sel]),eq],
                     [float(row[q]) for q in ['rmse','isolated','persistence','last','equal_leg']])
                if k==seg==-1:
                    print(name,'rmse/isolate/equal/horizon',*[round(y,6) for y in (rms(err),rms(iso),eq,rms(err[-1]))],
                          'bound',round(torque,4),'no abs>=85',round(rms(err[:,~magnitude]),6),
                          'host clean',round(rms(err[:,~np.asarray(contaminated)]),6))
                outputs.append(row)
        if g==1:
            trials=load(path/'拟合扫描.csv')
            assert len(trials)==lock['n']
            params=np.array([[float(row[k]) for k in lock['keys']] for row in trials])
            losses=np.zeros(len(params))
            for delay in np.unique(params[:,4]):
                use=params[:,4]==delay
                args=compile_commands(z,legs,delay)
                e=advance(z,*args,params[use,:4])[0]-z['ref'][1:]
                losses[use]=np.sqrt(np.mean([np.mean(e[:,:,ids[:,1]==j]**2,axis=(1,2)) for j in range(4)],0))
            near(losses,[float(r['loss']) for r in trials])
            near(params[np.argmin(losses)],lock['lowest'])
            print('D1 scan',len(trials),'best',params[np.argmin(losses)],min(losses))
    return outputs

def aggregate(base,streams):
    rows=[]
    checks={}
    for name,index in [('短程对照','分段积分.csv'),('腿轴辨识','锁定评估.csv')]:
        src=base/name
        table=load(src/index)
        assert len(table)==(88 if name=='短程对照' else 56)
        for row in table:
            key=row.get('key',row.get('tag'))
            mix=row['source']
            group=mix[:2] if mix.startswith('D') else 'C'
            assert row['file']==mix+'_'+key+'.npz'
            path=src/row['file']
            assert sha(path)==row['sha256']
            y=load(path)
            x=streams[mix]
            nw=(len(x['t'])-1)//100
            assert nw==int(row['n_windows']) and nw*100==len(y['ns'])==int(row['n'])
            start=np.arange(0,100*nw,100)
            same(y['start_ns'],x['t'][start])
            same(y['ns'],x['t'][1:nw*100+1])
            same(y['label'],x['label'][1:nw*100+1])
            same(y['imu_ns'],x['tu'][(x['tu']>x['t'][0])&(x['tu']<=x['t'][nw*100])])
            causal=np.minimum(x['tu'].searchsorted(x['t'][start],'right'),x['hu'].searchsorted(x['hs'][start],'right'))-1
            same(y['initial_imu'],causal)
            assert np.all(x['t'][start]-x['tu'][causal]<=10*MS)
            if name=='腿轴辨识' or key.startswith('zero_'):assert not np.any(y['initial_xyz_rate'])
            if key=='control':
                alt=load(base/'短程对照'/(mix+'_zero_fit1.npz'))
                assert set(y)==set(alt)
                for k in y:same(y[k],alt[k])
            e=y['q_or_v_error']
            assert e.shape==(nw*100,16)
            rm=np.linalg.norm(e,axis=0)/np.sqrt(len(e))
            values=dict(position=rms(e[:,~ISW]),speed=rms(e[:,ISW]),worst_leg=max(rm[~ISW]),worst_wheel=max(rm[ISW]),
                   passed=int(np.sum(rm<=np.where(ISW,.15,.02))),gyro=np.max(rms(y['gyro_error'],0)),
                   yaw=rms(y['yaw_error']),tilt=rms(y['tilt']),peak=np.max(y['tilt']))
            for k,v in values.items():near(v,float(row[k]))
            checks[name,mix,key]=values
            wheel=e[:,ISW]
            values.update(low_n=int(sum((y['label']==-1).ravel())),low_w=rms(wheel[y['label']==-1]) if (y['label']==-1).any() else '')
            for j in range(16):values[JOINTS[j]]=rm[j]
            rows.append(dict(table=name,name=mix,group=group,key=key,windows=nw,n=len(e),**values))
        print('verified',name,len(table),'runs')
    for key in ('stock','fit1','zero_fit1','control','selected'):
        for g in ['D1','D2','C']:
            a=[q for q in rows if q['group']==g and q['key']==key]
            keys=['position','speed','worst_leg','worst_wheel','gyro','tilt','peak','yaw','passed']
            print(g,key,*[round(np.mean([x[k] for x in a]),6) for k in keys])
    grid=load(base/'腿轴辨识/grid.json')
    frozen=load(base/'腿轴辨识/frozen.json')
    assert len(grid)==frozen['n']==149
    for entry in grid:
        assert [r['source'] for r in entry['rows']]==['D1L','D1R']
        val=np.mean([sum((r[k]/scale)**2 for k,scale in [('position',.02),('speed',.15),('gyro',.05),
            ('tilt',1),('peak',3),('worst_leg',.02),('worst_wheel',.15)]) for r in entry['rows']])
        near(val,entry['loss'])
        if entry['legs'] in (frozen['control'],frozen['legs']):
            for r in entry['rows']:
                choice='control' if entry['legs']==frozen['control'] else 'selected'
                for k in keys:near(r[k],checks['腿轴辨识',r['source'],choice][k])
    best=min(grid,key=lambda a:a['loss'])
    near(best['loss'],frozen['loss'])
    same(best['legs'],frozen['legs'])
    return rows

def write_csv(p,rows):
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main(root,raw,old):
    dst=Path(__file__).parent
    d=sources(root,raw,old)
    write_csv(dst/'wheel_verified.csv',wheels(root/'轮轴辨识',d))
    write_csv(dst/'body_verified.csv',aggregate(root,d))
    (dst/'sources.json').write_text(json.dumps(FILES,ensure_ascii=False,indent=2))

if __name__=='__main__':
    if not __debug__:raise RuntimeError('run with assertions enabled')
    main(*map(Path,sys.argv[1:]))
