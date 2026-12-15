"""Motion recorded once, free SR9 and tape branches sampled on the same board clocks."""
from collections import defaultdict
from pathlib import Path
import sys,csv,json,hashlib,os
import numpy as np
from s2r_wheelhold.mitplant_run import replay,held
from .real_math import intervene,crest,yaw_delta,M,need,bracket,tail,orient_delta
from .real_source import STEP,asof,HERE,sha,src,cases,forecast,rec,plant
LABELS=('sr9','mit','delay','kd12','delay12','legs','wheels')
def rms(x):return np.sqrt(np.mean(np.square(x)))
def digest(*values):
    h=hashlib.sha256()
    for v in values:h.update(np.ascontiguousarray(v).view(np.uint8))
    return h.hexdigest()

def fork(e,r,a,perm,z,state):
    start=e['fork'];b=e['brake']
    grid=e['start']+np.arange(len(z['history']))*STEP
    end=grid.searchsorted(b+150*M,'right')
    clock=grid[start:end]
    need(0<=b-120*M-clock[0]<STEP and 0<=b+150*M-clock[-1]<STEP,'scope')
    delay=np.repeat([4*M,0],[4,12]).astype('i8')
    base=held(z['tick'],z['mit'],clock,delay)
    tx=r['raw_target_send_ns']
    first,last=tx.searchsorted([clock[0]-10*M,b+150*M])
    clean=r['raw_target'][first-1:last+1,perm,:6]
    times=tx[first-1:last+1]
    need(np.max(np.diff(times))<=4*M and times[-1]>=clock[-1],'tape')
    real=held(times,clean,clock,delay)
    shifted=held(times,clean,clock,delay+np.r_[[0]*12,[11*STEP]*4].astype('i8'))
    controls=[base,real,shifted,intervene(clock,real,b,0),intervene(clock,shifted,b,11*STEP),
              np.concatenate((real[:,:12],base[:,12:]),axis=1),np.concatenate((base[:,:12],real[:,12:]),axis=1)]
    traces={}
    for arm,u in zip(LABELS,controls,strict=True):
        h,tau=replay(state['world'],state[start],u)
        if arm=='sr9':np.testing.assert_array_equal(z['history'][start:end],h)
        if arm in ('kd12','delay12'):
            index=clock.searchsorted(b+(0 if arm=='kd12' else 11*STEP))
            ref=traces['mit' if arm=='kd12' else 'delay']
            np.testing.assert_array_equal(h[:index+1],ref[:index+1])
        np.testing.assert_array_equal(h[0],z['history'][start])
        traces[arm]=h
        yield arm,clock,h,u,tau

def values(t,y,names,clip,arm,table):
    for k,(series,name) in enumerate(zip(y.T,names,strict=True)):
        if name.endswith('foot_joint') or name.startswith('w'):
            probe=crest(t,series)
            threshold=.1 if name.endswith('foot_joint') else .02
            table['二次峰'].append(dict(clip=clip,arm=arm,axis=name,**probe,
                threshold=threshold,rise=int(probe['increase']>=threshold)))

def compare(e,r,a,perm,z,state,out):
    b=e['brake'];off=e['off'];clip=e['clip'];names=list(a['names'])
    st,gt=r['send_ns'],r['raw_imu_send_ns']
    sj,gj=[slice(*v.searchsorted([b,b+150*M])) for v in (st,gt)]
    t,g=st[sj],gt[gj]
    position=r['q'][sj][:,perm[:12]]
    speed=r['dq'][sj][:,perm[12:]]
    gyro=r['raw_imu'][gj,3:6]
    orient=r['raw_imu'][gj,6:10]
    gyron=['wx','wy','wz']
    actual=np.c_[position,speed]
    values(t-b,actual,names,clip,'real',out)
    values(g-b,gyro,gyron,clip,'real',out)
    tx=r['raw_target_send_ns'];u=r['raw_target'][:,perm]
    # Use an equal duration of the original late hold as a paired background check.
    e['tail']=tail(b,e['next_cmd'],dict(target=(tx,u,4),state=(st,None,4),imu=(gt,None,10),
            cmd=(r['cmd_t'],None,50)))
    if e['tail']=='ok':
        late=b+600*M
        jt,ji,mt=[slice(*v.searchsorted([late,late+150*M])) for v in (st,gt,tx)]
        need(rec.lat.jumps(u[mt])==0,'late counter')
        values(st[jt]-late,r['dq'][jt][:,perm[12:]],names[12:],clip,'tail',out)
        values(gt[ji]-late,r['raw_imu'][ji,3:6],gyron,clip,'tail',out)
    e['so3_diff_deg']=orient_delta(orient,g,gyro)
    e['lower_ms'],e['upper_ms']=bracket(e['previous_mit'],b,e['sim_brake'])
    # Retain original board times; no interpolation across the discrete controller switch.
    for j in range(*tx.searchsorted([off-50*M,b+150*M])):
        i=r['cmd_t'].searchsorted(tx[j],'right')-1
        k=z['tick'].searchsorted(tx[j],'right')-1
        d=dict(clip=clip,ns=tx[j],since_off_ms=(tx[j]-off)/M,cmd_ns=r['cmd_t'][i],sim_ns=z['tick'][k])
        for side,x in [('se2',r['cmd'][i]),('shaped',z['shaped'][k])]:
            for axis,x0 in zip(('x','y','w'),x[:3],strict=True):d[side+'_'+axis]=x0
        for side,x in [('real',u[j]),('sim',z['mit'][k])]:
            for axis,m in zip(names[12:],x[12:],strict=True):
                d[side+'_'+axis[:2]+'_dq']=m[1]
                d[side+'_'+axis[:2]+'_kd']=m[4]
        out['命令'].append(d)
    def save(arm,x,y,q):
        for tick,v in zip(t,x,strict=True):
            out['关节'].append(dict(clip=clip,arm=arm,ns=tick,ms=(tick-b)/M,**dict(zip(names,v))))
        for tick,v,o in zip(g,y,q,strict=True):
            out['惯导'].append(dict(clip=clip,arm=arm,ns=tick,ms=(tick-b)/M,
                **dict(zip(gyron,v)),**dict(zip(('qx','qy','qz','qw'),o))))
    save('real',actual,gyro,orient)
    e.update(samples=len(t),imu_samples=len(g),first_joint_ms=(t[0]-b)/M,last_joint_ms=(t[-1]-b)/M,
        first_imu_ms=(g[0]-b)/M,last_imu_ms=(g[-1]-b)/M,
        real_yaw_deg=yaw_delta(orient),real_wheel_peak=np.max(abs(speed)),real_gyro_peak=np.max(abs(gyro)),
        real_at=digest(t,actual,g,gyro,orient),forecast=digest(z['history'],z['mit']))
    out['事件'].append(e)
    for arm,tt,h,control,tau in fork(e,r,a,perm,z,state):
        x=asof(tt,h,t,STEP)
        y=asof(tt,h,g,STEP)
        q=np.c_[x[:,10:22],x[:,38:]]
        w=y[:,7:10];ori=y[:,[4,5,6,3]]
        delta=q-actual;dw=w-gyro
        values(t-b,q,names,clip,arm,out)
        values(g-b,w,gyron,clip,arm,out)
        save(arm,q,w,ori)
        out['对照'].append(dict(clip=clip,kind=e['kind'],session=e['session'],arm=arm,
            switch_ns=b,fork_ns=tt[0],last_ns=tt[-1],leg=rms(delta[:,:12]),wheel=rms(delta[:,12:]),gyro=rms(dw),
            real_yaw_deg=e['real_yaw_deg'],sim_yaw_deg=yaw_delta(ori),yaw_error_deg=yaw_delta(ori)-e['real_yaw_deg'],
            wheel_peak=np.max(abs(q[:,12:])),gyro_peak=np.max(abs(w)),
            max_wheel_torque=np.max(abs(tau[:,12:])),tape=digest(tt,control),trace=digest(h)))
        for n,d,scale,clock,v,s in [(names,delta,12,t,actual,q),(gyron,dw,0,g,gyro,w)]:
            for i,name in enumerate(n):
                iv=np.argmax(abs(v[:,i]));ii=np.argmax(abs(s[:,i]))
                out['逐轴'].append(dict(clip=clip,arm=arm,axis=name,
                    unit=('rad' if i<scale else 'rad/s'),rmse=rms(d[:,i]),peak=np.max(abs(d[:,i])),bias=d[:,i].mean(),
                    real_abs_peak=abs(v[iv,i]),sim_abs_peak=abs(s[ii,i]),
                    real_peak_ms=(clock[iv]-b)/M,sim_peak_ms=(clock[ii]-b)/M))

def summarize(out):
    for group in ('all','C','D','lateral','mixed','forward','yaw'):
        events=[x for x in out['事件'] if group in ('all',x['kind'],x['session'])]
        available={e['clip'] for e in events if e['tail']=='ok'}
        pairs=[x for x in out['对照'] if group in ('all',x['kind'],x['session'])]
        reference={x['clip']:x for x in pairs if x['arm']=='sr9'}
        for arm in LABELS:
            data=[x for x in pairs if x['arm']==arm]
            need(len(data)==len(events)==len(reference),'complete')
            row=dict(group_name=group,arm=arm,n=len(data))
            for k in ('wheel','leg','gyro','yaw_error_deg'):
                v=[abs(x[k]) for x in data]
                row[k+'_mean']=np.mean(v)
                row[k+'_max']=max(v)
                row[k+'_wins']=sum(abs(x[k])<abs(reference[x['clip']][k]) for x in data)
            out['分组'].append(row)
        for kind in ('wheel','gyro'):
            for threshold in ((.05,.10,.20) if kind=='wheel' else (.01,.02,.04)):
                for scope in ('all','paired'):
                    scope_keys=set(reference) if scope=='all' else available
                    if not scope_keys:continue
                    for arm in (('real','tail') if scope=='paired' else ('real',*LABELS)):
                        items=[x for x in out['二次峰'] if x['arm']==arm and x['clip'] in scope_keys
                               and x['axis'].endswith('foot_joint')==(kind=='wheel')]
                        need(len(items)==len(scope_keys)*(4 if kind=='wheel' else 3),'pool')
                        out['阈值'].append(dict(group_name=group,channel=kind,scope=scope,arm=arm,threshold=threshold,
                            trials=len(scope_keys),n=len(items),positive=sum(x['increase']>=threshold for x in items),
                            median=np.median([x['increase'] for x in items]),largest=max(x['increase'] for x in items)))

def run(folder):
    folder.mkdir()
    out=defaultdict(list)
    pins={}
    for job in cases():
        k,r,a,perm,rows,files=job
        pins.update(files)
        events,z,state=forecast(job)
        for e in events:
            compare(e,r,a,perm,z,state,out)
            print(e['clip'],e['brake_ms'],e['error_ms'],flush=True)
    need(len(out['事件'])==12 and len(out['对照'])==84 and len(out['逐轴'])==1596,'records')
    summarize(out)
    for name,rows in out.items():
        with (folder/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader();w.writerows(rows)
    for name in ('C','D'):
        f=src.BASE/'P30W_运动采集'/src.SOURCES[name][0]/'session.json'
        need(sha(f)==src.SOURCES[name][2][0] and src.match(name,json.loads(f.read_text())),'identity')
        pins[str(f.relative_to(src.BASE))]=sha(f)
    pins[str(src.URDF.relative_to(src.BASE))]=sha(src.URDF)
    here=Path(__file__).parent
    inputs=[HERE/'plan.md',rec.lat.INDEX/'脉冲.csv',*[Path(x.__file__) for x in (plant,rec,src,rec.sim)],
            *(here/n for n in ('real_math.py','real_source.py','real_run.py'))]
    meta=dict(device=src.DEVICE,archive=pins,repo={str(f.relative_to(here.parents[2])):sha(f) for f in inputs},
        rows={k:len(v) for k,v in out.items()},units=src.FIELDS)
    with (folder/'来源.json').open('x') as f:json.dump(meta,f,ensure_ascii=False,indent=2)
if __name__=='__main__':run(Path(sys.argv[1]))
