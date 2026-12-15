"""Independent native sampling, archive-only. No production code imports."""
import hashlib,json,csv,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

MS=10**6
legs=np.arange(16)%4!=3
A='A场连贯性'
groups={'轮地敏感性':['original','best','width'],'被动阻力':['start','full','half','speed'],
        '前髋分离':['start','best','front'],A:['sr9','lag6','width','best','front']}
hashes={}
def sha(p):
    hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes[str(p)]
def read(p):
    sha(p)
    return json.loads(p.read_bytes())
def rms(v):
    return np.sqrt((v*v).mean(0))
def near(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-8)
def gaps(t,h,limit):
    u,v=np.diff(t),np.diff(h)
    return np.flatnonzero((u<=0)|(v<=0)|(u>limit*MS)|(v>20*MS))
def at(t,x,ts,rot=False):
    if not (t[0]<=ts[0] and ts[-1]<=t[-1]):raise ValueError('extrapolation')
    i=(t.searchsorted(ts)-1).clip(0)
    f=((ts-t[i])/(t[i+1]-t[i]))[:,None]
    if rot:
        a,b=Rotation.from_quat(x[i]),Rotation.from_quat(x[i+1])
        return (a*Rotation.from_rotvec(f*(a.inv()*b).as_rotvec())).as_quat()
    return x[i]+f*(x[i+1]-x[i])
def orientation(q):
    r=Rotation.from_quat(q)
    up=r.as_matrix()[:,2]
    ang=r.as_euler('xyz')
    ang[:,2]=np.unwrap(ang[:,2])-ang[0,2]
    return up,np.rad2deg(np.column_stack((np.arctan2(np.linalg.norm(up[:,:2],axis=1),up[:,2]),ang)))

def collect(root,raw,plan):
    cases=read(root/'sessions.json')['cases']
    data={}
    for name,meta in cases.items():
        p=root/(name+'.npz')
        assert sha(p)==meta['sha256']
        with np.load(p) as z:data[name]=dict(z)
    assert sha(raw/'A.npz')==plan['origin'] and sha(raw/'A.json')==plan['origin_meta']
    with np.load(raw/'A.npz') as z:old=dict(z)
    d=dict(data['A0'])
    for k in ['imu','state','target']:
        prefix='' if k=='state' else 'raw_'+k+'_'
        y=old['raw_'+k] if prefix else np.stack([old[s] for s in
            ('q','dq','tau','motor_temp','pcb_temp','state_num','err_num','heart')],axis=-1)
        t=old[prefix+'send_ns']
        ids=np.intersect1d(d[k+'_board_ns'],t)
        assert len(ids)==plan['overlap'][k]
        for key,arr in [(k+'_board_ns',t),(k+'_host_mono_ns',old[prefix+'mono_ns']),(k,y)]:
            np.testing.assert_array_equal(d[key][-len(ids):],arr[:len(ids)])
            d[key]=np.concatenate([d[key],arr[len(ids):]])
    tc=d['target_board_ns']
    kp=d['target'][:,legs,3]
    pos=d['target'][:,legs,0]
    standing=np.max(abs(pos-np.tile([0,.8,-1.5],4)),1)<1e-10
    names={}
    for i,anchor in enumerate([int(d['start_ns'])]+read(raw/'A.json')['anchors']):
        j=tc.searchsorted(anchor)
        assert tc[j]==anchor and (kp[j-1]==0).all()
        stop=j+np.flatnonzero((kp[j:]!=500).any(1))[0]
        assert (kp[stop]==0).all()
        idx=np.flatnonzero(standing[j:stop])+j
        assert np.all(np.diff(idx)==1)
        q=list(map(int,tc[[j,idx[0],idx[-1]+1,stop]]))
        q.append(q[-1]+300*MS)
        names['A'+str(i)]={f'A{i}_'+k:(a,b) for k,a,b in zip(['rise','hold','sit','release'],q,q[1:])}
        assert [[k,a,b] for k,(a,b) in names['A'+str(i)].items()]==plan['phases'][i]
    lo=plan['phases'][0][0][1]-40*MS
    hi=plan['phases'][-1][-1][2]
    faults=[]
    for k,lim in [('imu',10),('state',4),('target',4)]:
        raw_t=d[k+'_board_ns']; mask=(raw_t>=lo)&(raw_t<hi)
        t,h=raw_t[mask],d[k+'_host_mono_ns'][mask]
        for i in gaps(t,h,lim):
            assert names['A1']['A1_release'][1]<t[i]<t[i+1]<names['A2']['A2_rise'][0]
            faults.append(dict(stream=k,t_s=float((t[i]-lo)/1e9),board_ms=float((t[i+1]-t[i])/MS),host_ms=float((h[i+1]-h[i])/MS)))
    assert faults==plan['whole']['issues']
    return data,d,names,faults

def verify(d,v,row,spans,table):
    pr=row['proof']; t=v['t_ns']; end=list(spans.values())[-1][1]
    start=next(iter(spans.values()))[0]
    assert t[0]==pr['init_ns'] and t[-1]==end-1==pr['stop_ns']
    assert t[0]<start and np.diff(t).min()>0 and np.diff(t).max()<=500000
    np.testing.assert_array_equal(v['joint_names'],d['joint_names'])
    host={}
    for k,limit in [('state',4),('imu',10),('target',4)]:
        u,h=d[k+'_board_ns'],d[k+'_host_mono_ns']
        first=u.searchsorted(t[0],'right')-1
        last=u.searchsorted(end)
        assert not len(gaps(u[first:last],h[first:last],limit))
        assert t[0]-u[first]==pr['ages_ns'][k]
        host[k]=h[first]
        cut=(u>=t[0])&(u<end)
        s=pr['streams'][k]
        assert cut.sum()==s['n'] and np.diff(h[cut]).max()/MS==s['max_host_ms']
        assert np.diff(u[cut]).max()/MS==s['max_board_ms']
        if k=='state':assert np.all(d[k][cut,:,5:7]==[4096,0])
    assert host['state']>max(host['target'],host['imu'])
    tc=d['target_board_ns']
    for ms,key in [(4,'command_sha256'),(12,'extended_sha256')]:
        idx=slice(tc.searchsorted(t[0]-ms*MS,'right')-1,tc.searchsorted(end))
        cmd=d['target'][idx,:,:6]
        assert hashlib.sha256(tc[idx].tobytes()+cmd.tobytes()).hexdigest()==pr[key]
    np.testing.assert_array_equal(v['cmd_board_ns'],tc[idx])
    np.testing.assert_array_equal(v['command'],cmd)
    near(v['depth_m'].max()*1000,row['depth_mm'])
    assert len(v['depth_m'])==len(t)-1
    if 'width_mm' in row:near(rms(1000*(v['real_width_m']-v['sim_width_m'])),row['width_mm'])
    ts=d['state_board_ns']; ti=d['imu_board_ns']
    s=(ts>=start)&(ts<end); i=(ti>=start)&(ti<end)
    ts=ts[s];ti=ti[i]
    y=d['state'][s]; u=d['imu'][i]
    err=at(t,v['q'],ts)-y[:,:,0]
    err[:,~legs]=at(t,v['dq'][:,~legs],ts)-y[:,~legs,1]
    gyro=at(t,v['gyro'],ti)-u[:,3:6]
    g,e=orientation(u[:,6:])
    f,z=orientation(at(t,v['quat_xyzw'],ti,True))
    grav=np.rad2deg(np.arctan2(np.linalg.norm(np.cross(g,f),axis=1),(g*f).sum(1)))
    rows=[]
    assert set(row['scores'])==set(spans)
    for phase,(a,b) in spans.items():
        q=row['scores'][phase]; sm=(ts>=a)&(ts<b); im=(ti>=a)&(ti<b)
        assert (a,b,int(sm.sum()),int(im.sum()))==(q['start_ns'],q['stop_ns'],q['n_state'],q['n_imu'])
        axis=rms(err[sm]); omega=rms(gyro[im]); angles=rms((e-z)[im])
        near(axis[legs],q['leg_rad']);near(axis[~legs],q['wheel_rad_s']);near(omega,q['gyro_rad_s'])
        near(angles,[q[k+'_rmse_deg'] for k in ('tilt','roll','pitch','yaw')])
        peak=abs((e-z)[im,0]);near(peak.max(),q['tilt_peak_error_deg'])
        assert ti[im][peak.argmax()]==q['tilt_peak_error_ns']
        tilt=rms(grav[im]); mx=grav[im].max()
        near([tilt,mx],[q['gravity_rmse_deg'],q['gravity_max_deg']])
        limits=np.where(legs,.02,.15)
        ok=axis<=limits
        passed=bool(ok.all() and omega.max()<=.05 and tilt<=1 and mx<=3)
        assert q['passed_axes']==ok.sum() and q['passed']==passed
        key=(row['segment'],row['model'],phase)
        for j,joint in enumerate(d['joint_names']):
            cell=table.pop((*key,joint))
            near(float(cell['rmse']),axis[j])
            assert float(cell['limit'])==limits[j] and cell['passed']==str(ok[j])
        rows.append([*key,passed,int(ok.sum()),axis[legs].max(),axis[~legs].max(),*omega,tilt,mx,angles[3],','.join(d['joint_names'][~ok])])
    return rows

def main(root,base,raw):
    dst=Path(__file__).parent
    plan=read(root/A/'plan.json')
    cases,d,phases,faults=collect(base,raw,plan)
    print('Boundary gaps',faults)
    results=[];steps=0;count=0
    for group,tags in groups.items():
        path=root/group
        brief=read(path/'plan.json')
        table_path=path/'分段逐轴.csv'
        sha(table_path)
        with table_path.open(encoding='utf-8-sig') as f:entries=list(csv.DictReader(f))
        table={(r['segment'],r['model'],r['phase'],r['joint']):r for r in entries}
        assert len(table)==len(entries)
        if group!=A:
            frozen=read(path/'frozen.json')
            assert brief['train']==['A0','B6'] and brief['check']==['C79','C184','D27']
            assert {r['segment'] for r in frozen['train']}==set(brief['train'])
            names=brief['train']+brief['check']
        else:
            names=['A0','A1','A2','A3','A0-A1','A2-A3']
            assert [[int(i[1]) for i in n.split('-')] for n in names]==brief['segments']
        assert set(p.stem for p in path.glob('*.npz'))=={n+'_'+tag for n in names for tag in tags}
        for name in names:
            if group==A:
                source=d
                spans={k:ab for s in name.split('-') for k,ab in phases[s].items()}
            else:
                source=cases[name]
                start=int(source['start_ns']) if name!='A0' else phases['A0']['A0_sit'][0]
                stop=int(source['end_ns'])
                spans=dict(sit=(start,stop),release=(stop,stop+300*MS))
            for tag in tags:
                p=path/(name+'_'+tag+'.npz')
                row=read(p.with_suffix('.json'))
                assert (row['segment'],row['model'])==(name,tag)
                assert sha(p)==row['trace_sha256']
                if group!=A and tag not in ('original','start'):
                    assert row['params']==frozen['diag' if tag=='front' else tag]
                with np.load(p) as v:
                    scores=verify(source,v,row,spans,table)
                    steps+=len(v['t_ns'])-1
                count+=1
                results.extend([[group,*r] for r in scores])
                print(group,name,tag,len(scores),sum(r[3] for r in scores))
        assert not table
    with (dst/'scores.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow('group name model phase passed axes leg wheel wx wy wz grav peak yaw failing_joints'.split())
        w.writerows(results)
    report=dict(runs=count,steps=steps,phases=len(results),cells=16*len(results),gaps=faults)
    print(report)
    (dst/'result.json').write_text(json.dumps(dict(report,files=hashes),ensure_ascii=False,indent=2))

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
