import json,csv,sys,hashlib
import numpy as np
from pathlib import Path
base,raw,z=map(Path,sys.argv[1:])
def read(path):return list(csv.DictReader(path.open(encoding='utf-8-sig')))
def parsed(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def check(a,b):np.testing.assert_allclose(a,b,rtol=0,atol=1e-10)
def rms(x):return np.sqrt(np.average(np.square(x),axis=0))
wheel=np.arange(16)%4==3

def independent(row,A,until=None):
    f=A['ns']; u=A['imu_ns']
    assert (np.diff(f)>0).all() and (np.diff(u)>0).all()
    if until is None: k,i=slice(None),slice(None)
    else:
        a,b=until
        k=(f>a)&(f<=b)
        i=(u>a)&(u<=b)
    q=A['q_or_v_error'][k]
    err=rms(q)
    results=dict(n=len(q),passed=sum(err<=np.where(wheel,.15,.02)),worst_leg=max(err[~wheel]),
        worst_wheel=max(err[wheel]),position=rms(q[:,~wheel].ravel()),speed=rms(q[:,wheel].ravel()),
        tilt=rms(A['tilt'][i]),peak=np.max(A['tilt'][i]),gyro=max(rms(A['gyro_error'][i])),yaw=rms(A['yaw_error'][i]))
    for name,value in results.items():check(float(row[name]),value)

report={}
for folder,name in [('腿轴辨识','锁定评估.csv'),('短程对照','分段积分.csv')]:
    path=base/folder
    rows=read(path/name)
    samples=windows=0
    for r in rows:
        p=path/r['file']
        assert sha(p)==r['sha256']
        with np.load(p) as q:
            independent(r,q)
            assert int(r['n_windows'])==len(q['start_ns'])==int(r['n'])//100
            windows+=int(r['n_windows']);samples+=int(r['n'])
    report[folder]=dict(rows=len(rows),samples=samples,windows=windows)

for folder in ('整段辨识','整段核验'):
    path=base/folder
    prefixes=read(path/'前段对照.csv')
    long=read(path/'连续积分.csv')
    n=0
    for r in long:
        p=path/r['file']
        assert sha(p)==r['sha256']
        a=int(r['anchor_ns'])
        with np.load(p) as q:
            tip=float(r['tip_s'] or 'inf')
            length=float(r['length_s'])
            check((q['ns'][-1]-a)/1e9,length)
            assert not q['initial_xyz_rate'].any()
            expected=[v for v in (.2,.5,1.,2.,3.,5.,8.) if v<tip and v<=length]
            got=[t for t in prefixes if (t['name'],t['key'])==(r['name'],r['key'])]
            assert [float(t['until']) for t in got]==expected
            for v in got:
                independent(v,q,(a,a+int(float(v['until'])*1e9)))
                n+=1
    assert n==len(prefixes)
    report[folder]=dict(raw=len(long),tips=sum(bool(v['tip_s']) for v in long),prefixes=n)

for folder,plan in [('腿轴辨识','grid.json'),('整段辨识','search.json')]:
    p=base/folder
    candidates=parsed(p/plan)
    values=[]
    for r in candidates:
        seq=r['rows']
        if folder=='腿轴辨识':
            assert [(v['source'],v['n']) for v in seq]==[('D1L',4000),('D1R',4100)]
            grade=np.mean([sum((v[k]/h)**2 for k,h in [('position',.02),('speed',.15),('gyro',.05),
                       ('tilt',1.),('peak',3.),('worst_leg',.02),('worst_wheel',.15)]) for v in seq])
            check(grade,r['loss'])
        else:
            assert [v['name'] for v in seq]==['D1','D1R']
            life=[min(5,v['tip_s'] or 5) for v in seq]
            qual=[sum(v[k]/h for k,h in [('gyro',.05),('worst_leg',.02),('speed',.15),('yaw',3.),('tilt',1.)]) for v in seq]
            grade=(-min(life),-sum(life),max(qual),sum(qual))
            check(grade,r['rank'])
        values.append((grade,r['legs']))
    assert len({tuple(p) for _,p in values})==len(values)
    assert min(values)[1]==parsed(p/'frozen.json')['legs']
    report[folder]['grid']=len(values)
r=dict(np.load(raw))
policy={}
for folder in ('整段核验','整段辨识','整机迁移'):
    path=base/folder
    scores=parsed(path/('policy.json' if folder!='整机迁移' else 'scores.json'))
    for row in scores:
        p=path/row['file']
        assert sha(p)==row['sha256']
        with np.load(p) as a:
            idx=r['state_board_ns'].searchsorted(a['board']+1)-1
            order=[list(a['axis_names']).index(j) for j in r['joint_names']]
            state=r['state'][idx]
            e=a['sim'][:,10+np.array(order)+16*wheel]-np.where(wheel,state[:,:,1],state[:,:,0])
            check(rms(e),row['per_axis_rmse_rad_or_rad_s'])
            assert sum(rms(e)<=np.where(wheel,.15,.02))==row['pass_count']==0
            assert row['stable'] and min(a['sim'][:,2])>.25
            q=a['sim'][:,3:7]
            angle=2*np.degrees(np.arcsin(np.linalg.norm(q[:,1:3],axis=1)))
            check(max(angle),row['peak_tilt_deg'])
            def yaw(q):
                w,x,y,z=q.T
                a=np.unwrap(np.arctan2(2*(w*z+x*y),w*w+x*x-y*y-z*z))
                return a-a[0]
            t=a['board'][0]
            ref=np.interp(a['board']-t,r['imu_board_ns']-t,yaw(r['imu'][:,[9,6,7,8]]))
            check(rms(np.rad2deg(yaw(q)-ref+ref[0])),row['yaw_rmse_deg'])
    policy[folder]=dict(n=len(scores),max_tilt=max(q['peak_tilt_deg'] for q in scores))
report['policy']=policy
print(report)
(z/'verified.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
