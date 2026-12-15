"""Hash-pinned, chronological C8 calibration and later C recordings. No robot adapters."""
from pathlib import Path
import json
import numpy as np
from s2r_transfer import sessions as src
from s2r_passage import ground_raw as ground
from s2r_sweep.clock_math import switches,jumps
from s2r_hipphase.plant_run import ROOT,AXES,read,sha,need
from s2r_contactbias.geometry_math import solve
from s2r_contactbias.level import quat
from s2r_traction.speed import rotate
from .turn_math import MS,ARMS,G,frames,pulse,audit,available,OFFSETS
from .frame import Frame

HERE=ROOT/'unit_tests/task_p30w_s2r_floorframe/turn'
PREV=ROOT/'unit_tests/task_p30w_s2r_contactbias'
P72='3b5bcfa7f91c0ee5fddcd83eb475b1bbbca06b1d849880a23e36db058b6ef5e9'
G72='5f979afc21919fe3a346ad1db49c3da326c9ef981a57feb3e8626c2b0f90dc9b'
FILES=ground.FILES
GEOM=PREV/'geometry/正式'

def frozen():
    need(sha(PREV/'SHA256SUMS')==P72 and sha(PREV/'geometry/SHA256SUMS')==G72,'parent seal')
    locked={name:h for h,name in (line.split('  ',1) for line in (PREV/'SHA256SUMS').read_text().splitlines())}
    out={}
    for f in (GEOM/'姿态.csv',GEOM/'留组.csv',GEOM/'来源.json',PREV/'main/物理/前缀.csv',
              PREV/'main/缩放/摘要.csv'):
        key=str(f.relative_to(ROOT))
        need(sha(f)==locked[key],'parent input')
        out[key]=locked[key]
    need(sha(src.URDF)==src.SHA,'URDF')
    return out

def prior():
    # Only static opening rows feed the solve. The trial scores never enter the fit.
    rows=[r for r in read(GEOM/'姿态.csv') if r['kind'] in ('open','reference')]
    need(len(rows)==8 and all(r['session']=='C' for r in rows),'opening list')
    obs=[]
    for row in rows:
        u=np.array([float(row[k]) for k in ('ux','uy','uz')])
        n=np.array([float(row[k]) for k in ('nx','ny','nz')])
        yaw=np.radians(float(row['yaw_deg']))
        lateral=np.array([0.,u[2],-u[1]])
        lateral/=np.linalg.norm(lateral)
        r=np.cos(yaw)*np.cross(lateral,u)-np.sin(yaw)*lateral
        R=np.stack([r,np.cross(u,r),u])
        obs.append((R,(n-u)[:2]))
    pars={}
    for mode in ('body','world','both'):
        train=solve(mode,obs)
        old=[r for r in read(GEOM/'留组.csv') if r['held']=='future' and r['mode']==mode]
        locked={tuple(float(r[k]) for k in ('bx','by','wx','wy')) for r in old}
        need(len(old)==8 and len(locked)==1 and all(r['ntrain']=='8' for r in old),'mixed estimates')
        pars[mode]=np.array(next(iter(locked)))
        np.testing.assert_allclose(train,pars[mode],atol=1.e-14,rtol=0)
    ref,=[r for r in read(PREV/'main/物理/前缀.csv') if r['arm']=='att']
    need(ref['clip']==min(rows,key=lambda r:int(r['start_ns']))['sample']=='右横移_001','early anchor')
    half=np.radians([float(ref['roll']),float(ref['pitch'])])*.5
    b,w=np.split(pars['both'],2)
    z=np.zeros(2)
    plans=dict(gap120=(z,z),half=(z,z),body=(pars['body'][:2],z),world=(z,pars['world'][2:]),
               mix=(b,w),b=(b,z),w=(z,w),smooth=(b*.5,w*.5),flatG=(b,w))
    need(tuple(plans)==ARMS,'arm order')
    settings={};models={}
    for name,(bb,ww) in plans.items():
        B,W=frames(np.r_[bb,ww])
        a=half if name=='half' else None
        if a is not None:B=rotate(quat(a)[None,:])[0].T
        f=Frame(bb,ww,angle=a,flat=name=='flatG')
        expected=G if name=='flatG' else W@G
        np.testing.assert_allclose(f.g,expected,rtol=0,atol=1.e-13)
        models[name]=(B,W,f)
        settings[name]=dict(B=B.tolist(),W=W.tolist(),gravity=f.g.tolist())
    cuts={r['sample']:int(r['end_ns']) for r in rows}
    return models,dict(cuts=cuts,frames=settings,half_rad=half.tolist(),
                       fits={k:x.tolist() for k,x in pars.items()})

def capture(key,latest):
    p=ground.INPUT/(FILES[key]+'.npz')
    registry=json.loads((GEOM/'来源.json').read_text())['files']
    files={}
    def pin(path,h):
        need(sha(path)==h,'frozen source')
        files[str(path.relative_to(src.BASE))]=h
    pin(ground.C/'session.json',src.SOURCES['C'][2][0])
    for f in (p,p.with_suffix('.json')):pin(f,registry[str(f.relative_to(src.BASE))])
    doc=json.loads(p.with_suffix('.json').read_text());trial=doc['trial']
    need(doc['capture_id']==src.SOURCES['C'][1] and trial['device']==src.DEVICE and
         trial['execution_status']=='aborted' and doc['urdf_sha256']==src.SHA,'trial')
    # ground.source verifies the command chunks, including the predecessor of CR2.
    raw=ground.source(key)
    for name,h in doc['sha256'].items():
        if Path(name).parent==ground.C/'raw':pin(Path(name),h)
    if key=='CR2':pin(ground.C/'raw/000643.jsonl.gz','6bd8824972849896260975daf378cad1a17cfba890b2f50a79d79bc395cced02')
    jt=raw['send_ns'];tx=raw['raw_target_send_ns'];it=raw['raw_imu_send_ns']
    clocks=[]
    with np.load(p) as z:
        for tag,prefix,limit in [('mit','raw_target_',4),('imu','raw_imu_',10),('joint','',4)]:
            stats=audit(z[prefix+'send_ns'],z[prefix+'mono_ns'],limit)
            need(stats['first_ns']>latest,'calibration crosses score block')
            clocks.append(dict(clip=key,stream=tag,limit_ms=limit,**stats))
        need((z['state_num']==4096).all() and not z['err_num'].any(),'joint fault')
        need(list(z['joint_names'])==src.NAMES,'order')
    need(jumps(raw['raw_target'])==0,'MIT counter')
    t=raw['cmd_t'];u=raw['cmd']
    sign=1 if key[1]=='L' else -1
    on,off=pulse(t,u,sign)
    left,right=t.searchsorted([on,off])
    largest=np.diff(t[left-1:right+2]).max()/MS
    need(largest<=50,'command gap')
    (a,),(b,)=switches(raw['raw_target'])
    need(on<tx[a]<off<tx[b],'pulse phases')
    perm=src.NAMES
    order=[perm.index(n) for n in AXES]
    j=np.stack([raw['q'][:,order],raw['dq'][:,order]],axis=2)
    target=raw['raw_target'][:,order,:6]
    imu=raw['raw_imu']
    need(all(np.isfinite(v).all() for v in (j,target,imu)),'bad samples')
    info=dict(clip=key,trial=trial['name'],status=trial['execution_status'],reason=trial['reason'],
              signed_peak=sign*abs(u[:,2]).max(),cmd_n=int(right-left),cmd_gap_ms=largest,
              start_ns=on,stop_ns=off,enter_ns=int(tx[a]),exit_ns=int(tx[b]),
              span_ms=(off-on)/MS,enter_ms=(tx[a]-on)/MS,exit_ms=(tx[b]-off)/MS)
    plan=[]
    for k in OFFSETS:
        ix,tail=available(it,on+k*MS,off)
        plan.append(dict(clip=key,shift=k,n=len(ix),skipped=tail,first_ns=int(it[ix[0]]),
                         last_ns=int(it[ix[-1]]),end_unscored_ms=(off-it[ix[-1]])/MS-480))
    return (jt,j,it,imu,tx,target),info,clocks,plan,files
